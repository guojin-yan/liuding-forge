// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/models/ocr/detector_stem_pool.hpp"
#include "../../../tools/vision/ocr_gradient_check.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/foundation/random.hpp>
#include <jyppx/liuding/vision/models/ocr/det_training.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_medium_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_small_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_rec.hpp>
#include <jyppx/liuding/vision/models/ocr/rec_training.hpp>
#ifdef JYPPX_TEST_OCR_PIPELINE
#include <jyppx/liuding/vision/models/ocr/pipeline.hpp>
#endif

#include <gtest/gtest.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <torch/optim/sgd.h>
#include <torch/serialize/archive.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>

#ifdef JYPPX_TEST_OCR_REFERENCE
#include <jyppx/liuding/interop/safetensors.hpp>

#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#endif

namespace jyppx::liuding::models::ocr {
namespace {

void CheckAdamGradientGuard(const torch::Device& device) {
  torch::nn::Module model;
  const auto options = torch::TensorOptions().device(device);
  auto first = model.register_parameter("first", torch::ones({8}, options));
  auto middle = model.register_parameter("middle", torch::ones({8}, options));
  auto last = model.register_parameter("last", torch::ones({8}, options));
  auto unused = model.register_parameter("unused", torch::ones({8}, options));
  auto frozen = model.register_parameter("frozen", torch::ones({8}, options), false);
  frozen.mutable_grad() = torch::full_like(frozen, std::numeric_limits<float>::infinity());
  std::vector<torch::optim::OptimizerParamGroup> groups;
  groups.emplace_back(std::vector<Tensor>{last, unused});
  groups.emplace_back(std::vector<Tensor>{middle, first});
  torch::optim::Adam optimizer(groups, torch::optim::AdamOptions(.001));
  const auto managed = std::array{last, middle, first};

  (last.sum() + middle.sum() + first.sum()).backward();
  ASSERT_NO_THROW(vision_ocr_cli::detail::check_adam_gradients(optimizer, model, "rec", 0, 0));
  optimizer.step();

  struct State {
    Tensor parameter, average, squared_average;
    std::int64_t step;
  };
  const auto snapshot = [&] {
    std::vector<State> values;
    for (const auto& parameter : managed) {
      const auto& state = static_cast<const torch::optim::AdamParamState&>(
          *optimizer.state().at(parameter.unsafeGetTensorImpl()));
      values.push_back({parameter.detach().clone(), state.exp_avg().clone(),
                        state.exp_avg_sq().clone(), state.step()});
    }
    return values;
  };
  const auto before = snapshot();
  const auto verify = [&] {
    const auto after = snapshot();
    for (std::size_t i = 0; i < before.size(); ++i) {
      EXPECT_TRUE(torch::equal(before[i].parameter, after[i].parameter));
      EXPECT_TRUE(torch::equal(before[i].average, after[i].average));
      EXPECT_TRUE(torch::equal(before[i].squared_average, after[i].squared_average));
      EXPECT_EQ(before[i].step, after[i].step);
    }
    EXPECT_EQ(optimizer.state().size(), 3U);
    EXPECT_FALSE(unused.grad().defined());
    EXPECT_FALSE(frozen.requires_grad());
  };
  const std::array names{"last", "middle", "first"};
  for (std::size_t i = 0; i < managed.size(); ++i) {
    for (const auto abnormal : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
      SCOPED_TRACE(i);
      optimizer.zero_grad();
      const auto hook = managed[i].register_hook(
          [=](const Tensor& grad) { return torch::full_like(grad, abnormal); });
      const auto loss = (last.sum() + middle.sum() + first.sum()) * 0;
      ASSERT_EQ(loss.item<float>(), 0);
      loss.backward();
      managed[i].remove_hook(hook);
      try {
        vision_ocr_cli::detail::check_adam_gradients(optimizer, model, "det", 7, 2);
        optimizer.step();
        ADD_FAILURE() << "Adam accepted a nonfinite gradient";
      } catch (const NumericalError& error) {
        EXPECT_NE(std::string_view(error.what()).find(
                      std::string("task=det step=7 batch_index=2 parameter=") + names[i]),
                  std::string_view::npos);
      }
      verify();
    }
  }
  optimizer.zero_grad();
  ((last.sum() + middle.sum() + first.sum()) * 0).backward();
  ASSERT_NO_THROW(vision_ocr_cli::detail::check_adam_gradients(optimizer, model, "rec", 8, 0));
  verify();
}

TEST(PpOcrTiny, AdamGradientGuard) {
  CheckAdamGradientGuard(torch::Device(torch::kCPU));
  using vision_ocr_cli::detail::first_nonfinite_adam_gradient;
  const std::array gradients{
      Tensor{}, torch::empty({0}), torch::zeros({2, 3}).transpose(0, 1)};
  EXPECT_FALSE(first_nonfinite_adam_gradient(gradients));
  gradients.back().select(0, 0).fill_(std::numeric_limits<float>::quiet_NaN());
  EXPECT_EQ(first_nonfinite_adam_gradient(gradients), 2U);
}

TEST(PpOcrTiny, AdamGradientGuardGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA runtime unavailable";
  CheckAdamGradientGuard(torch::Device(torch::kCUDA, 0));
}

TEST(PpOcrTiny, DetectorStemPooling) {
  constexpr auto nan_first = std::bit_cast<float>(std::uint32_t{0x7fc00001});
  constexpr auto nan_last = std::bit_cast<float>(std::uint32_t{0x7fc00002});
  const auto padded = torch::zeros({1, 3, 65, 37}, torch::kFloat32);
  padded[0][0][0][0].fill_(nan_first);
  padded[0][0][1][1].fill_(nan_last);
  padded[0][1][0][0].fill_(-0.0F);
  padded[0][2][63][35].fill_(1.0F);
  {
    const c10::InferenceMode inference;
    for (const auto& input : {padded, padded.repeat({2, 1, 1, 1}),
                              padded.contiguous(torch::MemoryFormat::ChannelsLast)}) {
      const auto actual = detail::detector_stem_pool(input);
      const auto expected = torch::max_pool2d(input, {2, 2}, {1, 1});
      ASSERT_EQ(actual.strides(), expected.strides());
      const auto contiguous = actual.contiguous();
      EXPECT_EQ(std::memcmp(contiguous.const_data_ptr(), expected.contiguous().const_data_ptr(),
                            contiguous.nbytes()), 0);
    }
  }

  auto differentiable = torch::ones({1, 2, 5, 7}, torch::requires_grad());
  detail::detector_stem_pool(differentiable).sum().backward();
  ASSERT_TRUE(differentiable.grad().defined());
  EXPECT_EQ(differentiable.grad().sum().item<float>(), 48.0F);
}

TEST(PpOcrTiny, RejectsUnpinnedAssets) {
  const std::span<const std::byte> empty{};
  EXPECT_THROW(PpOcrV6TinyRecTrainingImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6TinyRecImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6TinyDetImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6SmallDetImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6MediumDetImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6TinyDictionary{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6SmallRecTrainingImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6MediumRecTrainingImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6SmallDictionary{empty}, CompatibilityError);
}

template <class Model>
void verify_svtr_recognition_training(std::int64_t svtr_width, std::int64_t nrtr_width,
                                      std::int64_t parameter_count) {
  at::set_num_threads(1);
  torch::manual_seed(72);
  Model model;
  const auto images = torch::rand({2, 3, 48, 64}, torch::kFloat32);
  const RecognitionTargets targets{
      torch::tensor({{18709, 18709}, {3, 0}}, torch::kInt64),
      torch::tensor({{2, 18712, 18712, 3}, {2, 6, 3, 0}}, torch::kInt64),
      torch::tensor({2, 1}, torch::kInt64)};
  const auto output = model->forward(images, targets);
  EXPECT_EQ(output.ctc_logits.sizes().vec(), (std::vector<std::int64_t>{2, 40, 18710}));
  EXPECT_EQ(output.nrtr_logits.sizes().vec(), (std::vector<std::int64_t>{2, 3, 18714}));
  EXPECT_THROW(ppocrv6_tiny_rec_loss(output, targets), InvalidArgument);
  const RecognitionLoss loss = [&] {
    if constexpr (std::is_same_v<Model, PpOcrV6MediumRecTraining>)
      return ppocrv6_medium_rec_loss(output, targets);
    else
      return ppocrv6_small_rec_loss(output, targets);
  }();
  ASSERT_TRUE(loss.total.isfinite().item<bool>());
  loss.total.backward();
  const torch::OrderedDict<std::string, Tensor> parameters = model->named_parameters();
  EXPECT_EQ(parameters["ctc2.weight"].size(1), svtr_width);
  EXPECT_EQ(parameters["nrtr_word.weight"].size(1), nrtr_width);
  if (parameter_count > 0) {
    std::int64_t count = 0;
    for (const auto& parameter : parameters) count += parameter.value().numel();
    EXPECT_EQ(count, parameter_count);
  }
  auto optimizer = torch::optim::SGD(model->parameters(), torch::optim::SGDOptions(1e-3));
  for (const auto* key : {"stem1.conv.weight", "ctc_block0.qkv.weight",
                          "ctc2.weight", "nrtr_word.weight"}) {
    ASSERT_TRUE(parameters[key].grad().isfinite().all().item<bool>()) << key;
    EXPECT_GT(parameters[key].grad().abs().max().item<float>(), 0.F) << key;
  }
  const auto initial = parameters["ctc2.bias"].detach().clone();
  optimizer.step();
  EXPECT_FALSE(torch::equal(parameters["ctc2.bias"], initial));
  model->eval();
  const torch::NoGradGuard no_grad;
  const auto probabilities = model->recognize(images);
  EXPECT_EQ(probabilities.sizes().vec(), (std::vector<std::int64_t>{2, 8, 18710}));
  EXPECT_TRUE(torch::allclose(probabilities.sum(-1), torch::ones({2, 8})));
}

TEST(PpOcrSmall, RecognitionTraining) {
  verify_svtr_recognition_training<PpOcrV6SmallRecTraining>(120, 384, 0);
}

TEST(PpOcrMedium, RecognitionTraining) {
  verify_svtr_recognition_training<PpOcrV6MediumRecTraining>(192, 512, 55527798);
}

TEST(PpOcrTiny, RecognitionTraining) {
  at::set_num_threads(1);
  torch::manual_seed(72);
  PpOcrV6TinyRecTraining model;
  auto images = torch::rand({2, 3, 48, 64}, torch::kFloat32);
  const RecognitionTargets targets{
      torch::tensor({{1, 1}, {3, 0}}, torch::kInt64),
      torch::tensor({{2, 4, 4, 3}, {2, 6, 3, 0}}, torch::kInt64),
      torch::tensor({2, 1}, torch::kInt64)};
  auto optimizer = torch::optim::SGD(model->parameters(), torch::optim::SGDOptions(1e-3).momentum(0.9));
  const auto update = [&](PpOcrV6TinyRecTraining& concrete, torch::optim::SGD& optim) {
    optim.zero_grad();
    const auto output = concrete->forward(images, targets);
    EXPECT_EQ(output.ctc_logits.size(1), 40);
    EXPECT_EQ(output.nrtr_logits.size(1), 3);
    const auto losses = ppocrv6_tiny_rec_loss(output, targets);
    EXPECT_TRUE(losses.total.isfinite().item<bool>());
    EXPECT_GT(losses.ctc.item<float>(), 0);
    EXPECT_GT(losses.nrtr.item<float>(), 0);
    losses.total.backward();
    EXPECT_TRUE(concrete->named_parameters()["ctc2.weight"].grad().defined());
    EXPECT_TRUE(concrete->named_parameters()["nrtr_word.weight"].grad().defined());
    optim.step();
  };
  update(model, optimizer);
  const auto rng = core::get_rng_state(false);

  torch::serialize::OutputArchive state;
  torch::serialize::OutputArchive optimizer_state;
  model->save(state);
  optimizer.save(optimizer_state);
  std::stringstream serialized_model, serialized_optimizer;
  state.save_to(serialized_model);
  optimizer_state.save_to(serialized_optimizer);
  PpOcrV6TinyRecTraining resumed;
  auto resumed_optimizer = torch::optim::SGD(resumed->parameters(),
      torch::optim::SGDOptions(1e-3).momentum(0.9));
  torch::serialize::InputArchive loaded_model, loaded_optimizer;
  loaded_model.load_from(serialized_model);
  loaded_optimizer.load_from(serialized_optimizer);
  resumed->load(loaded_model);
  resumed_optimizer.load(loaded_optimizer);
  core::set_rng_state(rng, false);
  update(model, optimizer);
  core::set_rng_state(rng, false);
  update(resumed, resumed_optimizer);
  for (const auto& item : model->named_parameters()) {
    EXPECT_TRUE(torch::equal(item.value(), resumed->named_parameters()[item.key()])) << item.key();
  }
  for (const auto& item : model->named_buffers()) {
    EXPECT_TRUE(torch::equal(item.value(), resumed->named_buffers()[item.key()])) << item.key();
  }
  model->eval();
  EXPECT_EQ(model->recognize(images).size(1), 8);
}

TEST(PpOcrTiny, PaddleNrtrTraining) {
  at::set_num_threads(1);
  torch::manual_seed(72);
  PpOcrV6TinyRecTraining legacy;
  PpOcrV6TinyRecTraining paddle(PpOcrV6TinyNrtrMode::paddle);
  PpOcrV6TinyRecTraining model(PpOcrV6TinyNrtrMode::paddle_3_7);
  const auto legacy_parameters = legacy->named_parameters();
  const auto paddle_parameters = paddle->named_parameters();
  const auto parameters = model->named_parameters();
  ASSERT_TRUE(legacy_parameters.contains("nrtr_memory.bias"));
  EXPECT_FALSE(paddle_parameters.contains("nrtr_memory.bias"));
  EXPECT_FALSE(parameters.contains("nrtr_memory.bias"));
  EXPECT_EQ(legacy_parameters.size(), parameters.size() + 1);
  EXPECT_EQ(paddle_parameters.size(), parameters.size());
  for (const auto& parameter : parameters) {
    const auto* original = legacy_parameters.find(parameter.key());
    ASSERT_NE(original, nullptr) << parameter.key();
    const auto* previous_paddle = paddle_parameters.find(parameter.key());
    ASSERT_NE(previous_paddle, nullptr) << parameter.key();
    EXPECT_EQ(original->sizes(), previous_paddle->sizes()) << parameter.key();
    if (parameter.key() == "nrtr_embedding.weight" || parameter.key() == "nrtr_word.weight") {
      EXPECT_EQ(original->size(0), ppocrv6_tiny_nrtr_classes);
      EXPECT_EQ(parameter.value().size(0), ppocrv6_tiny_paddle_3_7_nrtr_classes);
    } else {
      EXPECT_EQ(original->sizes(), parameter.value().sizes()) << parameter.key();
    }
  }

  const auto images = torch::rand({2, 3, 48, 64});
  const RecognitionTargets targets{
      torch::tensor({{1, 1, 2}, {3, 0, 0}}, torch::kInt64),
      torch::tensor({{2, 4, 4, 5, 3}, {2, 6, 3, 0, 0}}, torch::kInt64),
      torch::tensor({3, 1}, torch::kInt64)};
  const auto& weight = parameters["nrtr_embedding.weight"];
  Tensor expected;
  {
    torch::NoGradGuard guard;
    weight[0].fill_(1);
    torch::manual_seed(19);
    expected = model->forward(images, targets).nrtr_logits;
    weight[0].fill_(-2);
  }
  torch::manual_seed(19);
  const auto output = model->forward(images, targets);
  ASSERT_EQ(output.nrtr_logits.size(1), 4);
  ASSERT_EQ(output.nrtr_logits.size(2), ppocrv6_tiny_paddle_3_7_nrtr_classes);
  EXPECT_TRUE(torch::equal(output.nrtr_logits, expected));
  const auto loss = ppocrv6_tiny_rec_loss(output, targets);
  ASSERT_TRUE(loss.total.isfinite().item<bool>());
  loss.total.backward();
  ASSERT_TRUE(weight.grad().defined());
  EXPECT_EQ(weight.grad()[0].count_nonzero().item<std::int64_t>(), 0);
  EXPECT_GT(weight.grad()[6].abs().sum().item<float>(), 0);
  const auto memory_gradient = parameters["nrtr_memory.weight"].grad();
  ASSERT_TRUE(memory_gradient.defined());
  EXPECT_TRUE(memory_gradient.isfinite().all().item<bool>());
  EXPECT_GT(memory_gradient.abs().sum().item<float>(), 0);
}

#ifdef JYPPX_TEST_OCR_PIPELINE
TEST(PpOcrTiny, DetectionPreprocessing) {
  constexpr int height = 96;
  constexpr int width = 32;
  const auto rgb = torch::zeros({width, height, 3}, torch::kUInt8).transpose(0, 1);
  rgb.select(2, 0).fill_(255);
  rgb.select(0, 64).select(1, 0).zero_();
  rgb.select(0, 95).select(1, 2).fill_(255);

  const auto actual = prepare_ocr_detection(rgb, height, width);
  auto expected = torch::zeros({3, height, width}, torch::kFloat32);
  expected.select(0, 2).fill_(1);
  expected.select(0, 2).select(0, 64).zero_();
  expected.select(0, 0).select(0, 95).fill_(1);
  expected.sub_(torch::tensor({0.485F, 0.456F, 0.406F}).view({3, 1, 1}));
  expected.div_(torch::tensor({0.229F, 0.224F, 0.225F}).view({3, 1, 1}));
  EXPECT_TRUE(actual.is_contiguous());
  EXPECT_TRUE(torch::equal(actual, expected));
}

TEST(PpOcrTiny, RecognitionPreprocessing) {
  constexpr int height = 32;
  constexpr int width = 5;
  const auto rgb = torch::zeros({height, 2, 3}, torch::kUInt8).narrow(1, 0, 1);
  rgb.select(2, 0).fill_(255);
  rgb.select(2, 1).slice(0, height / 2).fill_(255);
  rgb.select(0, height - 1).select(0, 0).copy_(torch::tensor({0, 255, 255}, torch::kUInt8));

  const auto actual = prepare_ocr_line(rgb, width, height);
  auto expected = torch::full({3, height}, -1.0F, torch::kFloat32);
  expected[0][height - 1].fill_(1);
  expected[1].slice(0, height / 2).fill_(1);
  expected[2].slice(0, 0, height - 1).fill_(1);

  ASSERT_EQ(actual.sizes(), (torch::IntArrayRef{3, height, width}));
  EXPECT_TRUE(actual.is_contiguous());
  EXPECT_TRUE(torch::allclose(actual.select(2, 0), expected, 0.0, 2e-7));
  EXPECT_EQ(actual.slice(2, 1).count_nonzero().item<std::int64_t>(), 0);
}

template <class Detector>
void verify_detection_training(std::size_t expected_parameters) {
  at::set_num_threads(1);
  torch::manual_seed(72);
  Detector detector;
  ASSERT_EQ(detector->named_parameters().size(), expected_parameters);
  const auto images = torch::rand({2, 3, 64, 96}, torch::kFloat32);
  const std::array<TextAnnotation, 2> boxes{{
      {{{{12.F, 10.F}, {60.F, 9.F}, {61.F, 28.F}, {13.F, 29.F}}}, false},
      {{{{50.F, 39.F}, {79.F, 39.F}, {79.F, 55.F}, {50.F, 55.F}}}, true}}};
  const auto maps = make_db_targets(64, 96, boxes);
  EXPECT_GT(maps.shrink.sum().item<float>(), 0);
  EXPECT_EQ(maps.shrink_mask[45][60].item<float>(), 0.F);
  EXPECT_GT(maps.threshold_mask.sum().item<float>(), maps.shrink.sum().item<float>());
  const std::array<OcrPoint, 4> repeated{{{10, 10}, {20, 10}, {10, 20}, {10, 20}}};
  const std::array<OcrPoint, 4> collinear{{{10, 10}, {15, 10}, {20, 10}, {10, 20}}};
  const std::array<OcrPoint, 4> inside{{{11, 11}, {13, 11}, {13, 13}, {11, 13}}};
  EXPECT_DOUBLE_EQ(ocr_intersection_area(repeated, collinear), 50);
  EXPECT_DOUBLE_EQ(ocr_intersection_area(collinear, inside), 4);
  const std::array<TextAnnotation, 1> ignored_triangle{{{repeated, true}}};
  const auto ignored_maps = make_db_targets(64, 96, ignored_triangle);
  EXPECT_EQ(ignored_maps.shrink_mask[11][11].item<float>(), 0.F);
  EXPECT_EQ(ignored_maps.shrink_mask[18][18].item<float>(), 1.F);
  const auto duplicate = [](const Tensor& map) { return torch::stack({map, map}); };
  const DetectionTargets targets{duplicate(maps.shrink), duplicate(maps.shrink_mask),
                                 duplicate(maps.threshold), duplicate(maps.threshold_mask)};
  auto optimizer = torch::optim::SGD(detector->parameters(), 1e-3);
  const auto output = detector->forward(images);
  const auto verify_binary_map = [](const Tensor& map) {
    const auto difference = map.select(1, 0) - map.select(1, 1);
    const auto expected = (1 + (-50 * difference).exp()).reciprocal();
    EXPECT_TRUE(torch::equal(map.select(1, 2), expected));
  };
  verify_binary_map(output.maps);
  for (const auto& aux : output.auxiliary) verify_binary_map(aux);
  const DetectionLoss loss = ppocrv6_det_loss(output, targets);
  EXPECT_TRUE(loss.total.isfinite().item<bool>());
  EXPECT_GT(loss.main.item<float>(), 0);
  for (const auto& aux : loss.auxiliary) EXPECT_GT(aux.item<float>(), 0);
  loss.total.backward();
  std::map<std::string, std::pair<Tensor, Tensor>> before;
  for (const auto& param : detector->named_parameters()) {
    const auto name = param.key().substr(0, param.key().find('.'));
    const Tensor gradient = param.value().grad();
    ASSERT_TRUE(gradient.defined()) << param.key();
    EXPECT_TRUE(gradient.isfinite().all().item<bool>()) << param.key();
    if (!name.starts_with("aux") && name != "main") continue;
    if (gradient.abs().sum().item<float>() > 0 && !before.contains(name))
      before.emplace(name, std::make_pair(param.value(), param.value().detach().clone()));
  }
  EXPECT_EQ(before.size(), 4U);
  const auto original = detector->parameters().front().detach().clone();
  optimizer.step();
  EXPECT_FALSE(torch::equal(original, detector->parameters().front()));
  for (const auto& [head, parameter] : before)
    EXPECT_FALSE(torch::equal(parameter.first, parameter.second)) << head;
  detector->eval();
  torch::NoGradGuard guard;
  EXPECT_EQ(detector->detect(images).sizes(), (std::vector<std::int64_t>{2, 1, 64, 96}));
}

TEST(PpOcrTiny, DetectionTraining) {
  verify_detection_training<PpOcrV6TinyDetTraining>(330);
}

TEST(PpOcrSmall, DetectionTraining) {
  verify_detection_training<PpOcrV6SmallDetTraining>(342);
}

TEST(PpOcrMedium, DetectionTraining) {
  verify_detection_training<PpOcrV6MediumDetTraining>(501);
}
#endif

#ifdef JYPPX_TEST_OCR_REFERENCE
std::vector<std::byte> read(const std::filesystem::path& path,
                            std::streamoff limit = 32 * 1024 * 1024) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  const auto size = stream.tellg();
  if (size <= 0 || size > limit) {
    throw std::runtime_error("Bad OCR reference file length");
  }
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), size)) {
    throw std::runtime_error("Cannot read OCR reference file");
  }
  return bytes;
}

Tensor reference(const interop::SafeTensorsView& view, std::string_view name,
                 at::IntArrayRef shape, Dtype dtype = torch::kFloat32) {
  auto tensor = torch::empty(shape, dtype);
  const auto bytes = view.tensor_bytes(name);
  if (bytes.size() != tensor.nbytes()) {
    throw std::runtime_error("Bad OCR reference tensor length");
  }
  std::memcpy(tensor.data_ptr(), bytes.data(), bytes.size());
  return tensor;
}

std::string source_key(const std::string& key) {
  const auto point = key.rfind('.');
  const auto suffix = key.substr(point + 1);
  auto prefix = key.substr(0, point + 1);
  if (suffix == "weight") return prefix + "w_0";
  if (suffix == "bias") return prefix + "b_0";
  if (suffix == "running_mean") return prefix + "w_1";
  if (suffix == "running_var") return prefix + "w_2";
  throw std::runtime_error("Unknown OCR state field");
}

template<class Detector>
void verify_detector_reference(const std::filesystem::path& directory,
                               std::size_t expected_state = 162, std::size_t counters = 0,
                               std::streamoff limit = 32 * 1024 * 1024) {
  const auto weights = read(directory / "detector.pdiparams", limit);
  const auto state_bytes = read(directory / "detector_state.safetensors", limit);
  const auto fixture = read(directory / "detector_forward.safetensors");
  const interop::SafeTensorsView state(state_bytes), outputs(fixture);
  at::set_num_threads(1);
  torch::NoGradGuard guard;
  Detector model(weights);
  const auto parameters = model->named_parameters();
  const auto buffers = model->named_buffers();
  ASSERT_EQ(parameters.size() + buffers.size(), expected_state + counters);
  ASSERT_EQ(state.directory().tensors.size(), expected_state);
  const auto compare = [&](const auto& entry) {
    EXPECT_TRUE(torch::equal(
        entry.value(), reference(state, source_key(entry.key()), entry.value().sizes())))
        << entry.key();
  };
  for (const auto& entry : parameters) compare(entry);
  for (const auto& entry : buffers) {
    if (entry.key().ends_with(".num_batches_tracked")) {
      ASSERT_GT(counters, 0U);
      --counters;
      EXPECT_EQ(entry.value().template item<std::int64_t>(), 0);
    } else {
      compare(entry);
    }
  }
  EXPECT_EQ(counters, 0U);
  const auto compare_forward = [&](const Tensor& images, const Tensor& expected,
                                   const std::string& label) {
    SCOPED_TRACE(label);
    const Tensor actual = model->forward(images);
    ASSERT_EQ(actual.sizes(), expected.sizes());
    std::ostringstream measured;
    measured << (actual - expected).abs().max().template item<double>();
    ::testing::Test::RecordProperty("detector_max_abs_" + label, measured.str());
    EXPECT_TRUE(torch::allclose(actual, expected, 2e-4, 2e-5)) << measured.str();
    EXPECT_TRUE(torch::equal(actual > 0.2, expected > 0.2));
  };
  for (const auto [height, width] :
       std::array<std::pair<std::int64_t, std::int64_t>, 3>{{{32, 32}, {64, 96}, {128, 160}}}) {
    const auto suffix = std::to_string(height);
    const auto images = reference(outputs, "input_" + suffix, {2, 3, height, width});
    const auto expected = reference(outputs, "output_" + suffix, {2, 1, height, width});
    compare_forward(images, expected, suffix);
  }
  const auto& tensors = outputs.directory().tensors;
  if (std::any_of(tensors.begin(), tensors.end(), [](const auto& field) {
        return field.name == "real_input";
      })) {
    const auto images = reference(outputs, "real_input", {1, 3, 384, 640});
    const auto expected = reference(outputs, "real_output", {1, 1, 384, 640});
    ASSERT_TRUE((expected > 0.2).any().item<bool>());
    compare_forward(images, expected, "real_page");
  }
  EXPECT_THROW(model->forward(torch::zeros({1, 3, 48, 64})), InvalidArgument);
}

TEST(PpOcrTiny, DetectorReference) {
  verify_detector_reference<PpOcrV6TinyDet>(std::filesystem::current_path());
}

TEST(PpOcrSmall, DetectorReference) {
  verify_detector_reference<PpOcrV6SmallDet>(std::filesystem::current_path());
}

TEST(PpOcrMedium, DetectorReference) {
  verify_detector_reference<PpOcrV6MediumDet>(std::filesystem::current_path(), 257, 4, 64 * 1024 * 1024);
}

TEST(PpOcrMedium, DetectorTrainingInitialization) {
  at::set_num_threads(1);
  const torch::NoGradGuard guard;
  const auto weights = read("detector.pdiparams", 64 * 1024 * 1024);
  PpOcrV6MediumDet deployment(weights);
  PpOcrV6MediumDetTraining training(weights);
  ASSERT_TRUE(training->is_training());
  EXPECT_EQ(training->named_parameters().size(), 501);
  EXPECT_EQ(training->named_buffers().size(), 366);
  training->eval();

  const auto fixture = read("detector_forward.safetensors");
  const interop::SafeTensorsView outputs(fixture);
  const auto check_transfer = [&](const Tensor& image) {
    const auto expected = deployment->forward(image);
    const auto actual = training->detect(image);
    EXPECT_TRUE(torch::allclose(actual, expected, 2e-4, 2e-5))
        << (actual - expected).abs().max().item<double>();
    EXPECT_TRUE(torch::equal(actual > 0.2, expected > 0.2));
  };
  check_transfer(reference(outputs, "input_64", {2, 3, 64, 96}));
  const auto& tensors = outputs.directory().tensors;
  if (std::any_of(tensors.begin(), tensors.end(), [](const auto& field) {
        return field.name == "real_input";
      }))
    check_transfer(reference(outputs, "real_input", {1, 3, 384, 640}));
}

TEST(PpOcrSmall, DetectorTrainingInitialization) {
  const auto weights = read("detector.pdiparams");
  const auto fixture = read("detector_forward.safetensors");
  const interop::SafeTensorsView outputs(fixture);
  at::set_num_threads(1);
  PpOcrV6SmallDetTraining training(weights);
  ASSERT_TRUE(training->is_training());
  training->eval();
  ASSERT_EQ(training->named_parameters().size(), 342);
  ASSERT_EQ(training->named_buffers().size(), 258);
  torch::NoGradGuard guard;
  for (const auto [height, width] :
       std::array<std::pair<std::int64_t, std::int64_t>, 3>{{
           {32, 32}, {64, 96}, {128, 160}}}) {
    const auto suffix = std::to_string(height);
    const auto images = reference(outputs, "input_" + suffix, {2, 3, height, width});
    const auto expected = reference(outputs, "output_" + suffix, {2, 1, height, width});
    const auto actual = training->detect(images);
    ASSERT_EQ(actual.sizes(), expected.sizes());
    EXPECT_TRUE(torch::allclose(actual, expected, 2e-4, 2e-5))
        << height << "x" << width << " max_abs="
        << (actual - expected).abs().max().item<double>();
    EXPECT_TRUE(torch::equal(actual > 0.2, expected > 0.2));
  }
  auto corrupt = weights;
  corrupt.back() ^= std::byte{1};
  EXPECT_THROW(PpOcrV6SmallDetTrainingImpl{corrupt}, CompatibilityError);
}

TEST(PpOcrTiny, TrainingLossReference) {
  at::set_num_threads(1);
  const auto fixture = read("training_loss.safetensors");
  const interop::SafeTensorsView view(fixture);
  const auto close = [](std::string_view name, const Tensor& actual, const Tensor& expected) {
    SCOPED_TRACE(name);
    EXPECT_TRUE(torch::allclose(actual, expected.reshape(actual.sizes()), 2e-4, 2e-5))
        << (actual - expected.reshape(actual.sizes())).abs().max().item<double>();
  };
  const RecognitionTargets targets{reference(view, "labels", {2, 2}, torch::kInt64),
                                   reference(view, "tokens", {2, 4}, torch::kInt64),
                                   reference(view, "lengths", {2}, torch::kInt64)};
  RecognitionTrainingOutput rec{
      reference(view, "ctc", {2, 40, ppocrv6_tiny_rec_classes}).set_requires_grad(true),
      reference(view, "nrtr", {2, 3, ppocrv6_tiny_nrtr_classes}).set_requires_grad(true)};
  const auto recognition_loss = ppocrv6_tiny_rec_loss(rec, targets);
  close("ctc_loss", recognition_loss.ctc, reference(view, "ctc_loss", {}));
  close("nrtr_loss", recognition_loss.nrtr, reference(view, "nrtr_loss", {}));
  recognition_loss.total.backward();
  close("ctc_gradient", rec.ctc_logits.grad(), reference(view, "ctc_gradient", rec.ctc_logits.sizes()));
  close("nrtr_gradient", rec.nrtr_logits.grad(), reference(view, "nrtr_gradient", rec.nrtr_logits.sizes()));

  constexpr std::array fields{"maps", "aux_maps_p4", "aux_maps_p3", "aux_maps_p2"};
  std::array<Tensor, 4> predictions;
  for (std::size_t i = 0; i < fields.size(); ++i)
    predictions[i] = reference(view, fields[i], {2, 3, 8, 11}).set_requires_grad(true);
  const DetectionTargets supervision{
      reference(view, "shrink", {2, 8, 11}), reference(view, "shrink_mask", {2, 8, 11}),
      reference(view, "threshold", {2, 8, 11}), reference(view, "threshold_mask", {2, 8, 11})};
  const auto det = ppocrv6_tiny_det_loss(
      {predictions[0], {predictions[1], predictions[2], predictions[3]}}, supervision);
  close("db_loss", det.total, reference(view, "db_loss", {}));
  close("db_main", det.main, reference(view, "db_main", {}));
  for (std::size_t i = 0; i < det.auxiliary.size(); ++i) {
    const auto key = "db_aux" + std::to_string(i);
    close(key, det.auxiliary[i], reference(view, key, {}));
  }
  det.total.backward();
  for (std::size_t i = 0; i < fields.size(); ++i) {
    const auto key = std::string(fields[i]) + "_gradient";
    close(key, predictions[i].grad(), reference(view, key, predictions[i].sizes()));
  }
}

#ifdef JYPPX_TEST_OCR_PIPELINE
TEST(PpOcrTiny, WholeImage) {
  const auto dir = std::filesystem::current_path();
  const auto detector = read(dir / "detector.pdiparams");
  const auto recognizer = read(dir / "inference.pdiparams");
  const auto dictionary = read(dir / "dictionary.txt");
  const auto asset = read(dir / "pipeline_image.safetensors");
  const interop::SafeTensorsView image_file(asset);
  std::vector<std::int64_t> shape;
  for (auto dimension : image_file.directory().tensors.at(0).shape) {
    shape.push_back(static_cast<std::int64_t>(dimension));
  }
  const auto image = reference(image_file, "image_rgb", shape, torch::kUInt8);
  at::set_num_threads(1);
  PpOcrV6TinyPipeline pipeline(detector, recognizer, dictionary);
  const auto result = pipeline.recognize(image);
  ASSERT_FALSE(result.empty());
  EXPECT_TRUE(pipeline.recognize(torch::full({64, 64, 3}, 255, torch::kUInt8)).empty());
  RecordProperty("recognized_lines", static_cast<int>(result.size()));
  bool nonempty = false;
  for (const auto& line : result) {
    nonempty |= !line.recognition.text.empty();
    EXPECT_GE(line.region.detection_score, 0.4);
    for (const auto& point : line.region.vertices) {
      EXPECT_GE(point.x, 0);
      EXPECT_GE(point.y, 0);
      EXPECT_LT(point.x, image.size(1));
      EXPECT_LT(point.y, image.size(0));
    }
  }
  EXPECT_TRUE(nonempty);
}
#endif

TEST(PpOcrTiny, PaddleReference) {
  const auto directory = std::filesystem::current_path();
  const auto bytes = read(directory / "inference.pdiparams");
  const auto dictionary_bytes = read(directory / "dictionary.txt");
  const auto state_bytes = read(directory / "paddle_state.safetensors");
  const auto output_bytes = read(directory / "paddle.safetensors");
  const interop::SafeTensorsView expected_state(state_bytes);
  const interop::SafeTensorsView expected_outputs(output_bytes);
  auto corrupt = bytes;
  corrupt.back() ^= std::byte{1};
  EXPECT_THROW(PpOcrV6TinyRecImpl{corrupt}, CompatibilityError);

  at::set_num_threads(1);
  torch::NoGradGuard guard;
  PpOcrV6TinyRec model(bytes);
  PpOcrV6TinyDictionary dictionary(dictionary_bytes);
  std::int64_t parameters = 0;
  ASSERT_EQ(model->named_parameters().size(), 82);
  ASSERT_EQ(model->named_buffers().size(), 8);
  ASSERT_EQ(expected_state.directory().tensors.size(), 90);
  for (const auto& entry : model->named_parameters()) {
    parameters += entry.value().numel();
    const auto expected = reference(expected_state, source_key(entry.key()),
                                    entry.value().sizes());
    EXPECT_TRUE(torch::equal(entry.value(), expected)) << entry.key();
  }
  for (const auto& entry : model->named_buffers()) {
    EXPECT_TRUE(torch::equal(entry.value(),
                             reference(expected_state, source_key(entry.key()),
                                       entry.value().sizes())))
        << entry.key();
  }
  EXPECT_EQ(parameters, 1103710);

  const auto adapter = create_ppocrv6_tiny_rec(bytes);
  for (const auto width : std::array<std::int64_t, 3>{32, 95, 320}) {
    SCOPED_TRACE(width);
    const auto indices = torch::arange(2 * 3 * 48 * width, torch::kInt32);
    const auto images =
        (((indices * 71).remainder(257).to(torch::kFloat32) - 128) / 128)
            .reshape({2, 3, 48, width});
    const auto expected =
        reference(expected_outputs, "probabilities_" + std::to_string(width),
                  {2, (width + 3) / 8, ppocrv6_tiny_rec_classes});
    const auto actual = model->forward(images);
    ASSERT_EQ(actual.sizes(), expected.sizes());
    const auto maximum_error = (actual - expected).abs().max().item<double>();
    RecordProperty("max_abs_width_" + std::to_string(width), maximum_error);
    EXPECT_TRUE(torch::allclose(actual, expected, 2e-4, 2e-5)) << maximum_error;
    EXPECT_TRUE(torch::equal(actual.argmax(2), expected.argmax(2)));
    const auto decoded = dictionary.decode(actual);
    const auto decoded_reference = dictionary.decode(expected);
    for (std::size_t i = 0; i < decoded.size(); ++i) {
      EXPECT_EQ(decoded[i].text, decoded_reference[i].text);
      EXPECT_NEAR(decoded[i].confidence, decoded_reference[i].confidence, 2e-5);
    }
    const auto captured =
        adapter.invoke(nn::Invocation{{images}, {}}).value.toTensor();
    EXPECT_TRUE(torch::equal(captured, actual));
    const auto features = model->forward_features(images);
    ASSERT_EQ(features.size(), 5);
    EXPECT_EQ(features.back().sizes(),
              (std::vector<std::int64_t>{2, 160, 3, (width + 3) / 4}));
  }

  auto probabilities = torch::zeros({2, 6, ppocrv6_tiny_rec_classes});
  const std::vector<std::int64_t> token_ids{
      1, 1, 0, 1, ppocrv6_tiny_rec_classes - 1, 0, 0, 0, 0, 0, 0, 0};
  const auto tokens = torch::tensor(token_ids, torch::kInt64).view({2, 6, 1});
  probabilities.scatter_(2, tokens, 0.75);
  const auto decoded = dictionary.decode(probabilities);
  ASSERT_EQ(decoded.size(), 2);
  EXPECT_EQ(decoded[0].text, "!! ");
  EXPECT_EQ(decoded[0].confidence, 0.75);
  EXPECT_TRUE(decoded[1].text.empty());
  EXPECT_EQ(decoded[1].confidence, 0.0);
  EXPECT_THROW(model->forward(torch::zeros({1, 3, 48, 4})), InvalidArgument);
  model->train();
  EXPECT_THROW(model->forward(torch::zeros({1, 3, 48, 32})), InvalidArgument);
}
#endif
}  // namespace
}  // namespace jyppx::liuding::models::ocr
