// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.

#include "../../../src/jyppx/liuding/vision/models/yolo/blocks.hpp"
#include "../../../src/jyppx/liuding/vision/ops/batched_stem_gradient.hpp"
#include "yolo_attention_cuda_sm75_reference.hpp"
#include "yolo_attention_cuda_sm86_reference.hpp"
#include "yolo_attention_reference.hpp"
#include "yolo_query_attention_reference.hpp"

#include <jyppx/liuding/optim/sgd_adapter.hpp>
#include <jyppx/liuding/training/amp/autocast.hpp>
#include <jyppx/liuding/training/amp/grad_scaler.hpp>
#include <jyppx/liuding/vision/models/extended/rtdetr.hpp>
#include <jyppx/liuding/vision/models/yolo/model.hpp>
#include <jyppx/liuding/vision/tasks/extended.hpp>
#include <jyppx/liuding/vision/tasks/rtdetr.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>

#include <torch/torch.h>

#if defined(JYPPX_TEST_VISION_CUDA_DEVICE)
#include <ATen/cuda/CUDAContextLight.h>
#if defined(USE_ROCM)
#include <ATen/hip/HIPGraph.h>
#include <c10/hip/HIPGuard.h>
#else
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace jyppx::liuding::vision::tasks {
void PrintTo(const CapabilityRecord& entry, std::ostream* output) {
  *output << entry.architecture << '_' << task_name(entry.task) << '_'
          << entry.variant;
}
}  // namespace jyppx::liuding::vision::tasks

namespace jyppx::liuding::vision::tests {
namespace {
namespace t = tasks;
using K = t::TaskKind;
using I = std::int64_t;

class VisionModelTraining
    : public ::testing::TestWithParam<t::CapabilityRecord> {};

TEST(VisionModelGraph, SppfActivationFollowsFrozenLegacyAndExtendedConfigs) {
  namespace y = models::yolo;
  namespace d = models::yolo::detail;
  torch::set_num_threads(1);
  struct Case {
    y::Family family;
    y::Variant variant;
    bool first_active;
  };
  for (const auto& scenario :
       {Case{y::Family::v8, y::Variant::p5, true},
        Case{y::Family::v8, y::Variant::ghost_p6, true},
        Case{y::Family::yolo26, y::Variant::p5, false}}) {
    const y::ModelOptions options{.family = scenario.family,
                                  .variant = scenario.variant,
                                  .num_classes = 3};
    EXPECT_TRUE(y::describe_model(options).revision.starts_with(
        scenario.first_active ? "native-yolo-graph/v2/"
                              : "native-yolo-graph/v4/"));
    auto model = y::create_model(options);
    bool found = false;
    for (const auto& item : model.state().module().named_modules()) {
      auto sppf = std::dynamic_pointer_cast<d::Sppf>(item.value());
      if (!sppf) continue;
      found = true;
      SCOPED_TRACE(item.key());
      auto first = std::dynamic_pointer_cast<d::Conv>(sppf->a);
      ASSERT_TRUE(first);
      EXPECT_EQ(first->activation, scenario.first_active);
      // With zeroed projections and a negative BN bias, the first output is
      // SiLU(-1) for the legacy graph and exactly -1 for the extended graph.
      sppf->eval();
      {
        torch::NoGradGuard guard;
        first->conv->weight.zero_();
        first->bn->weight.zero_();
        first->bn->bias.fill_(-1);
      }
      const auto input =
          torch::zeros({1, first->conv->options.in_channels(), 3, 3});
      const auto output = sppf->a->run(input);
      const auto expected =
          scenario.first_active ? -1.0 / (1.0 + std::exp(1.0)) : -1.0;
      EXPECT_TRUE(torch::allclose(output, torch::full_like(output, expected),
                                  1e-6, 1e-7));
    }
    EXPECT_TRUE(found);
  }
}

void check_spatial_attention_reference(const Device& device,
                                       c10::ScalarType dtype,
                                       bool signed_adjoints = false) {
  namespace d = models::yolo::detail;
  namespace r = yolo_attention_reference;
  struct Packed final : d::Unit {
    Tensor value;
    explicit Packed(const Tensor& tensor) {
      value = register_parameter("value", tensor.clone());
    }
    Tensor run(const Tensor&) override { return value; }
  };
  struct Zero final : d::Unit {
    Tensor run(const Tensor& x) override { return torch::zeros_like(x); }
  };
  const auto tensor = [&](const auto& values, std::vector<I> shape) {
    return torch::tensor(std::vector<float>(values.begin(), values.end()))
        .view(shape)
        .to(device, dtype);
  };
  if (signed_adjoints) {
    const auto packed = (((torch::arange(24 * 128, torch::kInt64) * 37)
                              .remainder(101)
                              .to(torch::kFloat32) -
                          50)
                             .view({1, 24, 1, 128}) /
                         23)
                            .to(device, dtype);
    auto projection = std::make_shared<Packed>(packed);
    d::Attention attention(12, 2);
    attention.qkv = projection;
    attention.projection = std::make_shared<d::Identity>();
    attention.positional = std::make_shared<Zero>();
    const auto output = attention.run(torch::zeros(
        {1, 12, 1, 128}, torch::TensorOptions().device(device).dtype(dtype)));
    const auto adjoint = (((torch::arange(output.numel(), torch::kInt64) * 29)
                               .remainder(97)
                               .to(torch::kFloat32) -
                           48)
                              .view(output.sizes())
                              .to(device) /
                          31);
    ((output.to(torch::kFloat32) * adjoint).sum() * 512).backward();
#if defined(USE_ROCM)
    const auto expected = tensor(r::fp16_autocast_gradient, {1, 24, 1, 128});
#elif defined(JYPPX_TEST_VISION_CUDA_DEVICE)
    const auto* properties = at::cuda::getDeviceProperties(device.index());
    Tensor expected;
    if (properties->major == 7 && properties->minor == 5) {
      expected =
          tensor(yolo_attention_cuda_sm75_reference::fp16_autocast_gradient,
                 {1, 24, 1, 128});
    } else if (properties->major == 8 && properties->minor == 6) {
      expected =
          tensor(yolo_attention_cuda_sm86_reference::fp16_autocast_gradient,
                 {1, 24, 1, 128});
    } else {
      GTEST_SKIP() << "Official signed-adjoint fixture is pinned to sm75/sm86";
    }
#else
    GTEST_SKIP() << "Signed-adjoint fixture requires ROCm or CUDA build";
    const Tensor expected;
#endif
    EXPECT_TRUE(torch::allclose(projection->value.grad(), expected, 2e-4, 2e-5))
        << (projection->value.grad() - expected).abs().max().item<double>();
    return;
  }
  const auto packed =
      dtype == torch::kFloat32 ? r::fp32_packed : r::fp16_packed;
  auto projection = std::make_shared<Packed>(tensor(packed, {1, 24, 2, 3}));
  d::Attention attention(12, 2);
  attention.qkv = projection;
  attention.projection = std::make_shared<d::Identity>();
  attention.positional = std::make_shared<Zero>();
  // The fixed official forward isolates attention from convolution kernels.
  // A non-power-of-two key width exposes premature FP16 query rounding.
  const auto output = attention.run(torch::zeros(
      {1, 12, 2, 3}, torch::TensorOptions().device(device).dtype(dtype)));
  output.to(torch::kFloat32).square().mean().backward();
  const auto expected_output =
      tensor(dtype == torch::kFloat32 ? r::fp32_output : r::fp16_output,
             {1, 12, 2, 3});
  const auto expected_gradient =
      tensor(dtype == torch::kFloat32 ? r::fp32_gradient : r::fp16_gradient,
             {1, 24, 2, 3});
  const auto rtol = dtype == torch::kFloat32 ? 2e-5 : 2e-4;
  const auto atol = dtype == torch::kFloat32 ? 2e-6 : 2e-5;
  EXPECT_TRUE(torch::allclose(output, expected_output, rtol, atol))
      << (output - expected_output).abs().max().item<double>();
  EXPECT_TRUE(
      torch::allclose(projection->value.grad(), expected_gradient, rtol, atol))
      << (projection->value.grad() - expected_gradient)
             .abs()
             .max()
             .item<double>();
}

TEST(VisionModelGraph, SpatialAttentionCpuMatchesOfficialOutputAndGradients) {
  check_spatial_attention_reference(Device(torch::kCPU), torch::kFloat32);
  check_spatial_attention_reference(Device(torch::kCPU), torch::kFloat16);
}

TEST(VisionModelGraph, SpatialAttentionCudaMatchesOfficialOutputAndGradients) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA device unavailable";
  check_spatial_attention_reference(Device(torch::kCUDA, 0), torch::kFloat32);
  check_spatial_attention_reference(Device(torch::kCUDA, 0), torch::kFloat16);
}

TEST(VisionModelGraph, SpatialAttentionCudaMatchesOfficialAutocastAdjoints) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA device unavailable";
  check_spatial_attention_reference(Device(torch::kCUDA, 0), torch::kFloat16,
                                    true);
}

TEST(VisionModelGraph, SpatialAttentionRevisionPreservesUnaffectedFamilies) {
  namespace y = models::yolo;
  for (const auto family : {y::Family::v8, y::Family::yolo11, y::Family::yolo12,
                            y::Family::yolo26}) {
    const auto definition = y::describe_model({.family = family});
    EXPECT_TRUE(definition.revision.starts_with(
        family == y::Family::yolo11 || family == y::Family::yolo26
            ? "native-yolo-graph/v4/"
        : family == y::Family::v8 ? "native-yolo-graph/v2/"
                                  : "native-yolo-graph/v1/"));
  }
}

TEST(VisionModelGraph, Yolo12SerializedAreaPositionBiasHasExplicitTopology) {
  namespace y = models::yolo;
  y::ModelOptions original;
  original.family = y::Family::yolo12;
  const auto original_model = y::create_model(original);
  std::size_t original_biases = 0;
  for (const auto& item : original_model.state().module().named_parameters())
    if (item.key().find("attn.pe.conv.bias") != std::string::npos)
      ++original_biases;
  EXPECT_EQ(original_biases, 0U);
  EXPECT_TRUE(y::describe_model(original).revision.starts_with(
      "native-yolo-graph/v1/"));

  auto checkpoint_profile = original;
  checkpoint_profile.yolo12_area_attention_positional_bias = true;
  EXPECT_TRUE(y::describe_model(checkpoint_profile).revision.starts_with(
      "native-yolo-graph/v6/"));
  const auto checkpoint_model = y::create_model(checkpoint_profile);
  std::size_t total_biases = 0, layer_six_biases = 0, layer_eight_biases = 0;
  for (const auto& item : checkpoint_model.state().module().named_parameters()) {
    const auto& name = item.key();
    if (name.find("attn.pe.conv.bias") == std::string::npos) continue;
    ++total_biases;
    if (name.find("model.6.") != std::string::npos) {
      ++layer_six_biases;
      EXPECT_EQ(item.value().numel(), 64);
    }
    if (name.find("model.8.") != std::string::npos) {
      ++layer_eight_biases;
      EXPECT_EQ(item.value().numel(), 128);
    }
  }
  EXPECT_EQ(total_biases, 8U);
  EXPECT_EQ(layer_six_biases, 4U);
  EXPECT_EQ(layer_eight_biases, 4U);

  auto invalid = checkpoint_profile;
  invalid.family = y::Family::yolo11;
  EXPECT_THROW(y::describe_model(invalid), InvalidArgument);
}

void check_query_attention_reference(const Device& device,
                                     c10::ScalarType dtype) {
  namespace d = models::yolo::detail;
  namespace r = yolo_query_attention_reference;
  struct Packed final : d::Unit {
    Tensor value;
    explicit Packed(const Tensor& input) {
      value = register_parameter("value", input.clone());
    }
    Tensor run(const Tensor&) override { return value; }
  };
  struct Zero final : d::Unit {
    Tensor run(const Tensor& input) override {
      return torch::zeros_like(input);
    }
  };
  const auto packed = (((torch::arange(24 * 128, torch::kInt64) * 37)
                            .remainder(101)
                            .to(torch::kFloat32) -
                        50)
                           .view({1, 24, 1, 128}) /
                       23)
                          .to(device, dtype);
  auto projection = std::make_shared<Packed>(packed);
  d::Attention attention(12, 2, false, 1, true);
  attention.qkv = projection;
  attention.projection = std::make_shared<d::Identity>();
  attention.positional = std::make_shared<Zero>();
  Tensor output, loss;
  {
    std::unique_ptr<training::amp::AutocastGuard> autocast;
    if (dtype != torch::kFloat32)
      autocast = std::make_unique<training::amp::AutocastGuard>(
          c10::DeviceType::CUDA, dtype);
    output = attention
                 .run(torch::zeros({1, 12, 1, 128},
                                   torch::TensorOptions().device(device)))
                 .to(torch::kFloat32);
    const auto adjoint = (((torch::arange(output.numel(), torch::kInt64) * 29)
                               .remainder(97)
                               .to(torch::kFloat32) -
                           48)
                              .view(output.sizes())
                              .to(device) /
                          31);
    loss = (output * adjoint).sum() * 512;
  }
  loss.backward();
  const auto tensor = [&](const auto& values, std::vector<I> shape) {
    return torch::tensor(std::vector<float>(values.begin(), values.end()))
        .view(shape)
        .to(device);
  };
  Tensor expected_output, expected_gradient;
  if (device.is_cpu()) {
    expected_output = tensor(r::cpu_output, {1, 12, 1, 128});
    expected_gradient = tensor(r::cpu_gradient, {1, 24, 1, 128});
  } else if (dtype == torch::kFloat32) {
    expected_output = tensor(r::rocm_output, {1, 12, 1, 128});
    expected_gradient = tensor(r::rocm_gradient, {1, 24, 1, 128});
  } else if (dtype == torch::kFloat16) {
    expected_output = tensor(r::fp16_output, {1, 12, 1, 128});
    expected_gradient = tensor(r::fp16_gradient, {1, 24, 1, 128});
  } else {
    expected_output = tensor(r::bf16_output, {1, 12, 1, 128});
    expected_gradient = tensor(r::bf16_gradient, {1, 24, 1, 128});
  }
  EXPECT_TRUE(torch::allclose(output, expected_output, 2e-4, 2e-5));
  EXPECT_TRUE(torch::allclose(projection->value.grad().to(torch::kFloat32),
                              expected_gradient, 2e-4, 2e-5));
}

TEST(VisionModelGraph, QueryScalingCpuMatchesNewerOfficialReference) {
  check_query_attention_reference(Device(torch::kCPU), torch::kFloat32);
}

TEST(VisionModelGraph, QueryScalingRocmMatchesNewerOfficialReference) {
#if defined(USE_ROCM)
  if (!torch::cuda::is_available()) GTEST_SKIP() << "ROCm device unavailable";
  for (const auto dtype :
       {torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
    SCOPED_TRACE(c10::toString(dtype));
    check_query_attention_reference(Device(torch::kCUDA, 0), dtype);
  }
#else
  GTEST_SKIP() << "Fixed signed adjoints are pinned to gfx1100 ROCm";
#endif
}

TEST(VisionModelGraph, QueryScalingBindsRevisionAndEverySpatialBlock) {
  namespace y = models::yolo;
  namespace d = models::yolo::detail;
  for (const auto family : {y::Family::yolo11, y::Family::yolo26}) {
    y::ModelOptions options{.family = family, .num_classes = 3};
    auto original = y::create_model(options);
    options.scale_attention_queries = true;
    auto candidate = y::create_model(options);
    EXPECT_TRUE(y::describe_model(options).revision.starts_with(
        "native-yolo-graph/v5/"));
    const auto old_parameters = original.state().named_parameters();
    const auto new_parameters = candidate.state().named_parameters();
    ASSERT_EQ(old_parameters.size(), new_parameters.size());
    for (const auto& p : old_parameters)
      EXPECT_EQ(p.value().sizes(), new_parameters[p.key()].sizes());
    std::size_t count = 0;
    for (const auto& module : candidate.state().module().named_modules()) {
      auto attention = std::dynamic_pointer_cast<d::Attention>(module.value());
      if (!attention) continue;
      ++count;
      EXPECT_TRUE(attention->scale_queries);
      EXPECT_FALSE(attention->area_attention);
    }
    EXPECT_GT(count, 0U);
  }
  for (const auto family : {y::Family::v8, y::Family::yolo12}) {
    y::ModelOptions options{.family = family};
    options.scale_attention_queries = true;
    EXPECT_THROW(y::describe_model(options), InvalidArgument);
  }
}

c10::IValue on_device(const c10::IValue& value, const Device& device) {
  if (value.isTensor()) return value.toTensor().to(device);
  if (value.isTuple()) {
    std::vector<c10::IValue> elements;
    for (const auto& element : value.toTupleRef().elements())
      elements.push_back(on_device(element, device));
    return c10::ivalue::Tuple::create(std::move(elements));
  }
  throw std::runtime_error("Unexpected task fixture target type");
}

void train(const t::CapabilityRecord& entry, const Device& device,
           c10::ScalarType dtype, bool scale_queries = false,
           bool yolo12_area_position_bias = false) {
  // The classic 4096-wide VGG region head needs a separate memory admission.
  if (entry.architecture == "fast_rcnn_vgg16" &&
      std::getenv("JYPPX_LIUDING_VISION_VGG_RESOURCE_GATE") == nullptr)
    GTEST_SKIP()
        << "Classic VGG region training requires explicit memory admission";
  torch::set_num_threads(1);
  torch::manual_seed(7);
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = entry.architecture;
  recipe.model.task = entry.task;
  recipe.model.variant = entry.variant;
  recipe.model.num_classes = 3;
  recipe.model.scale_yolo_attention_queries = scale_queries;
  recipe.model.yolo12_area_attention_positional_bias =
      yolo12_area_position_bias;
  recipe.device = device;
  recipe.training.source = "__execution_fixture__";
  recipe.classification_root = "__execution_fixture__";
  recipe.extension.training_manifest = "__execution_fixture__";
  if (entry.architecture.starts_with("simmim_vit"))
    recipe.extension.model_patch_size = 16;
  const I minimum_side = (std::max)(I{64}, entry.minimum_input_size);
  const I side = (minimum_side + entry.input_divisor - 1) /
                 entry.input_divisor * entry.input_divisor;
  const I height = entry.fixed_input_size[0] ? entry.fixed_input_size[0] : side;
  const I width = entry.fixed_input_size[1] ? entry.fixed_input_size[1] : side;
  recipe.data.letterbox.canvas = {static_cast<std::uint32_t>(width),
                                  static_cast<std::uint32_t>(height)};
  auto binding = t::bind_task(recipe);
  auto image = torch::randn({2, 3, height, width});
  nn::Invocation invocation{{image}, {}};
  const auto boxes =
      torch::tensor({0., 0., 8., 8., 32., 32., 1., 1., 12., 12., 40., 40.})
          .view({2, 6});
  std::optional<c10::IValue> target;
  if (entry.component == "models_rcnn") {
    invocation.positional.insert(
        invocation.positional.end(),
        {boxes, torch::tensor({float(height), float(width)})
                    .view({1, 2})
                    .expand({2, 2})});
    target = boxes;
    if (entry.architecture == "mask_rcnn_resnet50_fpn")
      target =
          c10::ivalue::Tuple::create({boxes, torch::ones({2, height, width}),
                                      torch::empty({0}), torch::empty({0})});
  } else if (entry.architecture.starts_with("rtdetr_")) {
    invocation.positional.push_back(boxes);
    target = boxes;
  } else if (entry.requires_external_proposals) {
    auto rois = torch::cat({boxes.slice(1, 0, 1), boxes.slice(1, 2, 6)}, 1);
    invocation.positional.insert(invocation.positional.end(),
                                 {rois, boxes,
                                  torch::tensor({float(height), float(width)})
                                      .view({1, 2})
                                      .expand({2, 2})});
    target = boxes;
  } else if (entry.architecture.starts_with("yoloe_") ||
             entry.architecture.starts_with("yoloworld_")) {
    invocation.positional.push_back(torch::randn({2, 3, 512}));
    invocation.positional.push_back(torch::ones({2, 3, height / 8, width / 8}));
    auto masks = torch::zeros({2, height, width});
    masks[0].slice(0, 8, 32).slice(1, 8, 32).fill_(1);
    masks[1].slice(0, 12, 40).slice(1, 12, 40).fill_(1);
    target = c10::ivalue::Tuple::create(
        {boxes, masks, torch::empty({0}), torch::empty({0})});
  } else if (entry.task == K::pretrain_simmim) {
    auto mask = torch::ones({2, height / recipe.extension.model_patch_size,
                             width / recipe.extension.model_patch_size},
                            torch::kBool);
    invocation.positional.push_back(mask);
    target = c10::ivalue::Tuple::create({image, mask});
  } else if (entry.task == K::semantic_segment) {
    target = torch::zeros({2, height, width}, torch::kInt64);
  } else if (entry.task == K::depth) {
    target = c10::ivalue::Tuple::create(
        {torch::ones({2, 1, height, width}),
         torch::ones({2, 1, height, width}, torch::kBool)});
  } else if (entry.task == K::classify_multilabel) {
    target = c10::ivalue::Tuple::create(
        {torch::zeros({2, 3}), torch::ones({2, 3}, torch::kBool)});
  } else if (entry.task == K::classify) {
    target = torch::tensor({0, 1}, torch::kInt64);
  } else if (entry.task == K::reid) {
    // A valid P=2,K=2 batch exercises the triplet term as well as CE.
    image = torch::randn({4, 3, height, width});
    invocation.positional[0] = image;
    target = torch::tensor({0, 0, 1, 1}, torch::kInt64);
  } else if (entry.task == K::instance_segment) {
    auto masks = torch::zeros({2, height, width});
    masks[0].slice(0, 8, 32).slice(1, 8, 32).fill_(1);
    masks[1].slice(0, 12, 40).slice(1, 12, 40).fill_(1);
    target = c10::ivalue::Tuple::create(
        {boxes, masks, torch::empty({0}), torch::empty({0})});
  } else if (entry.task == K::pose) {
    auto keypoints = torch::full({2, 17, 3}, 20.);
    keypoints.select(2, 2).fill_(2);
    target = c10::ivalue::Tuple::create(
        {boxes, torch::empty({0}), keypoints, torch::empty({0})});
  } else if (entry.task == K::obb) {
    auto oriented =
        torch::tensor({20., 20., 24., 24., .2, 26., 26., 28., 28., -.3})
            .view({2, 5});
    target = c10::ivalue::Tuple::create(
        {boxes, torch::empty({0}), torch::empty({0}), oriented});
  } else {
    target = boxes;
  }
  binding.model->state().to(device);
  for (auto& value : invocation.positional) value = on_device(value, device);
  target = on_device(*target, device);
  binding.model->state().train();
  data::BatchEnvelope envelope;
  training::StepContext context;
  training::StepOutput output;
  {
    std::unique_ptr<training::amp::AutocastGuard> autocast;
    if (dtype != torch::kFloat32)
      autocast = std::make_unique<training::amp::AutocastGuard>(
          c10::DeviceType::CUDA, dtype);
    output =
        binding.step({*binding.model, envelope, invocation, target, context});
  }
  ASSERT_TRUE(output.loss.defined());
  ASSERT_EQ(output.loss.numel(), 1);
  ASSERT_EQ(output.loss.device(), device);
  ASSERT_EQ(output.sample_count, image.size(0));
  ASSERT_TRUE(torch::isfinite(output.loss).item<bool>());
  training::amp::GradScaler scaler(
      {.init_scale = 8, .enabled = dtype == torch::kFloat16});
  scaler.scale(output.loss).backward();
  std::vector<optim::OptimizerParameterBinding> parameters;
  std::vector<std::pair<Tensor, Tensor>> frozen;
  for (const auto& item : binding.model->state().named_parameters())
    if (item.value().requires_grad())
      parameters.push_back(
          {.parameter_id = item.key(), .parameter = item.value()});
    else
      frozen.emplace_back(item.value(), item.value().detach().clone());
  auto optimizer = std::make_shared<optim::SgdOptimizerAdapter>(
      "vision.optimizer", std::vector<optim::SgdParameterGroup>{
                              {.group_id = "main",
                               .parameters = std::move(parameters),
                               .options = {.learning_rate = .001}}});
  scaler.unscale(optimizer);
  ASSERT_TRUE(scaler.cycle_allowed());
  Tensor strongest;
  double maximum = 0;
  for (const auto& parameter : binding.model->state().parameters()) {
    ASSERT_EQ(parameter.device(), device);
    ASSERT_EQ(parameter.scalar_type(), torch::kFloat32);
    if (!parameter.grad().defined()) continue;
    ASSERT_TRUE(torch::isfinite(parameter.grad()).all().item<bool>());
    const auto magnitude = parameter.grad().abs().max().item<double>();
    if (magnitude > maximum) {
      maximum = magnitude;
      strongest = parameter;
    }
  }
  ASSERT_GT(maximum, 0);
  const auto before = strongest.detach().clone();
  optimizer->step();
  scaler.mark_step(optimizer, true);
  scaler.update();
  EXPECT_EQ(optimizer->completed_steps(), 1U);
  EXPECT_FALSE(torch::equal(before, strongest));
  for (const auto& [parameter, original] : frozen) {
    EXPECT_FALSE(parameter.grad().defined());
    EXPECT_TRUE(torch::equal(parameter, original));
  }
}

TEST_P(VisionModelTraining, CpuLossBackwardAndActualUpdate) {
  ASSERT_NO_FATAL_FAILURE(
      train(GetParam(), Device(torch::kCPU), torch::kFloat32));
}

TEST(VisionModelGraph, QueryScalingTasksCpuLossBackwardAndActualUpdate) {
  for (const auto task : {K::detect, K::instance_segment, K::pose, K::obb}) {
    t::ModelSpec spec;
    spec.architecture = "yolo26n";
    spec.task = task;
    ASSERT_NO_FATAL_FAILURE(train(t::describe_binding(spec),
                                  Device(torch::kCPU), torch::kFloat32, true));
  }
  t::ModelSpec spec;
  spec.architecture = "yolo11n";
  ASSERT_NO_FATAL_FAILURE(train(t::describe_binding(spec), Device(torch::kCPU),
                                torch::kFloat32, true));
}

TEST(VisionModelGraph,
     Yolo12SerializedAreaPositionBiasCpuLossBackwardAndActualUpdate) {
  t::ModelSpec spec;
  spec.architecture = "yolo12n";
  spec.yolo12_area_attention_positional_bias = true;
  ASSERT_NO_FATAL_FAILURE(
      train(t::describe_binding(spec), Device(torch::kCPU), torch::kFloat32,
            false, true));
}

TEST(VisionModelGraph,
     Yolo12SerializedAreaPositionBiasCudaLossBackwardAndActualUpdate) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA device unavailable";
  t::ModelSpec spec;
  spec.architecture = "yolo12n";
  spec.yolo12_area_attention_positional_bias = true;
  ASSERT_NO_FATAL_FAILURE(
      train(t::describe_binding(spec), Device(torch::kCUDA, 0), torch::kFloat32,
            false, true));
}

TEST(VisionModelGraph, QueryScalingTasksCudaAmpLossBackwardAndActualUpdate) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA device unavailable";
  for (const auto dtype : {torch::kFloat16, torch::kBFloat16}) {
    for (const auto task : {K::detect, K::instance_segment, K::pose, K::obb}) {
      SCOPED_TRACE(c10::toString(dtype));
      t::ModelSpec spec;
      spec.architecture = "yolo26n";
      spec.task = task;
      ASSERT_NO_FATAL_FAILURE(train(t::describe_binding(spec),
                                    Device(torch::kCUDA, 0), dtype, true));
    }
    t::ModelSpec spec;
    spec.architecture = "yolo11n";
    ASSERT_NO_FATAL_FAILURE(
        train(t::describe_binding(spec), Device(torch::kCUDA, 0), dtype, true));
  }
}

struct AcceleratorCase {
  t::CapabilityRecord capability;
  c10::ScalarType dtype;
};
void PrintTo(const AcceleratorCase& value, std::ostream* stream) {
  *stream << value.capability.architecture << '_'
          << t::task_name(value.capability.task) << '_'
          << value.capability.variant << '_'
          << (value.dtype == torch::kFloat32   ? "FP32"
              : value.dtype == torch::kFloat16 ? "FP16"
                                               : "BF16");
}
std::vector<AcceleratorCase> accelerator_cases() {
  std::vector<AcceleratorCase> result;
  for (const auto& entry : t::vision_catalog()) {
    const bool selected =
        entry.variant == "p5" &&
        (entry.architecture == "resnet18" || entry.architecture == "yolo26n" ||
         entry.architecture == "faster_rcnn_resnet50_fpn" ||
         entry.architecture == "fast_rcnn_resnet50_fpn" ||
         entry.architecture == "fcos_resnet50_fpn" ||
         entry.architecture == "fcos_vit_adapter_tiny_fpn" ||
         entry.architecture == "rtdetr_resnet18_vd" ||
         entry.architecture == "rtdetr_resnet18_vd_coco72" ||
         entry.architecture == "fcn_resnet50" ||
         entry.architecture == "depth_resnet50_fpn" ||
         entry.architecture == "simmim_vit_tiny" ||
         entry.architecture == "reid_resnet50");
    if (selected)
      for (const auto dtype :
           {torch::kFloat32, torch::kFloat16, torch::kBFloat16})
        result.push_back({entry, dtype});
  }
  return result;
}
TEST(VisionRtDetrProfile,
     R18CocoTopologyHasThreeDecodersAndTrainableBackboneNorm) {
  torch::set_num_threads(1);
  namespace ex = models::extended;
  ex::RtDetr model(
      ex::RtDetrOptions{.backbone = ex::RtDetrBackbone::resnet18_vd,
                        .num_classes = 3,
                        .profile = ex::RtDetrProfile::r18_coco72});
  const auto parameters = model->named_parameters();
  const auto buffers = model->named_buffers();
  EXPECT_EQ(parameters.size() + buffers.size(), 533);
  std::int64_t count = 0;
  for (const auto& parameter : parameters) count += parameter.value().numel();
  EXPECT_EQ(count, 20085596);
  EXPECT_TRUE(parameters.contains("model.backbone.stem.0.norm.weight"));
  EXPECT_TRUE(parameters["model.backbone.stem.0.norm.weight"].requires_grad());
  EXPECT_TRUE(
      buffers.contains("model.backbone.stem.0.norm.num_batches_tracked"));
  EXPECT_TRUE(parameters.contains(
      "model.decoder2.self_attention.packed.in_proj_weight"));
  EXPECT_FALSE(parameters.contains(
      "model.decoder3.self_attention.packed.in_proj_weight"));
  EXPECT_EQ(parameters["model.encoder.fpn0.conv1.conv.weight"].size(0), 128);
  EXPECT_TRUE(
      parameters.contains("model.encoder.fpn0.blocks.2.conv3.conv.weight"));
  t::ModelSpec spec;
  spec.architecture = "rtdetr_resnet18_vd_coco72";
  const auto profile = t::describe_binding(spec);
  spec.architecture = "rtdetr_resnet18_vd";
  EXPECT_NE(profile.revision, t::describe_binding(spec).revision);
  EXPECT_FALSE(profile.reference_qualified);
  EXPECT_FALSE(profile.quality_qualified);
}

TEST(VisionRtDetrProfile, RejectsInvalidBackboneAndUnknownProfile) {
  namespace ex = models::extended;
  ex::RtDetrOptions options;
  options.profile = ex::RtDetrProfile::r18_coco72;
  EXPECT_THROW(ex::RtDetr model(options), InvalidArgument);
  options.backbone = ex::RtDetrBackbone::resnet18_vd;
  options.profile = static_cast<ex::RtDetrProfile>(99);
  EXPECT_THROW(ex::RtDetr model(options), InvalidArgument);
}

TEST(VisionRtDetrProfile, ExplicitEncoderBudgetControlsActualForward) {
  torch::set_num_threads(1);
  torch::NoGradGuard no_grad;
  namespace ex = models::extended;
  ex::RtDetrOptions options;
  options.backbone = ex::RtDetrBackbone::resnet18_vd;
  options.profile = ex::RtDetrProfile::r18_coco72;
  options.max_encoder_elements = 1024;
  ex::RtDetr limited(options);
  limited->eval();
  const auto images = torch::zeros({2, 3, 256, 256});
  const auto targets = torch::empty({0, 6});
  EXPECT_THROW(limited->forward(images, targets), ResourceExhausted);
  options.max_encoder_elements = 1048576;
  ex::RtDetr allowed(options);
  allowed->eval();
  const auto result = allowed->forward(images, targets);
  ASSERT_EQ(result.size(), 8U);
  EXPECT_EQ(result[0].size(1), 2);
  EXPECT_TRUE(torch::isfinite(result[0]).all().item<bool>());
  for (const auto invalid :
       std::initializer_list<std::int64_t>{0, -1, (1LL << 30) + 1}) {
    options.max_encoder_elements = invalid;
    EXPECT_THROW(ex::RtDetr model(options), InvalidArgument);
  }
}

using RtRecomputationSnapshot = std::map<std::string, Tensor>;
RtRecomputationSnapshot rt_recomputation_snapshot(const Device& device,
                                                  bool enabled, int profile,
                                                  int mode = 0,
                                                  bool batched_stem = false) {
  namespace ex = models::extended;
  torch::manual_seed(20261127);
  ex::RtDetrOptions options;
  options.backbone = profile == 1 ? ex::RtDetrBackbone::resnet50_vd
                                  : ex::RtDetrBackbone::resnet18_vd;
  options.profile = profile == 2 ? ex::RtDetrProfile::r18_coco72
                                 : ex::RtDetrProfile::native_v1;
  options.num_classes = 5;
  options.queries = 20;
  options.decoder_layers = 2;
  options.denoising_queries = 8;
  options.encoder_recomputation = enabled;
  options.batched_stem_gradient = batched_stem;
  ex::RtDetr model(options);
  EXPECT_EQ(model->options().encoder_recomputation, enabled);
  EXPECT_EQ(model->options().batched_stem_gradient, batched_stem);
  model->to(device);
  model->train(mode != 3);
  {
    torch::NoGradGuard no_grad;
    for (const auto& parameter : model->named_parameters()) {
      if (parameter.key().find("enc_box.last.") != std::string::npos ||
          (parameter.key().find("model.box") != std::string::npos &&
           parameter.key().find(".last.") != std::string::npos))
        parameter.value().uniform_(-.02, .02);
      if (mode == 1 && parameter.key().starts_with("model.backbone."))
        parameter.value().set_requires_grad(false);
    }
  }
  auto images = torch::randn({2, 3, 128, 128}).to(device);
  images.set_requires_grad(mode != 1);
  auto target = torch::tensor({{1.f, 2.f, 10.f, 11.f, 50.f, 70.f},
                               {0.f, 4.f, 20.f, 15.f, 90.f, 100.f},
                               {1.f, 1.f, 2.f, 3.f, 25.f, 35.f}})
                    .to(device)
                    .transpose(0, 1)
                    .contiguous()
                    .transpose(0, 1)
                    .detach()
                    .requires_grad_(true);
  RtRecomputationSnapshot result;
  const auto retain = [&](const std::string& name, const Tensor& value) {
    result[name] = value.detach().cpu().clone();
  };
  Tensor loss;
  const int repeats = mode == 2 ? 2 : 1;
  for (int repetition = 0; repetition < repeats; ++repetition) {
    std::vector<Tensor> output;
    {
      torch::AutoGradMode grad(mode != 4);
      std::optional<training::amp::AutocastGuard> autocast;
      if (mode == 6 || mode == 7)
        autocast.emplace(device.type(),
                         mode == 6 ? torch::kFloat16 : torch::kBFloat16);
      output = model->forward(images, target);
    }
    for (std::size_t index = 0; index < output.size(); ++index)
      retain(
          "output." + std::to_string(repetition) + "." + std::to_string(index),
          output[index]);
    if (mode >= 4) continue;
    auto total =
        t::rtdetr_loss(output, target, {128, 128}, 5, profile == 2).total;
    for (int index = 0; index < 6; ++index) {
      auto adjoint =
          torch::linspace(-.3, .7, output[index].numel(),
                          output[index].options().requires_grad(false))
              .reshape_as(output[index]);
      total = total + (output[index] * adjoint).sum() / 1000;
    }
    retain("loss." + std::to_string(repetition), total);
    loss = loss.defined() ? loss + total : total;
  }
  if (mode < 4) {
    loss.backward();
    if (images.grad().defined()) retain("gradient.images", images.grad());
    if (target.grad().defined()) retain("gradient.target", target.grad());
    for (const auto& parameter : model->named_parameters())
      if (parameter.value().grad().defined())
        retain("gradient." + parameter.key(), parameter.value().grad());
    torch::optim::SGD optimizer(model->parameters(),
                                torch::optim::SGDOptions(.0001).momentum(.9));
    optimizer.step();
  }
  for (const auto& parameter : model->named_parameters())
    retain("parameter." + parameter.key(), parameter.value());
  for (const auto& buffer : model->named_buffers())
    retain("buffer." + buffer.key(), buffer.value());
  retain("rng.cpu", torch::rand({64}));
  retain("rng.device",
         torch::rand({64}, torch::TensorOptions().device(device)));
  return result;
}
void check_rt_recomputation(const Device& device, int profile, int mode = 0,
                            bool stem = false) {
  // Compare graph choices under a fixed numerical backend policy. The original
  // NVIDIA path can exceed these tolerances on unchanged default OFF/OFF runs.
  struct MathPolicy {
    bool active;
    bool deterministic = at::globalContext().deterministicCuDNN();
    bool benchmark = at::globalContext().benchmarkCuDNN();
    bool cudnn_tf32 = at::globalContext().allowTF32CuDNN();
    bool blas_tf32 = at::globalContext().allowTF32CuBLAS();
    explicit MathPolicy(bool enabled) : active(enabled) {
      if (!active) return;
      at::globalContext().setDeterministicCuDNN(true);
      at::globalContext().setBenchmarkCuDNN(false);
      at::globalContext().setAllowTF32CuDNN(false);
      at::globalContext().setAllowTF32CuBLAS(false);
    }
    ~MathPolicy() {
      if (!active) return;
      at::globalContext().setDeterministicCuDNN(deterministic);
      at::globalContext().setBenchmarkCuDNN(benchmark);
      at::globalContext().setAllowTF32CuDNN(cudnn_tf32);
      at::globalContext().setAllowTF32CuBLAS(blas_tf32);
    }
  } policy(device.is_cuda());
  const auto expected = rt_recomputation_snapshot(device, stem, profile, mode);
  const auto actual =
      rt_recomputation_snapshot(device, true, profile, mode, stem);
  ASSERT_EQ(actual.size(), expected.size());
  for (const auto& [name, value] : expected) {
    SCOPED_TRACE(name);
    ASSERT_TRUE(actual.contains(name));
    ASSERT_EQ(actual.at(name).sizes(), value.sizes());
    ASSERT_EQ(actual.at(name).scalar_type(), value.scalar_type());
    if (value.is_floating_point()) {
      ASSERT_TRUE(torch::isfinite(value).all().item<bool>());
      ASSERT_TRUE(torch::isfinite(actual.at(name)).all().item<bool>());
    }
    if (!value.is_floating_point() || name.starts_with("rng."))
      EXPECT_TRUE(torch::equal(actual.at(name), value));
    else
      EXPECT_TRUE(torch::allclose(actual.at(name), value, 2e-4, 2e-5));
  }
}
TEST(VisionRtDetrRecomputation, CpuFallbackFullGradientsAndRng) {
  torch::set_num_threads(1);
  EXPECT_FALSE(models::extended::RtDetrOptions{}.encoder_recomputation);
  for (int profile = 0; profile < 3; ++profile)
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCPU), profile));
}
TEST(VisionRtDetrRecomputation, CudaFullGradientsFrozenAndRepeatedForwards) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  torch::set_num_threads(1);
  for (int profile = 0; profile < 3; ++profile)
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCUDA, 0), profile));
  for (int mode : {1, 2})
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCUDA, 0), 2, mode));
}
TEST(VisionRtDetrRecomputation, CudaEvaluationAndNoGradFallbacks) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  torch::set_num_threads(1);
  for (int mode : {3, 4})
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCUDA, 0), 2, mode));
}
TEST(VisionRtDetrRecomputation, CudaAutocastUsesOriginalEncoderGraph) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  torch::set_num_threads(1);
  namespace ex = models::extended;
  // AMP ranking may contain ties even on unchanged repeated forwards. Check
  // the actual fallback graph without claiming numerical repeatability.
  for (const auto dtype : {torch::kFloat16, torch::kBFloat16}) {
    for (bool enabled : {false, true}) {
      ex::RtDetrOptions options;
      options.backbone = ex::RtDetrBackbone::resnet18_vd;
      options.profile = ex::RtDetrProfile::r18_coco72;
      options.num_classes = 3;
      options.queries = 20;
      options.denoising_queries = 0;
      options.encoder_recomputation = enabled;
      ex::RtDetr model(options);
      model->to(Device(torch::kCUDA, 0));
      model->train();
      const auto tensor_options = torch::TensorOptions().device(torch::kCUDA);
      training::amp::AutocastGuard autocast(torch::kCUDA, dtype);
      const auto output =
          model->forward(torch::randn({2, 3, 128, 128}, tensor_options),
                         torch::empty({0, 6}, tensor_options));
      ASSERT_EQ(output.size(), 8U);
      ASSERT_TRUE(output[2].grad_fn());
      EXPECT_EQ(output[2].grad_fn()->name(), "GatherBackward0");
      for (const auto& value : output)
        EXPECT_TRUE(torch::isfinite(value).all().item<bool>());
    }
  }
}
TEST(VisionRtDetrRecomputation, CudaStrictFallbackAndSavedParameterMutation) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  torch::set_num_threads(1);
  struct Restore {
    bool strict = at::globalContext().deterministicAlgorithms();
    bool warn_only = at::globalContext().deterministicAlgorithmsWarnOnly();
    ~Restore() {
      at::globalContext().setDeterministicAlgorithms(strict, warn_only);
    }
  } restore;
  at::globalContext().setDeterministicAlgorithms(true, false);
  ASSERT_NO_FATAL_FAILURE(
      check_rt_recomputation(Device(torch::kCUDA, 0), 2, 5));
  at::globalContext().setDeterministicAlgorithms(false, false);
  for (bool enabled : {false, true}) {
    namespace ex = models::extended;
    ex::RtDetrOptions options;
    options.backbone = ex::RtDetrBackbone::resnet18_vd;
    options.queries = 20;
    options.encoder_recomputation = enabled;
    ex::RtDetr model(options);
    model->to(Device(torch::kCUDA, 0));
    auto output = model->forward(
        torch::randn({2, 3, 128, 128},
                     torch::TensorOptions().device(torch::kCUDA)),
        torch::empty({0, 6}, torch::TensorOptions().device(torch::kCUDA)));
    {
      torch::NoGradGuard no_grad;
      model->named_parameters()["model.enc_class.weight"].add_(1);
    }
    EXPECT_THROW(output[2].square().sum().backward(), c10::Error);
  }
}

TEST(VisionRtDetrStemGradient, CpuFallbackFullGradientsAndRng) {
  torch::set_num_threads(1);
  EXPECT_FALSE(models::extended::RtDetrOptions{}.batched_stem_gradient);
  for (int profile = 0; profile < 3; ++profile)
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCPU), profile, 0, true));
}
TEST(VisionRtDetrStemGradient, CudaFullGradientsFrozenAndRepeatedForwards) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  torch::set_num_threads(1);
  for (int profile = 0; profile < 3; ++profile)
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCUDA, 0), profile, 0, true));
  for (int mode : {1, 2})
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCUDA, 0), 2, mode, true));
}
TEST(VisionRtDetrStemGradient, CudaEvaluationAndNoGradFallbacks) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  torch::set_num_threads(1);
  for (int mode : {3, 4})
    ASSERT_NO_FATAL_FAILURE(
        check_rt_recomputation(Device(torch::kCUDA, 0), 2, mode, true));
}
TEST(VisionRtDetrStemGradient, WorkspaceArithmeticIsBounded) {
  using vision::detail::batched_stem_workspace_fits;
  EXPECT_TRUE(batched_stem_workspace_fits(16, 800, 800, 32));
  EXPECT_FALSE(batched_stem_workspace_fits(32, 800, 800, 32));
  EXPECT_TRUE(batched_stem_workspace_fits(1, 17, 23, 32));
  for (auto invalid : std::initializer_list<std::int64_t>{
           0, -1, std::numeric_limits<std::int64_t>::max()}) {
    EXPECT_FALSE(batched_stem_workspace_fits(invalid, 800, 800, 32));
    EXPECT_FALSE(batched_stem_workspace_fits(16, invalid, 800, 32));
    EXPECT_FALSE(batched_stem_workspace_fits(16, 800, invalid, 32));
    EXPECT_FALSE(batched_stem_workspace_fits(16, 800, 800, invalid));
  }
}
TEST(VisionRtDetrStemGradient, CudaEligibilityAndModeFallbacks) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  using vision::detail::can_batch_stem_gradient;
  auto x =
      torch::randn({2, 3, 65, 63}, torch::TensorOptions().device(torch::kCUDA));
  auto weight = torch::randn({32, 3, 3, 3}, x.options()).requires_grad_(true);
#if defined(USE_ROCM) &&        \
    (TORCH_VERSION_MAJOR > 2 || \
     (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14))
  EXPECT_TRUE(can_batch_stem_gradient(x, weight));
#else
  EXPECT_FALSE(can_batch_stem_gradient(x, weight));
#endif
  EXPECT_FALSE(can_batch_stem_gradient(x.cpu(), weight.cpu()));
  EXPECT_FALSE(can_batch_stem_gradient(x.transpose(2, 3), weight));
  EXPECT_FALSE(can_batch_stem_gradient(
      x.contiguous(at::MemoryFormat::ChannelsLast), weight));
  EXPECT_FALSE(can_batch_stem_gradient(x, weight.detach()));
  for (auto dtype : {torch::kFloat16, torch::kBFloat16, torch::kFloat64})
    EXPECT_FALSE(can_batch_stem_gradient(x.to(dtype), weight.to(dtype)));
  {
    torch::NoGradGuard guard;
    EXPECT_FALSE(can_batch_stem_gradient(x, weight));
  }
  {
    training::amp::AutocastGuard guard(torch::kCUDA, torch::kFloat16);
    EXPECT_FALSE(can_batch_stem_gradient(x, weight));
  }
  struct Restore {
    bool strict = at::globalContext().deterministicAlgorithms();
    bool warn = at::globalContext().deterministicAlgorithmsWarnOnly();
    ~Restore() { at::globalContext().setDeterministicAlgorithms(strict, warn); }
  } restore;
  at::globalContext().setDeterministicAlgorithms(true, false);
  EXPECT_FALSE(can_batch_stem_gradient(x, weight));
}
TEST(VisionRtDetrStemGradient, CudaAdjointsHigherOrderAndSavedVersion) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  torch::set_num_threads(1);
  using vision::detail::BatchedStemGradient;
  auto x =
      torch::randn({2, 3, 31, 29}, torch::TensorOptions().device(torch::kCUDA))
          .requires_grad_(true);
  auto w = (torch::randn({32, 3, 3, 3}, x.options().requires_grad(false)) * .05)
               .requires_grad_(true);
  if (!vision::detail::can_batch_stem_gradient(x, w)) {
    // The optimized operator is not exposed on CPU/NVIDIA/older profiles.
    EXPECT_FALSE(vision::detail::can_batch_stem_gradient(x, w));
    return;
  }
  for (bool noncontiguous : {false, true}) {
    auto a = at::conv2d(x, w, std::nullopt, {2, 2}, {1, 1}, {1, 1}, 1);
    auto b = BatchedStemGradient::apply(x, w);
    auto upstream = torch::randn_like(a);
    if (noncontiguous)
      upstream = upstream.transpose(2, 3).contiguous().transpose(2, 3);
    auto ga = torch::autograd::grad({a}, {x, w}, {upstream}, true, false);
    auto gb = torch::autograd::grad({b}, {x, w}, {upstream}, true, false);
    auto repeat = torch::autograd::grad({b}, {x, w}, {upstream}, true, false);
    for (int i = 0; i < 2; ++i) {
      EXPECT_TRUE(torch::allclose(gb[i], ga[i], 2e-4, 2e-5));
      EXPECT_TRUE(torch::equal(gb[i], repeat[i]));
    }
  }
  const auto derivatives = [&](bool batch) {
    auto y = batch ? BatchedStemGradient::apply(x, w)
                   : at::conv2d(x, w, std::nullopt, {2, 2}, {1, 1}, {1, 1}, 1);
    auto first =
        torch::autograd::grad({y.square().mean()}, {x, w}, {}, true, true);
    auto second =
        torch::autograd::grad({first[0].sum() + first[1].sum()}, {x, w});
    first.insert(first.end(), second.begin(), second.end());
    return first;
  };
  const auto original = derivatives(false), batched = derivatives(true);
  ASSERT_EQ(original.size(), batched.size());
  for (std::size_t i = 0; i < original.size(); ++i)
    EXPECT_TRUE(torch::allclose(batched[i], original[i], 2e-4, 2e-5));
  auto output = BatchedStemGradient::apply(x, w);
  {
    training::amp::AutocastGuard guard(torch::kCUDA, torch::kFloat16);
    EXPECT_THROW(output.sum().backward(), c10::Error);
  }
  output = BatchedStemGradient::apply(x, w);
  {
    torch::NoGradGuard guard;
    x.add_(.01);
  }
  EXPECT_THROW(output.sum().backward(), c10::Error);
}
TEST(VisionRtDetrStemGradient, CudaTracingAndCaptureFallbacks) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  auto x =
      torch::randn({2, 3, 31, 29}, torch::TensorOptions().device(torch::kCUDA));
  auto w = torch::randn({32, 3, 3, 3}, x.options()).requires_grad_(true);
  {
    auto saved = torch::jit::tracer::getTracingState();
    struct Restore {
      std::shared_ptr<torch::jit::tracer::TracingState> state;
      ~Restore() { torch::jit::tracer::setTracingState(state); }
    } restore{saved};
    torch::jit::tracer::setTracingState(
        std::make_shared<torch::jit::tracer::TracingState>());
    EXPECT_FALSE(vision::detail::can_batch_stem_gradient(x, w));
  }
#if defined(JYPPX_TEST_VISION_CUDA_DEVICE) && \
    (TORCH_VERSION_MAJOR > 2 ||               \
     (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14))
  torch::cuda::synchronize();
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  at::cuda::CUDAGraph graph;
  Tensor captured;
  bool eligible = true;
  {
    c10::cuda::CUDAStreamGuard guard(stream);
    captured = x.square();
    stream.synchronize();
    graph.capture_begin();
    eligible = vision::detail::can_batch_stem_gradient(x, w);
    captured = x.square();
    graph.capture_end();
  }
  stream.synchronize();
  EXPECT_FALSE(eligible);
  graph.replay();
  torch::cuda::synchronize();
  EXPECT_TRUE(torch::equal(captured, x.square()));
#endif
}

class VisionAcceleratorTraining
    : public ::testing::TestWithParam<AcceleratorCase> {};
TEST_P(VisionAcceleratorTraining, FiniteTaskLossGradientsAndActualUpdate) {
  if (!torch::cuda::is_available())
    GTEST_SKIP() << "No CUDA-compatible GPU available";
  const auto& test = GetParam();
  ASSERT_NO_FATAL_FAILURE(
      train(test.capability, Device(torch::kCUDA, 0), test.dtype));
}
INSTANTIATE_TEST_SUITE_P(RepresentativeTasks, VisionAcceleratorTraining,
                         ::testing::ValuesIn(accelerator_cases()),
                         [](const auto& info) {
                           return ::testing::PrintToString(info.param);
                         });

INSTANTIATE_TEST_SUITE_P(InstalledCatalog, VisionModelTraining,
                         ::testing::ValuesIn(t::vision_catalog()),
                         [](const auto& info) {
                           return info.param.architecture + "_" +
                                  std::string(t::task_name(info.param.task)) +
                                  "_" + info.param.variant;
                         });
}  // namespace
}  // namespace jyppx::liuding::vision::tests
