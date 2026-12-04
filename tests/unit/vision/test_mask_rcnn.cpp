// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "mask_rcnn_reference.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/models/rcnn/mask_rcnn.hpp>
#include <jyppx/liuding/vision/ops/roi.hpp>
#include <jyppx/liuding/vision/tasks/mask_rcnn.hpp>
#include <jyppx/liuding/vision/tasks/metrics.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>
#include <jyppx/liuding/vision/tasks/workflow/suite.hpp>

#include <torch/torch.h>

#include <gtest/gtest.h>
#include <filesystem>
#include <sstream>
#include <string_view>

namespace jyppx::liuding::vision::tests {
namespace {
namespace r = models::rcnn;
namespace t = tasks;
namespace ref = mask_rcnn_reference;
using I = std::int64_t;

t::ImageResult MetricMask(Tensor masks, double score) {
  return {.boxes = torch::tensor({{0., 0., 2., 65.}}),
          .scores = torch::tensor({score}, torch::kFloat64),
          .classes = torch::zeros({1}, torch::kInt64),
          .masks = std::move(masks)};
}

TEST(VisionMaskRcnn, PackedMaskMetricPreservesExactThresholdsAndCrowdRules) {
  const auto index = torch::arange(130).view({2, 65}).transpose(0, 1).unsqueeze(0);
  const auto p = MetricMask(index.ge(63).to(torch::kFloat32), .9);
  const auto g = MetricMask(index.ge(64).to(torch::kFloat32).mul(-2), .5);
  ASSERT_FALSE(p.masks.is_contiguous());
  ASSERT_FALSE(g.masks.is_contiguous());
  const auto pb = p.masks.to(torch::kBool), gb = g.masks.to(torch::kBool);
  const auto exact = (pb & gb).sum().item<double>() / (pb | gb).sum().item<double>();
  const t::TaskMetricOptions options{.dataset_id = "masks",
                                     .classes_id = "one-class",
                                     .num_classes = 1,
                                     .thresholds = {.5, exact, 1.}};
  t::TaskMetric metric(options);
  metric.update(1, p, g);
  const auto regular = metric.compute().classes.at(0).ap_by_threshold;
  ASSERT_EQ(regular.size(), 3U);
  EXPECT_NEAR(regular[0], 1., 1e-12);
  EXPECT_NEAR(regular[1], 1., 1e-12);
  EXPECT_EQ(regular[2], 0.);

  const auto subset = MetricMask(index.eq(129), .9);
  const auto flag = torch::ones({1}, torch::kBool);
  t::TaskMetric crowd(options), ignored(options);
  crowd.update(1, subset, g, {}, {}, flag);
  ignored.update(1, subset, g, {}, flag);
  crowd.update(2, g, g);
  ignored.update(2, g, g);
  EXPECT_NEAR(crowd.compute().classes.at(0).ap_by_threshold.at(2), 1., 1e-12);
  EXPECT_NEAR(ignored.compute().classes.at(0).ap_by_threshold.at(2), .5, 1e-12);
  t::TaskMetric restored(options);
  restored.load_state(crowd.save_state());
  EXPECT_EQ(restored.save_state(), crowd.save_state());
}

TEST(VisionMaskRcnn, CocoPolygonRleRoundTripBindsRecipeIdentity) {
  const auto root = std::filesystem::current_path();
  auto recipe = t::parse_recipe(
      R"({"schema_version":2,"model":{"architecture":"mask_rcnn_resnet50_fpn","task":"segment","num_classes":2},"dataset":{"format":"coco","source":"instances.json","image_root":"images"}})",
      root);
  const auto original = t::recipe_identity(recipe);
  recipe.training.coco_polygon_rle = true;
  EXPECT_NE(t::recipe_identity(recipe), original);
  const auto restored = t::parse_recipe(t::recipe_json(recipe), root);
  EXPECT_TRUE(restored.training.coco_polygon_rle);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  recipe.training.format = t::DetectionDatasetFormat::yolo;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

r::MaskRcnnOptions Small() {
  r::MaskRcnnOptions o;
  o.detector.num_classes = 2;
  o.detector.fpn_channels = 8;
  o.detector.representation_size = 16;
  o.detector.rpn_pre_nms_train = o.detector.rpn_pre_nms_eval = 32;
  o.detector.rpn_post_nms_train = o.detector.rpn_post_nms_eval = 16;
  o.detector.roi_batch_size = 16;
  o.mask_channels = 4;
  return o;
}
template <std::size_t N>
Tensor Reference(const std::array<float, N>& values, at::IntArrayRef shape) {
  return torch::from_blob(const_cast<float*>(values.data()),
                          {static_cast<I>(N)}, torch::kFloat32)
      .clone()
      .reshape(shape);
}
template <std::size_t N>
void Close(const Tensor& actual, const std::array<float, N>& expected) {
  auto e = Reference(expected, actual.sizes()).to(actual.device());
  EXPECT_TRUE(torch::allclose(actual, e, 2e-4, 2e-5))
      << "max abs " << (actual - e).abs().max().template item<double>();
}
Tensor Masks() {
  return (torch::arange(3 * 64 * 80).view({3, 64, 80}) % 13 < 6)
      .to(torch::kFloat32);
}
Tensor Rois() {
  return torch::tensor({{0.f, 1.25f, 2.5f, 57.75f, 60.25f},
                        {1.f, -2.25f, 1.125f, 77.5f, 61.5f},
                        {0.f, 0.f, 0.f, 1.f, 1.f},
                        {1.f, 30.25f, 20.5f, 31.125f, 21.25f}});
}
void FixedReference(const Device& device) {
  torch::set_num_threads(1);
  auto model = r::MaskRcnn(Small());
  model->to(device);
  std::vector<Tensor> parameters;
  const std::array<std::string, 12> names{
      "mask_head.0.weight", "mask_head.0.bias",      "mask_head.2.weight",
      "mask_head.2.bias",   "mask_head.4.weight",    "mask_head.4.bias",
      "mask_head.6.weight", "mask_head.6.bias",      "mask_deconv.weight",
      "mask_deconv.bias",   "mask_predictor.weight", "mask_predictor.bias"};
  for (auto& item : model->named_parameters())
    if (item.key().starts_with("mask_")) {
      ASSERT_LT(parameters.size(), names.size());
      EXPECT_EQ(item.key(), names[parameters.size()]);
      parameters.push_back(item.value());
      torch::NoGradGuard guard;
      item.value().copy_(((torch::arange(item.value().numel(), device)
                               .reshape(item.value().sizes()) %
                           17) -
                          8)
                             .to(torch::kFloat32) /
                         128);
    }
  ASSERT_EQ(parameters.size(), 12U);
  std::vector<Tensor> features;
  for (I side : {16, 8, 4, 2})
    features.push_back(
        (((torch::arange(2 * 8 * side * side, device).view({2, 8, side, side}) %
           31) -
          15)
             .to(torch::kFloat32) /
         32)
            .requires_grad_(true));
  auto rois = Rois().to(device);
  auto ids = torch::tensor({2, 0, 1, 0}, torch::kInt64).to(device);
  auto projected = t::project_mask_rcnn_targets(Masks().to(device), rois, ids);
  Close(projected, ref::projected);
  auto logits = model->forward_masks(features, rois);
  Close(logits, ref::logits);
  auto labels = torch::tensor({1, 2, 1, 2}, torch::kInt64).to(device);
  auto rows = torch::arange(4, labels.options());
  auto loss = torch::nn::functional::binary_cross_entropy_with_logits(
      logits.index({rows, labels}), projected);
  Close(loss, ref::loss);
  loss.backward();
  Close(features[0].grad(), ref::feature_grad);
  const std::array<std::span<const float>, 12> gradients{
      std::span(ref::grad_0), std::span(ref::grad_1),  std::span(ref::grad_2),
      std::span(ref::grad_3), std::span(ref::grad_4),  std::span(ref::grad_5),
      std::span(ref::grad_6), std::span(ref::grad_7),  std::span(ref::grad_8),
      std::span(ref::grad_9), std::span(ref::grad_10), std::span(ref::grad_11)};
  const std::array<std::span<const float>, 12> updates{
      std::span(ref::updated_0),  std::span(ref::updated_1),
      std::span(ref::updated_2),  std::span(ref::updated_3),
      std::span(ref::updated_4),  std::span(ref::updated_5),
      std::span(ref::updated_6),  std::span(ref::updated_7),
      std::span(ref::updated_8),  std::span(ref::updated_9),
      std::span(ref::updated_10), std::span(ref::updated_11)};
  torch::optim::SGD optimizer(parameters, torch::optim::SGDOptions(.01));
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    auto expected = torch::from_blob(const_cast<float*>(gradients[i].data()),
                                     parameters[i].sizes(), torch::kFloat32)
                        .to(device);
    EXPECT_TRUE(torch::allclose(parameters[i].grad(), expected, 2e-4, 2e-5));
  }
  optimizer.step();
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    auto expected = torch::from_blob(const_cast<float*>(updates[i].data()),
                                     parameters[i].sizes(), torch::kFloat32)
                        .to(device);
    EXPECT_TRUE(torch::allclose(parameters[i], expected, 2e-4, 2e-5));
  }
  auto probabilities = (torch::arange(4 * 28 * 28, device)
                                .to(torch::kFloat32)
                                .view({4, 1, 28, 28}) /
                            1024 -
                        1.5)
                           .sigmoid();
  auto pasted =
      t::paste_mask_rcnn_masks(probabilities, rois.slice(1, 1, 5), {64, 80});
  auto expected = torch::from_blob(const_cast<long long*>(ref::pasted.data()),
                                   {4, 64, 80}, torch::kInt64);
  EXPECT_TRUE(torch::equal(pasted, expected.to(torch::kBool)));
}
TEST(VisionMaskRcnn, CpuOfficialMaskHeadProjectionAdjointsAndSgd) {
  FixedReference(Device(torch::kCPU));
}
TEST(VisionMaskRcnn, CudaOfficialMaskHeadProjectionAdjointsAndSgd) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  FixedReference(Device(torch::kCUDA, 0));
}
TEST(VisionMaskRcnn, AspectResizeUsesEffectiveExtentAndRestoresEachImage) {
  namespace im = data::image;
  const auto root = std::filesystem::current_path();
  const auto base = t::parse_recipe(
      R"({"schema_version":2,"model":{"architecture":"mask_rcnn_resnet50_fpn","task":"segment","num_classes":2},"dataset":{"format":"coco","source":"instances.json","image_root":"images"}})",
      root);
  auto recipe = base;
  recipe.mask_rcnn_aspect_resize = true;
  EXPECT_TRUE(t::parse_recipe(t::recipe_json(recipe), root).mask_rcnn_aspect_resize);
  EXPECT_FALSE(t::parse_recipe(t::recipe_json(base), root).mask_rcnn_aspect_resize);
  EXPECT_NE(t::recipe_identity(recipe), t::recipe_identity(base));
  auto invalid = recipe;
  invalid.prediction.clip_boxes = false;
  EXPECT_THROW(t::check_recipe(invalid), InvalidArgument);

  auto module = std::make_shared<torch::nn::Module>();
  nn::InvocationSchema schema;
  schema.positional = {ValueSchema::tensor(), ValueSchema::tensor(),
                       ValueSchema::tensor()};
  auto model = nn::adapt_module(
      module,
      nn::ModelInvoker([&](const nn::Invocation& invocation) {
        EXPECT_FALSE(module->is_training());
        const auto canvas = invocation.positional[0].toTensor();
        const auto sizes = invocation.positional[2].toTensor();
        const auto h = sizes[0][0].item<I>();
        const auto w = sizes[0][1].item<I>();
        EXPECT_EQ(canvas.sizes().vec(),
                  (std::vector<I>{1, 3, (h + 63) / 64 * 64, (w + 63) / 64 * 64}));
        EXPECT_EQ(invocation.positional[1].toTensor().numel(), 0);
        EXPECT_FLOAT_EQ(canvas[0][0][0][0].item<float>(), 20.f / 255.f);
        EXPECT_FLOAT_EQ(canvas[0][0][-1][-1].item<float>(), 0.f);
        return sizes;
      }),
      schema, ValueSchema::tensor());
  t::TaskBinding binding;
  binding.capability.architecture = recipe.model.architecture;
  binding.model = std::make_shared<nn::ModelAdapter>(std::move(model));
  binding.decode = [](const c10::IValue& value, auto canvas, const auto&) {
    const auto sizes = value.toTensor();
    const auto h = sizes[0][0].item<I>();
    const auto w = sizes[0][1].item<I>();
    EXPECT_EQ((std::array<I, 2>{(h + 63) / 64 * 64, (w + 63) / 64 * 64}), canvas);
    t::ImageResult result;
    result.task = t::TaskKind::instance_segment;
    result.extent = {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h)};
    result.boxes = torch::tensor({{0.f, 0.f, static_cast<float>(w),
                                   static_cast<float>(h)}});
    result.scores = torch::ones({1});
    result.classes = torch::zeros({1}, torch::kInt64);
    result.anchor_indices = torch::zeros({1}, torch::kInt64);
    result.masks = torch::ones({1, h, w}, torch::kBool);
    return std::vector<t::ImageResult>{std::move(result)};
  };
  std::array<im::VisionSample, 2> samples;
  samples[0].width = 200;
  samples[0].height = 100;
  samples[0].image_path = "landscape";
  samples[0].image = torch::full({3, 100, 200}, 20, torch::kUInt8);
  samples[1].width = 80;
  samples[1].height = 100;
  samples[1].image_path = "portrait";
  samples[1].image = torch::full({100, 80, 3}, 20, torch::kUInt8);
  samples[1].pixels.layout = im::ImageLayout::hwc;
  const auto result = t::predict_vision_profiled(binding, samples, recipe, 1);
  EXPECT_TRUE(module->is_training());
  ASSERT_EQ(result.results.size(), samples.size());
  EXPECT_EQ(result.timing.images, 2);
  EXPECT_EQ(result.timing.warmup_iterations, 1);
  for (std::size_t i = 0; i < samples.size(); ++i) {
    const auto& output = result.results[i];
    EXPECT_EQ(output.source_id, samples[i].image_path);
    EXPECT_EQ(output.extent.width, samples[i].width);
    EXPECT_EQ(output.extent.height, samples[i].height);
    EXPECT_EQ(output.masks.sizes().vec(),
              (std::vector<I>{1, samples[i].height, samples[i].width}));
    EXPECT_TRUE(output.masks.all().item<bool>());
  }
  const auto raw = t::predict_vision(binding, samples, recipe, false);
  EXPECT_EQ(raw[0].extent.width, 1333);
  EXPECT_EQ(raw[0].extent.height, 666);
  EXPECT_EQ(raw[1].extent.width, 800);
  EXPECT_EQ(raw[1].extent.height, 1000);
  recipe.data.limits.max_pixels = 1'000'000;
  EXPECT_THROW(t::predict_vision(binding, samples, recipe), ResourceExhausted);
  recipe.data.limits.max_pixels = 100'000;
  EXPECT_THROW(t::predict_vision(binding, samples, recipe), ResourceExhausted);
}
TEST(VisionMaskRcnn, BooleanMaskRestorationMatchesFloatSampling) {
  namespace im = data::image;
  const im::GeometryTrace source({13, 9});
  const auto traces = {
      source,
      source.resized({6, 4}).padded(3, 2, 1, 0),
      source.cropped(2, 1, {8, 7}).flipped_horizontal().flipped_vertical(),
      source.resized({1, 1})};
  for (const auto& trace : traces) {
    const auto extent = trace.output_extent();
    const auto region = trace.output_region().value();
    for (const I count : {3, 4, 9}) {
      SCOPED_TRACE(count);
      t::ImageResult input;
      input.task = t::TaskKind::instance_segment;
      input.extent = extent;
      input.boxes = torch::tensor(
          {{float(region.x_min), float(region.y_min),
            float(region.x_max), float(region.y_max)}}).repeat({count, 1});
      input.masks =
          torch::arange(count * extent.height * extent.width)
              .reshape({count, extent.height, extent.width}) % 7 < 3;
      const auto actual = t::restore_result(input, trace);
      input.masks = input.masks.to(torch::kFloat32);
      const auto reference = t::restore_result(input, trace);
      ASSERT_EQ(actual.masks.sizes(), (at::IntArrayRef{count, 9, 13}));
      EXPECT_TRUE(torch::equal(actual.masks, reference.masks));
      EXPECT_TRUE(torch::equal(actual.boxes, reference.boxes));
    }
  }
}
TEST(VisionMaskRcnn, ResultJsonEncodesColumnMajorMaskRuns) {
  const auto expect_mask = [](const Tensor& mask, std::string_view serialized) {
    const auto result = MetricMask(mask, .9);
    EXPECT_NE(t::result_json(result).find(serialized), std::string::npos);
  };
  const auto mask = torch::tensor({{1, 1}, {0, 1}, {0, 1}}).to(torch::kBool);
  expect_mask(mask.transpose(0, 1).unsqueeze(0),
              R"("mask":{"counts":[0,2,1,1,1,1],"order":"column_major","size":[2,3]})");
  expect_mask(torch::ones({1, 2, 3}, torch::kBool),
              R"("mask":{"counts":[0,6],"order":"column_major","size":[2,3]})");
  expect_mask(torch::zeros({1, 2, 3}, torch::kBool),
              R"("mask":{"counts":[6],"order":"column_major","size":[2,3]})");
  expect_mask(torch::empty({1, 0, 3}, torch::kBool),
              R"("mask":{"counts":[0],"order":"column_major","size":[0,3]})");
}

TEST(VisionMaskRcnn, RejectsMalformedIdentitiesMasksAndResourceOverflow) {
  auto masks = Masks(), rois = Rois();
  auto ids = torch::tensor({2, 0, 1, 0}, torch::kInt64);
  auto o = t::MaskRcnnTaskOptions{};
  o.max_mask_elements = 100;
  EXPECT_THROW(t::project_mask_rcnn_targets(masks, rois, ids, o),
               ResourceExhausted);
  o = {};
  o.max_mask_samples = 10;
  EXPECT_THROW(t::project_mask_rcnn_targets(masks, rois, ids, o),
               ResourceExhausted);
  auto invalid = ids.clone();
  invalid[0] = 3;
  EXPECT_THROW(t::project_mask_rcnn_targets(masks, rois, invalid),
               InvalidArgument);
  masks[0][0][0] = .5;
  EXPECT_THROW(t::project_mask_rcnn_targets(masks, rois, ids), InvalidArgument);
  auto boxes = rois.slice(1, 1, 5).clone();
  boxes[0][0] = -1e30;
  EXPECT_THROW(
      t::paste_mask_rcnn_masks(torch::ones({4, 1, 28, 28}), boxes, {64, 80}),
      ResourceExhausted);
  auto settings = Small();
  settings.max_mask_elements = 1;
  r::MaskRcnn model(settings);
  std::vector<Tensor> features;
  for (I side : {16, 8, 4, 2})
    features.push_back(torch::zeros({2, 8, side, side}));
  EXPECT_THROW(model->forward_masks(features, rois), ResourceExhausted);
}
TEST(VisionMaskRcnn, EmptyMasksPreserveHeadAndFeatureGradients) {
  torch::set_num_threads(1);
  r::MaskRcnn model(Small());
  std::vector<Tensor> features;
  for (I side : {16, 8, 4, 2})
    features.push_back(torch::randn({2, 8, side, side}).requires_grad_(true));
  auto logits = model->forward_masks(features, torch::empty({0, 5}));
  EXPECT_EQ(logits.sizes(), (at::IntArrayRef{0, 3, 28, 28}));
  logits.sum().backward();
  for (const auto& p : model->named_parameters())
    if (p.key().starts_with("mask_")) {
      ASSERT_TRUE(p.value().grad().defined()) << p.key();
      EXPECT_EQ(p.value().grad().abs().sum().item<float>(), 0);
    }
}
TEST(VisionMaskRcnn, CompleteLossStateRoundTripAndOriginalTargetIdentity) {
  torch::set_num_threads(1);
  torch::manual_seed(19);
  r::MaskRcnn model(Small()), restored(Small());
  std::stringstream bytes;
  torch::serialize::OutputArchive output;
  model->save(output);
  output.save_to(bytes);
  torch::serialize::InputArchive input;
  input.load_from(bytes);
  restored->load(input);
  for (const auto& item : model->named_parameters())
    EXPECT_TRUE(
        torch::equal(item.value(), restored->named_parameters()[item.key()]));
  for (const auto& item : model->named_buffers())
    EXPECT_TRUE(
        torch::equal(item.value(), restored->named_buffers()[item.key()]));
  auto images = torch::randn({2, 3, 64, 64});
  // Interleaved images and duplicate boxes with distinct masks/classes.
  auto boxes = torch::tensor({{1.f, 1.f, 8.f, 8.f, 45.f, 45.f},
                              {0.f, 0.f, 4.f, 5.f, 40.f, 42.f},
                              {1.f, 0.f, 8.f, 8.f, 45.f, 45.f}});
  auto masks = torch::zeros({3, 64, 64});
  masks[0].slice(0, 8, 45).slice(1, 8, 45).fill_(1);
  masks[1].slice(0, 5, 42).slice(1, 4, 40).fill_(1);
  masks[2].fill_(1);
  t::MaskRcnnTaskOptions options;
  options.detector.num_classes = 2;
  torch::manual_seed(23);
  auto a = model->forward(images, boxes);
  torch::manual_seed(23);
  auto b = restored->forward(images, boxes);
  auto av = a.tensors(), bv = b.tensors();
  ASSERT_EQ(av.size(), 16U);
  for (std::size_t i = 0; i < av.size(); ++i)
    EXPECT_TRUE(torch::equal(av[i], bv[i])) << i;
  ASSERT_GT(a.matched_target_indices.numel(), 0);
  EXPECT_TRUE(
      torch::equal(boxes.index_select(0, a.matched_target_indices).select(1, 0),
                   a.mask_rois.select(1, 0)));
  torch::manual_seed(29);
  auto loss = t::mask_rcnn_loss(av, {.boxes = boxes, .masks = masks}, options);
  ASSERT_EQ(loss.components.size(), 5U);
  EXPECT_GT(loss.components.at("roi.mask").item<float>(), 0);
  torch::manual_seed(29);
  auto other = t::mask_rcnn_loss(bv, {.boxes = boxes, .masks = masks}, options);
  EXPECT_TRUE(torch::equal(loss.total, other.total));
  loss.total.backward();
  const auto before =
      model->named_parameters()["mask_predictor.weight"].detach().clone();
  torch::optim::SGD optimizer(model->parameters(),
                              torch::optim::SGDOptions(.001));
  optimizer.step();
  EXPECT_FALSE(
      torch::equal(before, model->named_parameters()["mask_predictor.weight"]));
  for (const auto& p : model->parameters())
    if (p.grad().defined())
      EXPECT_TRUE(torch::isfinite(p.grad()).all().item<bool>());
  model->eval();
  auto inference = model->forward(images);
  EXPECT_EQ(inference.mask_logits.size(0), 0);
  model->train();
  model->zero_grad();
  auto empty_boxes = torch::empty({0, 6});
  auto negative = model->forward(images, empty_boxes);
  auto negative_loss = t::mask_rcnn_loss(
      negative.tensors(),
      {.boxes = empty_boxes, .masks = torch::empty({0, 64, 64})}, options);
  EXPECT_TRUE(torch::isfinite(negative_loss.total).item<bool>());
  EXPECT_EQ(negative_loss.components.at("roi.mask").item<float>(), 0);
  negative_loss.total.backward();
  EXPECT_TRUE(
      model->named_parameters()["mask_predictor.weight"].grad().defined());
}
TEST(VisionMaskRcnn, EvaluatesBatchAboveSingleRoiSamplingBudget) {
  torch::set_num_threads(1);
  auto options = Small();
  options.detector.fpn_channels = 256;
  options.detector.rpn_pre_nms_eval = 1000;
  options.detector.rpn_post_nms_eval = 1000;
  options.detector.rpn_nms_threshold = 1.;
  r::MaskRcnn model(options);
  model->eval();
  torch::NoGradGuard guard;
  auto parameters = model->named_parameters();
  parameters["detector.rpn_bbox_pred.weight"].zero_();
  parameters["detector.rpn_bbox_pred.bias"].zero_();

  const auto output = model->forward(torch::randn({2, 3, 128, 128}));
  const auto& proposals = output.detector.proposals;
  ASSERT_EQ(proposals.size(0), 2000);
  EXPECT_EQ(proposals.slice(0, 0, 1000).select(1, 0).count_nonzero().item<I>(),
            0);
  EXPECT_EQ(proposals.slice(0, 1000, 2000).select(1, 0).sum().item<I>(), 1000);

  const std::vector<I> strides{4, 8, 16, 32};
  EXPECT_THROW(vision_ops::multiscale_roi_align(output.features, proposals,
                                               strides),
               ResourceExhausted);
  auto image0 = vision_ops::multiscale_roi_align(
      output.features, proposals.slice(0, 0, 1000), strides);
  auto image1 = vision_ops::multiscale_roi_align(
      output.features, proposals.slice(0, 1000, 2000), strides);
  auto detector = std::dynamic_pointer_cast<r::FasterRcnnImpl>(
      model->named_children()["detector"]);
  ASSERT_NE(detector, nullptr);
  const auto expected = detector->forward_box_head(torch::cat({image0, image1}));
  EXPECT_TRUE(torch::allclose(output.detector.class_logits, expected[0], 2e-4,
                              2e-5));
  EXPECT_TRUE(torch::allclose(output.detector.box_deltas, expected[1], 2e-4,
                              2e-5));
}
TEST(VisionMaskRcnn, CatalogRecipeAndDecodeUseFinalRegressedBoxes) {
  torch::set_num_threads(1);
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "mask_rcnn_resnet50_fpn";
  recipe.model.task = t::TaskKind::instance_segment;
  recipe.model.num_classes = 2;
  recipe.training.source = "__fixture__";
  recipe.data.letterbox.canvas = {64, 64};
  recipe.epochs = 1;
  recipe.data.augmentation.multi_source.total_epochs = 1;
  recipe.data.augmentation.multi_source.close_epochs = 0;
  auto binding = t::bind_task(recipe);
  EXPECT_EQ(binding.capability.component, "models_rcnn");
  EXPECT_EQ(binding.model->state().named_parameters().size(), 201U);
  EXPECT_EQ(binding.model->state().named_buffers().size(), 159U);
  binding.model->state().eval();
  torch::NoGradGuard guard;
  auto image = torch::zeros({1, 3, 64, 64});
  auto raw = binding.model->invoke(nn::Invocation{
      {image, torch::empty({0, 6}), torch::tensor({{64.f, 64.f}})}, {}});
  auto results = binding.decode(
      raw.value, {64, 64},
      {.confidence = 0., .max_candidates = 4, .max_detections = 2});
  ASSERT_EQ(results.size(), 1U);
  EXPECT_EQ(results[0].task, t::TaskKind::instance_segment);
  EXPECT_EQ(results[0].masks.size(0), results[0].boxes.size(0));
  EXPECT_EQ(results[0].masks.sizes().slice(1), (at::IntArrayRef{64, 64}));
  recipe.precision = training::PrecisionMode::cuda_float16;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
