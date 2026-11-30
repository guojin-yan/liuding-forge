// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/tasks/segmentation_loss.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/training/amp/autocast.hpp>
#include <jyppx/liuding/vision/tasks/data/targets.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>
#include <jyppx/liuding/vision/tasks/workflow/recipe.hpp>

#include <torch/cuda.h>

#include <cmath>
#include <gtest/gtest.h>

namespace jyppx::liuding::vision::tests {
namespace {
namespace t = tasks;
struct Fixture {
  t::YoloTaskOptions options;
  Tensor raw, proto, semantic;
  t::TaskTargets targets;
  t::YoloAssignment assignment;
  explicit Fixture(const Device& device, bool resize = false) {
    options.task = t::TaskKind::instance_segment;
    options.generation26 = options.end_to_end = true;
    options.segmentation_loss =
        t::SegmentationLossProfile::positive_area_bce_dice;
    options.mask_channels = options.detection.num_classes = 2;
    options.detection.reg_max = 1;
    options.max_mask_elements = 64;
    auto f = torch::TensorOptions().device(device);
    raw = torch::zeros({2, 8, 3}, f).requires_grad_(true);
    proto = torch::ones({2, 2, resize ? 2 : 4, resize ? 2 : 4}, f)
                .requires_grad_(true);
    semantic = torch::zeros({2, 2, 4, 4}, f).requires_grad_(true);
    targets.boxes = torch::tensor(
        {{0.f, 1.f, 1.f, 1.f, 3.f, 3.f}, {1.f, 0.f, 1.f, 1.f, 3.f, 3.f}}, f);
    targets.masks = torch::ones({2, 4, 4}, f).requires_grad_(true);
    targets.semantic_labels =
        torch::full({2, 4, 4}, -1, f.dtype(torch::kInt64));
    targets.semantic_labels[0].fill_(1);
    assignment.foreground = torch::zeros({2, 3}, f.dtype(torch::kBool));
    assignment.foreground.select(1, 1).fill_(true);
    assignment.target_indices =
        torch::tensor({{-1, 0, -1}, {-1, 1, -1}}, f.dtype(torch::kInt64));
    assignment.boxes = torch::zeros({2, 3, 4}, f);
    assignment.boxes.select(1, 1).copy_(targets.boxes.slice(1, 2, 6));
    assignment.scores = torch::zeros({2, 3, 2}, f);
  }
  std::array<Tensor, 2> loss(bool detached = false) const {
    return t::detail::positive_area_segmentation_loss(
        raw, proto, semantic, targets, assignment, {4, 4}, options, detached);
  }
};
void CheckClosedForm(const Device& device) {
  for (const bool resize : {false, true}) {
    Fixture f(device, resize);
    const auto loss = f.loss();
    EXPECT_NEAR(loss[0].item<double>(), std::log(2.), 2e-6);
    const auto expected_dice = (3 * (8. / 9.) + 8. / 25.) / 4;
    EXPECT_NEAR(loss[1].item<double>(), .5 * (std::log(2.) + expected_dice),
                2e-6);
    const auto versions = std::array{f.raw._version(), f.proto._version(),
                                     f.targets.masks._version()};
    auto gradient = torch::autograd::grad(
        {loss[0] + loss[1]}, {f.raw, f.proto, f.semantic, f.targets.masks}, {},
        true, true);
    for (const auto& g : gradient)
      EXPECT_TRUE(torch::isfinite(g).all().item<bool>());
    auto second = torch::autograd::grad(
        {gradient[0].square().sum()}, {f.raw, f.proto}, {}, false, false, true);
    for (const auto& g : second)
      if (g.defined()) EXPECT_TRUE(torch::isfinite(g).all().item<bool>());
    EXPECT_EQ(versions, (std::array{f.raw._version(), f.proto._version(),
                                    f.targets.masks._version()}));
    const auto detached = f.loss(true);
    const auto detached_gradient = torch::autograd::grad(
        {detached[0] + detached[1]}, {f.raw, f.proto, f.semantic}, {}, false,
        false, true);
    EXPECT_TRUE(detached_gradient[0].defined());
    EXPECT_FALSE(detached_gradient[1].defined());
    EXPECT_FALSE(detached_gradient[2].defined());
    f.assignment.foreground.zero_();
    const auto empty = f.loss();
    EXPECT_EQ(empty[0].item<float>(), 0);
    EXPECT_EQ(empty[1].item<float>(), 0);
    auto zeros = torch::autograd::grad({empty[0] + empty[1]},
                                       {f.raw, f.proto, f.semantic});
    for (const auto& g : zeros) EXPECT_EQ(g.abs().sum().item<float>(), 0);
  }
}
TEST(VisionSegmentationProfile, CpuClosedFormGradientsAndEmptyForeground) {
  CheckClosedForm(Device(torch::kCPU));
}
TEST(VisionSegmentationProfile, CudaClosedFormGradientsAndEmptyForeground) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckClosedForm(Device(torch::kCUDA, 0));
}
TEST(VisionSegmentationProfile,
     RejectsInvalidSupervisionAndBoundsBeforeExpansion) {
  Fixture f{Device(torch::kCPU)};
  EXPECT_NO_THROW(f.loss());
  f.options.max_mask_elements = 63;
  EXPECT_THROW(f.loss(), ResourceExhausted);
  f.options.max_mask_elements = 64;
  const auto labels = f.targets.semantic_labels;
  f.targets.semantic_labels = Tensor{};
  EXPECT_THROW(f.loss(), InvalidArgument);
  f.targets.semantic_labels = labels.to(torch::kFloat32);
  EXPECT_THROW(f.loss(), InvalidArgument);
  f.targets.semantic_labels = labels;
  f.targets.semantic_labels[0][0][0] = 2;
  EXPECT_THROW(f.loss(), InvalidArgument);
  f.targets.semantic_labels[0][0][0] = 1;
  {
    torch::NoGradGuard guard;
    f.targets.masks[0][0][0] = .5;
  }
  EXPECT_THROW(f.loss(), InvalidArgument);
}
TEST(VisionSegmentationProfile,
     ExplicitRecipeRoundTripIdentityAndApplicability) {
  t::RecipeSpec r;
  r.schema_version = 2;
  r.model.architecture = "yolo26n";
  r.model.task = t::TaskKind::instance_segment;
  r.training.source = "not-opened.json";
  const auto original = t::recipe_json(r), identity = t::recipe_identity(r);
  EXPECT_EQ(original.find("segmentation_loss"), std::string::npos);
  r.segmentation_loss = t::SegmentationLossProfile::positive_area_bce_dice;
  const auto encoded = t::recipe_json(r);
  const auto restored =
      t::parse_recipe(encoded, std::filesystem::current_path());
  EXPECT_EQ(restored.segmentation_loss, r.segmentation_loss);
  EXPECT_NE(t::recipe_identity(r), identity);
  EXPECT_EQ(t::bind_task(r).yolo.segmentation_loss, r.segmentation_loss);
  auto invalid = r;
  invalid.schema_version = 1;
  EXPECT_THROW(t::check_recipe(invalid), InvalidArgument);
  invalid = r;
  invalid.model.task = t::TaskKind::pose;
  EXPECT_THROW(t::check_recipe(invalid), InvalidArgument);
  invalid = r;
  invalid.model.architecture = "yolo11n";
  EXPECT_THROW(t::check_recipe(invalid), InvalidArgument);
  invalid = r;
  invalid.segmentation_loss = static_cast<t::SegmentationLossProfile>(99);
  EXPECT_THROW(t::check_recipe(invalid), InvalidArgument);
  r.segmentation_loss = t::SegmentationLossProfile::score_weighted;
  EXPECT_EQ(t::recipe_json(r), original);
  EXPECT_EQ(t::recipe_identity(r), identity);
  const auto key = original.rfind('}');
  for (const auto& value : {"7", "\"unknown\""}) {
    auto malformed = original;
    malformed.insert(key, std::string(",\"segmentation_loss\":") + value);
    EXPECT_THROW(t::parse_recipe(malformed, std::filesystem::current_path()),
                 InvalidArgument);
  }
}
TEST(VisionSegmentationProfile, CanonicalOverlapFollowsTargetRowOrder) {
  namespace im = data::image;
  im::ImageBatch batch;
  batch.images = torch::zeros({2, 3, 4, 4});
  batch.items.resize(2);
  batch.items[1].annotation = std::make_shared<im::VisionAnnotationRecord>();
  auto annotation = std::make_shared<im::VisionAnnotationRecord>();
  im::VisionObject first, second;
  first.box = im::ImageBox{0, 0, 3, 3};
  first.polygons = {{{0, 0}, {3, 0}, {3, 3}, {0, 3}}};
  second.category = 1;
  second.box = im::ImageBox{1, 1, 4, 4};
  second.polygons = {{{1, 1}, {4, 1}, {4, 4}, {1, 4}}};
  annotation->objects = {first, second};
  batch.items[0].annotation = annotation;
  t::YoloTaskOptions options;
  options.task = t::TaskKind::instance_segment;
  options.segmentation_loss =
      t::SegmentationLossProfile::positive_area_bce_dice;
  const auto projected = t::project_task_targets(batch, options);
  EXPECT_EQ(projected.masks.size(0), 2);
  EXPECT_EQ(projected.semantic_labels[0][1][1].item<int>(), 1);
  EXPECT_EQ(projected.semantic_labels[0][0][0].item<int>(), 0);
  EXPECT_EQ(projected.semantic_labels[0][0][3].item<int>(), -1);
  EXPECT_TRUE((projected.semantic_labels[1] == -1).all().item<bool>());
  annotation->objects = {second, first};
  EXPECT_EQ(t::project_task_targets(batch, options)
                .semantic_labels[0][1][1]
                .item<int>(),
            0);
  options.segmentation_loss = t::SegmentationLossProfile::score_weighted;
  EXPECT_FALSE(
      t::project_task_targets(batch, options).semantic_labels.defined());
}
TEST(VisionSegmentationProfile, NearestClassMapAvoidsFullResolutionExpansion) {
  Fixture f(Device(torch::kCPU), true);
  f.options.detection.num_classes = 8;
  f.options.max_mask_elements = 256;
  f.raw = torch::zeros({2, 14, 3}).requires_grad_(true);
  f.semantic =
      torch::linspace(-2, 2, 240).view({2, 8, 3, 5}).requires_grad_(true);
  f.targets.masks = torch::ones({2, 8, 8});
  f.targets.semantic_labels =
      (torch::arange(128, torch::kInt64) % 9 - 1).view({2, 8, 8});
  auto full = torch::zeros({2, 8, 8, 8});
  const auto labels = f.targets.semantic_labels.unsqueeze(1);
  full.scatter_(1, labels.clamp_min(0), (labels >= 0).to(torch::kFloat32));
  const auto target = torch::nn::functional::interpolate(
      full, torch::nn::functional::InterpolateFuncOptions()
                .size(std::vector<std::int64_t>{3, 5})
                .mode(torch::kNearest));
  const auto probability = f.semantic.sigmoid();
  const auto dice = (1 - (2 * (probability * target).sum({2, 3}) + 1) /
                             (probability.sum({2, 3}) + target.sum({2, 3}) + 1))
                        .mean(1)
                        .mean();
  const auto expected = torch::nn::functional::binary_cross_entropy_with_logits(
                            f.semantic, target) *
                            .5 +
                        dice * .5;
  const auto actual = f.loss()[1];
  EXPECT_TRUE(torch::equal(actual, expected));
  const auto actual_gradient =
      torch::autograd::grad({actual * 3.7}, {f.semantic});
  const auto expected_gradient =
      torch::autograd::grad({expected * 3.7}, {f.semantic});
  EXPECT_TRUE(torch::equal(actual_gradient[0], expected_gradient[0]));
  f.raw = torch::zeros({2, 14, 1}).expand({2, 14, 300});
  EXPECT_THROW(f.loss(), ResourceExhausted);
}
void CheckPrecision(const Device& device) {
  for (const auto dtype :
       {torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
    Fixture actual(device), expected(device);
    auto raw = torch::linspace(-.4, .4, 48).view({2, 8, 3}).to(device, dtype);
    actual.raw = raw.transpose(1, 2)
                     .contiguous()
                     .transpose(1, 2)
                     .detach()
                     .requires_grad_(true);
    actual.proto = torch::linspace(.1, .8, 64)
                       .view({2, 2, 4, 4})
                       .to(device, dtype)
                       .transpose(2, 3)
                       .detach()
                       .requires_grad_(true);
    actual.semantic = torch::linspace(-1, 1, 64)
                          .view({2, 2, 4, 4})
                          .to(device, dtype)
                          .detach()
                          .requires_grad_(true);
    expected.raw = actual.raw.to(torch::kFloat32).detach().requires_grad_(true);
    expected.proto =
        actual.proto.to(torch::kFloat32).detach().requires_grad_(true);
    expected.semantic =
        actual.semantic.to(torch::kFloat32).detach().requires_grad_(true);
    const auto reference = expected.loss();
    const auto gradients = torch::autograd::grad(
        {reference[0] + reference[1]},
        {expected.raw, expected.proto, expected.semantic});
    const auto versions =
        std::array{actual.raw._version(), actual.proto._version(),
                   actual.semantic._version()};
    std::array<Tensor, 2> result;
    {
      // Match Trainer::invoke_step: autocast is scoped to the forward, and
      // backward runs after restoring the caller's dispatch state.
      training::amp::AutocastGuard guard(
          device.type(), device.is_cpu() || dtype == torch::kFloat32
                             ? torch::kBFloat16
                             : dtype);
      result = actual.loss();
    }
    EXPECT_EQ(result[0].scalar_type(), torch::kFloat32);
    EXPECT_EQ(result[1].scalar_type(), torch::kFloat32);
    for (std::size_t i = 0; i < result.size(); ++i)
      EXPECT_TRUE(torch::allclose(result[i], reference[i], 2e-4, 2e-5));
    const auto actual_gradients = torch::autograd::grad(
        {result[0] + result[1]}, {actual.raw, actual.proto, actual.semantic});
    for (std::size_t i = 0; i < gradients.size(); ++i)
      EXPECT_TRUE(torch::allclose(actual_gradients[i], gradients[i].to(dtype),
                                  2e-4, 2e-5));
    EXPECT_EQ(versions,
              (std::array{actual.raw._version(), actual.proto._version(),
                          actual.semantic._version()}));
  }
}
TEST(VisionSegmentationProfile, CpuStridedInputsAndAutocastPreserveFp32) {
  CheckPrecision(Device(torch::kCPU));
}
TEST(VisionSegmentationProfile, CudaStridedInputsAndAutocastPreserveFp32) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckPrecision(Device(torch::kCUDA, 0));
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
