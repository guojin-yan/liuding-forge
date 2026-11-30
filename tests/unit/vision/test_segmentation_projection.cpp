// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/tasks/data/opencv_preparation.hpp>
#include <jyppx/liuding/vision/tasks/data/targets.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>
#include <jyppx/liuding/vision/tasks/workflow/recipe.hpp>

#include <torch/cuda.h>

#include <gtest/gtest.h>
#include <limits>

namespace jyppx::liuding::vision::tests {
namespace {
namespace t = tasks;
namespace im = data::image;
t::YoloTaskOptions Options() {
  t::YoloTaskOptions o;
  o.task = t::TaskKind::instance_segment;
  o.end_to_end = o.generation26 = true;
  o.segmentation_loss = t::SegmentationLossProfile::positive_area_bce_dice;
  o.segmentation_targets = t::SegmentationTargetProjection::opencv_overlap;
  o.segmentation_mask_ratio = 2;
  return o;
}
im::VisionObject Square(bool small) {
  im::VisionObject object;
  object.category = small ? 1 : 0;
  const double lo = small ? 2 : 0, hi = small ? 5 : 7;
  object.box = im::ImageBox{lo, lo, hi, hi};
  object.polygons = {{{lo, lo}, {hi, lo}, {hi, hi}, {lo, hi}}};
  return object;
}
im::ImageBatch Batch(const Device& device = Device(torch::kCPU)) {
  im::ImageBatch batch;
  batch.images = torch::zeros(
      {2, 3, 8, 8}, torch::TensorOptions().device(device).dtype(torch::kUInt8));
  batch.items.resize(2);
  auto annotation = std::make_shared<im::VisionAnnotationRecord>();
  annotation->objects = {Square(true), Square(false)};
  batch.items[0].annotation = annotation;
  batch.items[1].annotation = std::make_shared<im::VisionAnnotationRecord>();
  return batch;
}
TEST(VisionSegmentationProjection, CpuOverlapSortAndBinarySupervision) {
  if (!t::yolo_opencv_available()) GTEST_SKIP() << "OpenCV not built";
  auto batch = Batch();
  const auto version = batch.images._version();
  const auto result = t::project_task_targets(batch, Options());
  EXPECT_EQ(result.masks.sizes(), torch::IntArrayRef({2, 4, 4}));
  EXPECT_EQ(result.semantic_labels.sizes(), torch::IntArrayRef({2, 4, 4}));
  EXPECT_EQ(result.boxes[0][1].item<int>(), 0);
  EXPECT_EQ(result.boxes[1][1].item<int>(), 1);
  EXPECT_EQ(result.masks[0].sum().item<int>(), 12);
  EXPECT_EQ(result.masks[1].sum().item<int>(), 4);
  EXPECT_EQ(result.semantic_labels[0][0][0].item<int>(), 0);
  EXPECT_EQ(result.semantic_labels[0][1][1].item<int>(), 1);
  EXPECT_TRUE((result.semantic_labels[1] == -1).all().item<bool>());
  EXPECT_TRUE(((result.masks == 0) | (result.masks == 1)).all().item<bool>());
  EXPECT_EQ(batch.items[0].annotation->objects[0].category, 1);
  EXPECT_EQ(batch.images._version(), version);
}
TEST(VisionSegmentationProjection, CudaMatchesCpuWithoutSourceMutation) {
  if (!t::yolo_opencv_available()) GTEST_SKIP() << "OpenCV not built";
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  auto cpu = Batch(), gpu = Batch(Device(torch::kCUDA, 0));
  const auto expected = t::project_task_targets(cpu, Options());
  const auto actual = t::project_task_targets(gpu, Options());
  EXPECT_TRUE(torch::equal(actual.boxes.cpu(), expected.boxes));
  EXPECT_TRUE(torch::equal(actual.masks.cpu(), expected.masks));
  EXPECT_TRUE(
      torch::equal(actual.semantic_labels.cpu(), expected.semantic_labels));
  EXPECT_EQ(actual.masks.device(), gpu.images.device());
  EXPECT_EQ(gpu.items[0].annotation->objects[0].category, 1);
}
TEST(VisionSegmentationProjection, StableTiesFilteringAndEmptyImages) {
  if (!t::yolo_opencv_available()) GTEST_SKIP() << "OpenCV not built";
  auto batch = Batch();
  auto annotation = std::make_shared<im::VisionAnnotationRecord>();
  auto first = Square(false), second = first;
  second.category = 1;
  auto ignored = Square(true);
  ignored.ignore = true;
  annotation->objects = {first, second, ignored};
  batch.items[0].annotation = annotation;
  const auto result = t::project_task_targets(batch, Options());
  EXPECT_EQ(result.boxes.size(0), 2);
  EXPECT_EQ(result.boxes[0][1].item<int>(), 0);
  EXPECT_EQ(result.boxes[1][1].item<int>(), 1);
  EXPECT_EQ(result.masks[0].sum().item<int>(), 0);
  EXPECT_EQ(result.masks[1].sum().item<int>(), 16);
  EXPECT_TRUE((result.semantic_labels[0] == 1).all().item<bool>());
  batch.items[0].annotation = std::make_shared<im::VisionAnnotationRecord>();
  const auto empty = t::project_task_targets(batch, Options());
  EXPECT_EQ(empty.masks.size(0), 0);
  EXPECT_TRUE((empty.semantic_labels == -1).all().item<bool>());
}
TEST(VisionSegmentationProjection, RejectsGeometryRatioAndWorkingBounds) {
  if (!t::yolo_opencv_available()) GTEST_SKIP() << "OpenCV not built";
  auto batch = Batch();
  auto o = Options();
  o.max_mask_elements = 64;
  EXPECT_NO_THROW(t::project_task_targets(batch, o));
  o.max_mask_elements = 63;
  EXPECT_THROW(t::project_task_targets(batch, o), ResourceExhausted);
  o = Options();
  for (const auto ratio : {0, 9, 65}) {
    o.segmentation_mask_ratio = ratio;
    EXPECT_THROW(t::project_task_targets(batch, o), InvalidArgument);
  }
  o = Options();
  auto annotation = std::make_shared<im::VisionAnnotationRecord>();
  annotation->objects = {Square(false)};
  batch.items[0].annotation = annotation;
  annotation->objects[0].polygons.push_back(annotation->objects[0].polygons[0]);
  EXPECT_THROW(t::project_task_targets(batch, o), InvalidArgument);
  annotation->objects[0] = Square(false);
  annotation->objects[0].polygons[0][0].x =
      std::numeric_limits<double>::infinity();
  EXPECT_THROW(t::project_task_targets(batch, o), InvalidArgument);
  annotation->objects[0] = Square(false);
  annotation->objects[0].rle = im::ImageMaskRle{};
  EXPECT_THROW(t::project_task_targets(batch, o), InvalidArgument);
  o.segmentation_loss = t::SegmentationLossProfile::score_weighted;
  EXPECT_THROW(t::project_task_targets(Batch(), o), InvalidArgument);
}
TEST(VisionSegmentationProjection, RecipeIdentityAndMalformedSelections) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "yolo26n";
  recipe.model.task = t::TaskKind::instance_segment;
  recipe.segmentation_loss = t::SegmentationLossProfile::positive_area_bce_dice;
  recipe.training.source = "not-opened.json";
  const auto original = t::recipe_json(recipe),
             identity = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("segmentation_targets"), std::string::npos);
  recipe.segmentation_targets = t::SegmentationTargetProjection::opencv_overlap;
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_EQ(restored.segmentation_targets, recipe.segmentation_targets);
  EXPECT_EQ(restored.segmentation_mask_ratio, 4);
  EXPECT_NE(t::recipe_identity(restored), identity);
  EXPECT_EQ(t::bind_task(restored).yolo.segmentation_targets,
            recipe.segmentation_targets);
  const auto ratio4 = t::recipe_identity(recipe);
  recipe.segmentation_mask_ratio = 2;
  EXPECT_NE(t::recipe_identity(recipe), ratio4);
  recipe.segmentation_targets = t::SegmentationTargetProjection::canonical;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  for (const auto& section :
       {"7", "{}", "{\"profile\":\"other\"}",
        "{\"profile\":\"opencv-overlap\",\"mask_ratio\":0}",
        "{\"profile\":\"opencv-overlap\",\"mask_ratio\":2.5}"}) {
    auto malformed = original;
    malformed.insert(malformed.rfind('}'),
                     std::string(",\"segmentation_targets\":") + section);
    EXPECT_THROW(t::parse_recipe(malformed, std::filesystem::current_path()),
                 InvalidArgument);
  }
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
