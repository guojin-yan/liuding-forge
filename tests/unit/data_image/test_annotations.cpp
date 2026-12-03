// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.

#include <jyppx/liuding/data_image/annotation_files.hpp>
#include <jyppx/liuding/data_image/annotations.hpp>
#include <jyppx/liuding/data_image/panoptic.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <string>

namespace {
using namespace jyppx::liuding::data::image;

const char* kCoco = R"({
  "images":[{"id":17,"file_name":"train/猫.jpg","width":100,"height":50},
            {"id":91,"file_name":"empty.png","width":20,"height":20}],
  "categories":[{"id":90,"name":"猫"},{"id":3,"name":"dog"}],
  "annotations":[{"id":22,"image_id":17,"category_id":3,
    "bbox":[10,5,20,15],"area":280,"iscrowd":1,
    "segmentation":[[10,5,30,5,30,20,10,20]]}]
})";

AnnotationReadOptions Yolo() {
  AnnotationReadOptions options;
  options.width = 100;
  options.height = 50;
  options.image_path = "images/a.jpg";
  options.categories = {{19, "cat"}, {91, "dog"}};
  return options;
}

std::string Replace(std::string text, const std::string& from,
                    const std::string& to) {
  const auto position = text.find(from);
  if (position == std::string::npos) return {};
  text.replace(position, from.size(), to);
  return text;
}

TEST(ImageAnnotationTest, CocoPreservesSparseIdsCategoriesCrowdAndEmptyImages) {
  const auto index = parse_annotations(kCoco, AnnotationFormat::coco_instances);
  ASSERT_EQ(index.images.size(), 2U);
  ASSERT_EQ(index.categories.size(), 2U);
  EXPECT_EQ(index.categories[0].source_id, 90);
  EXPECT_EQ(index.categories[1].source_id, 3);
  EXPECT_EQ(index.images[0].image_path, "train/猫.jpg");
  EXPECT_TRUE(index.images[1].objects.empty());
  ASSERT_EQ(index.images[0].objects.size(), 1U);
  const auto& object = index.images[0].objects.front();
  EXPECT_EQ(object.category, 1U);
  EXPECT_EQ(object.source_id, 22);
  EXPECT_TRUE(object.crowd);
  ASSERT_TRUE(object.box);
  EXPECT_EQ(object.box->x_max, 30);
  EXPECT_EQ(object.box->y_max, 20);
  EXPECT_EQ(object.area, 280);
  ASSERT_EQ(object.polygons.size(), 1U);
  EXPECT_EQ(object.polygons.front().size(), 4U);
  EXPECT_EQ(index.source_sha256.size(), 64U);
  EXPECT_EQ(
      index.source_sha256,
      parse_annotations(kCoco, AnnotationFormat::coco_instances).source_sha256);
}

TEST(ImageAnnotationTest, CocoDropsOnlyConsecutiveIdenticalPolygonVertices) {
  constexpr auto ring = "10,5,30,5,30,20,10,20";
  constexpr auto redundant = "10,5,10,5,30,5,30,20,30,20,10,20,10,5,10,5";
  const auto input = Replace(kCoco, ring, redundant);
  const auto result = parse_annotations(input, AnnotationFormat::coco_instances);
  const auto& object = result.images[0].objects[0];
  ASSERT_EQ(object.polygons.size(), 1U);
  const auto& points = object.polygons[0];
  ASSERT_EQ(points.size(), 5U);
  const std::array<ImagePoint, 5> expected{{{10, 5}, {30, 5}, {30, 20},
                                            {10, 20}, {10, 5}}};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(points[i].x, expected[i].x);
    EXPECT_EQ(points[i].y, expected[i].y);
  }

  AnnotationReadOptions limited;
  limited.limits.max_points = 7;
  EXPECT_THROW(parse_annotations(input, AnnotationFormat::coco_instances, limited),
               jyppx::liuding::ResourceExhausted);
  for (const auto* invalid : {"10,5,10,5,30,5,30,5",
                              "10,5,10,5,30,20,10,20,30,5",
                              "10,5,10,5,30,5,10,5,10,20",
                              "10,5,10,5,30,5,130,20,130,20,10,20"})
    EXPECT_THROW(parse_annotations(Replace(kCoco, ring, invalid),
                                   AnnotationFormat::coco_instances),
                 jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, CocoPolygonRleMatchesFixedReference) {
  const auto document = [](std::string_view polygons) {
    return std::string(R"({"images":[{"id":1,"file_name":"a.jpg","width":8,"height":8}],"categories":[{"id":1,"name":"cat"}],"annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[0,0,8,8],"segmentation":)") +
           std::string(polygons) + "}]}";
  };
  struct Fixture {
    std::string_view polygons;
    std::vector<std::uint64_t> counts;
  };
  // Canonical column-major runs from pycocotools 2.0.11.
  const std::array cases{
      Fixture{"[[0,0,7,7,0,7,7,0]]", {6,1,1,1,4,2,1,2,2,3,1,7,1,2,2,3,1,1,4,2,7,1,9}},
      Fixture{"[[1,1,6,1,6,6,1,6],[3,3,8,3,8,8,3,8]]", {9,5,3,5,3,7,1,7,1,7,3,5,3,5}},
      Fixture{"[[0,0,8,0,8,8,0,8]]", {0,64}},
      Fixture{"[[1.02,1,1.05,1,6.5,1.4,1.3,6.1]]", {9,5,3,4,4,3,5,2,6,1,22}},
      Fixture{"[[1,1,3,3,6,6]]", {64}},
  };
  AnnotationReadOptions options;
  options.coco_polygon_rle = true;
  for (const auto& fixture : cases) {
    const auto result = parse_annotations(document(fixture.polygons),
                                          AnnotationFormat::coco_instances, options);
    const auto& object = result.images[0].objects[0];
    EXPECT_TRUE(object.polygons.empty());
    ASSERT_TRUE(object.rle);
    EXPECT_EQ(object.rle->width, 8U);
    EXPECT_EQ(object.rle->height, 8U);
    EXPECT_EQ(object.rle->counts, fixture.counts) << fixture.polygons;
  }
  EXPECT_THROW(parse_annotations(document(cases.front().polygons),
                                 AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
  options.limits.max_geometry_checks = 1;
  EXPECT_THROW(parse_annotations(document(cases.front().polygons),
                                 AnnotationFormat::coco_instances, options),
               jyppx::liuding::ResourceExhausted);
  options.limits.max_geometry_checks = 1'000;
  options.limits.max_rle_runs = 1;
  EXPECT_THROW(parse_annotations(document(cases.front().polygons),
                                 AnnotationFormat::coco_instances, options),
               jyppx::liuding::ResourceExhausted);
  options.coco_detection_boxes = true;
  EXPECT_THROW(parse_annotations(document(cases.front().polygons),
                                 AnnotationFormat::coco_instances, options),
               jyppx::liuding::InvalidArgument);
}

TEST(ImageAnnotationTest, CocoRejectsDuplicateAndDanglingIdentities) {
  EXPECT_THROW(parse_annotations(
                   Replace(kCoco, "\"category_id\":3", "\"category_id\":7"),
                   AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
  EXPECT_THROW(
      parse_annotations(Replace(kCoco, "\"image_id\":17", "\"image_id\":99"),
                        AnnotationFormat::coco_instances),
      jyppx::liuding::SerializationError);
  EXPECT_THROW(parse_annotations(Replace(kCoco, "\"id\":91", "\"id\":17"),
                                 AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
  EXPECT_THROW(parse_annotations(Replace(kCoco, "\"width\":100",
                                         "\"width\":100,\"width\":100"),
                                 AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, CocoLargeObjectArrayKeepsOrderAndNumericTypes) {
  constexpr std::size_t count = 80000;
  std::string document =
      R"({"images":[{"id":1,"file_name":"a.jpg","width":100,"height":100}],"categories":[{"id":2,"name":"cat"}],"annotations":[)";
  document.reserve(count * 96);
  for (std::size_t i = 0; i < count; ++i) {
    if (i) document += ',';
    document +=
        "{\"id\":" + std::to_string(i + 1) +
        R"(,"image_id":1,"category_id":2,"bbox":[1,2,3,4],"area":12.0,"iscrowd":false})";
  }
  document +=
      R"(],"ignored":{"nil":null,"flag":true,"signed":-1,"unsigned":18446744073709551615,"floating":1.25,"nested":[{},[],false]}})";
  const auto index =
      parse_annotations(document, AnnotationFormat::coco_instances);
  ASSERT_EQ(index.images.size(), 1U);
  ASSERT_EQ(index.images.front().objects.size(), count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& object = index.images.front().objects[i];
    EXPECT_EQ(object.source_id, static_cast<std::int64_t>(i + 1));
    EXPECT_FALSE(object.crowd);
    ASSERT_TRUE(object.box);
    EXPECT_DOUBLE_EQ(object.box->x_max, 4.);
    EXPECT_DOUBLE_EQ(object.area.value(), 12.);
  }
}

TEST(ImageAnnotationTest, JsonContainerEventsKeepExactNodeBudget) {
  const auto* empty = R"({"images":[],"categories":[],"annotations":[]})";
  AnnotationReadOptions options;
  options.limits.max_nodes = 10;
  EXPECT_THROW(
      parse_annotations(empty, AnnotationFormat::coco_instances, options),
      jyppx::liuding::ResourceExhausted);
  options.limits.max_nodes = 11;
  EXPECT_TRUE(
      parse_annotations(empty, AnnotationFormat::coco_instances, options)
          .images.empty());
}

TEST(ImageAnnotationTest, IgnoredJsonMetadataStillChecksKeysAndStringBudgets) {
  AnnotationReadOptions options;
  options.limits.max_string_bytes = 16;
  options.limits.max_rle_bytes = 64;
  const std::string prefix =
      R"({"images":[],"categories":[],"annotations":[],"ignored":)";
  const auto rle = prefix + "{\"counts\":\"" + std::string(64, 'A') + "\"}}";
  EXPECT_NO_THROW(
      parse_annotations(rle, AnnotationFormat::coco_instances, options));
  options.limits.max_rle_bytes = 63;
  EXPECT_THROW(
      parse_annotations(rle, AnnotationFormat::coco_instances, options),
      jyppx::liuding::ResourceExhausted);
  options.limits.max_rle_bytes = 64;
  EXPECT_THROW(parse_annotations(
                   prefix + "{\"counts\":[\"" + std::string(64, 'A') + "\"]}}",
                   AnnotationFormat::coco_instances, options),
               jyppx::liuding::ResourceExhausted);
  EXPECT_THROW(parse_annotations(prefix + R"({"a":[],"a":null}})",
                                 AnnotationFormat::coco_instances, options),
               jyppx::liuding::SerializationError);
  EXPECT_THROW(parse_annotations(prefix + R"({"a":[1,]}})",
                                 AnnotationFormat::coco_instances, options),
               jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, CocoRejectsTraversalAndInvalidGeometry) {
  EXPECT_THROW(parse_annotations(Replace(kCoco, "train/猫.jpg", "../a.jpg"),
                                 AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
  EXPECT_THROW(parse_annotations(Replace(kCoco, "[10,5,20,15]", "[10,5,-1,15]"),
                                 AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
  EXPECT_THROW(parse_annotations(Replace(kCoco, "[10,5,20,15]", "[90,5,20,15]"),
                                 AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest,
     ExplicitCocoDetectionPolicyClipsFiltersAndOmitsMasks) {
  AnnotationReadOptions options;
  options.coco_detection_boxes = true;
  auto clipped =
      parse_annotations(Replace(kCoco, "[10,5,20,15]", "[-10,40,30,20]"),
                        AnnotationFormat::coco_instances, options);
  ASSERT_EQ(clipped.images[0].objects.size(), 1U);
  const auto& object = clipped.images[0].objects[0];
  EXPECT_EQ(object.box->x_min, 0);
  EXPECT_EQ(object.box->y_min, 40);
  EXPECT_EQ(object.box->x_max, 20);
  EXPECT_EQ(object.box->y_max, 50);
  EXPECT_TRUE(object.polygons.empty());
  EXPECT_FALSE(object.rle);
  EXPECT_TRUE(object.crowd);
  EXPECT_EQ(object.source_id, 22);
  EXPECT_EQ(object.area, 280);
  const auto large_area = Replace(kCoco, "\"area\":280", "\"area\":10000");
  EXPECT_EQ(
      parse_annotations(large_area, AnnotationFormat::coco_instances, options)
          .images[0]
          .objects[0]
          .area,
      10000);
  EXPECT_THROW(parse_annotations(large_area, AnnotationFormat::coco_instances),
               jyppx::liuding::SerializationError);
  for (const auto box : {"[10,5,20,0]", "[10,5,-1,15]", "[100,5,20,15]"}) {
    const auto filtered =
        parse_annotations(Replace(kCoco, "[10,5,20,15]", box),
                          AnnotationFormat::coco_instances, options);
    ASSERT_EQ(filtered.images.size(), 2U);
    EXPECT_TRUE(filtered.images[0].objects.empty());
    EXPECT_TRUE(filtered.images[1].objects.empty());
  }
  EXPECT_NO_THROW(parse_annotations(
      Replace(kCoco, "[[10,5,30,5,30,20,10,20]]", "\"unused-mask\""),
      AnnotationFormat::coco_instances, options));
  EXPECT_THROW(
      parse_annotations(kCoco, AnnotationFormat::coco_keypoints, options),
      jyppx::liuding::InvalidArgument);
}

TEST(ImageAnnotationTest, CocoDetectionFilteringStillValidatesIdsAndLimits) {
  AnnotationReadOptions options;
  options.coco_detection_boxes = true;
  const auto empty = Replace(kCoco, "[10,5,20,15]", "[10,5,20,0]");
  EXPECT_THROW(parse_annotations(
                   Replace(empty, "\"category_id\":3", "\"category_id\":7"),
                   AnnotationFormat::coco_instances, options),
               jyppx::liuding::SerializationError);
  EXPECT_THROW(
      parse_annotations(Replace(empty, "\"image_id\":17", "\"image_id\":99"),
                        AnnotationFormat::coco_instances, options),
      jyppx::liuding::SerializationError);
  EXPECT_THROW(
      parse_annotations(Replace(kCoco, "[10,5,20,15]", "[1e308,5,1e308,15]"),
                        AnnotationFormat::coco_instances, options),
      jyppx::liuding::SerializationError);
  options.limits.max_objects = 0;
  EXPECT_THROW(
      parse_annotations(empty, AnnotationFormat::coco_instances, options),
      jyppx::liuding::ResourceExhausted);
}

TEST(ImageAnnotationTest,
     CocoBoxOnlyDiscardedMasksKeepJsonValidationAndBudgets) {
  AnnotationReadOptions options;
  options.coco_detection_boxes = true;
  const auto mask = std::string("[[10,5,30,5,30,20,10,20]]");
  const auto parsed =
      parse_annotations(kCoco, AnnotationFormat::coco_instances, options);
  ASSERT_EQ(parsed.images[0].objects.size(), 1U);
  EXPECT_TRUE(parsed.images[0].objects[0].polygons.empty());
  for (const auto* invalid : {R"({"a":1,"a":2})", "[1e9999]", "[0,]"}) {
    EXPECT_THROW(parse_annotations(Replace(kCoco, mask, invalid),
                                   AnnotationFormat::coco_instances, options),
                 jyppx::liuding::SerializationError);
  }
  options.limits.max_string_bytes = 16;
  EXPECT_THROW(parse_annotations(
                   Replace(kCoco, mask, "[\"" + std::string(17, 'A') + "\"]"),
                   AnnotationFormat::coco_instances, options),
               jyppx::liuding::ResourceExhausted);
  options.limits.max_rle_bytes = 16;
  EXPECT_THROW(
      parse_annotations(
          Replace(kCoco, mask, "{\"counts\":\"" + std::string(17, 'A') + "\"}"),
          AnnotationFormat::coco_instances, options),
      jyppx::liuding::ResourceExhausted);
  options.limits.max_nodes = 100;
  std::string many = "[0";
  for (int i = 0; i < 100; ++i) many += ",0";
  many += ']';
  EXPECT_THROW(parse_annotations(Replace(kCoco, mask, many),
                                 AnnotationFormat::coco_instances, options),
               jyppx::liuding::ResourceExhausted);
}

TEST(ImageAnnotationTest,
     CocoDecodesCompressedRleSignedDeltasWithoutChangingMask) {
  const std::string prefix =
      R"({"images":[{"id":1,"file_name":"x.png","width":3,"height":2}],
    "categories":[{"id":5,"name":"object"}],"annotations":[
    {"id":1,"image_id":1,"category_id":5,"iscrowd":1,
     "segmentation":{"size":[2,3],"counts":)";
  const auto a = parse_annotations(prefix + "[0,3,1,1,1]}}]}",
                                   AnnotationFormat::coco_instances);
  const auto b = parse_annotations(prefix + "\"031N0\"}}]}",
                                   AnnotationFormat::coco_instances);
  ASSERT_TRUE(a.images[0].objects[0].rle);
  ASSERT_TRUE(b.images[0].objects[0].rle);
  EXPECT_EQ(a.images[0].objects[0].rle->counts,
            b.images[0].objects[0].rle->counts);
  EXPECT_EQ(b.images[0].objects[0].rle->counts,
            (std::vector<std::uint64_t>{0, 3, 1, 1, 1}));
  EXPECT_THROW(
      parse_annotations(prefix + "[0,7]}}]}", AnnotationFormat::coco_instances),
      jyppx::liuding::SerializationError);
  EXPECT_THROW(
      parse_annotations(prefix + "\"o\"}}]}", AnnotationFormat::coco_instances),
      jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, CocoKeypointVisibilityAndSkeletonAreNotDropped) {
  const auto index = parse_annotations(
      R"({"images":[{"id":1,"file_name":"pose.png","width":10,"height":20}],
    "categories":[{"id":17,"name":"person","keypoints":["left","right"],"skeleton":[[1,2]]}],
    "annotations":[{"id":2,"image_id":1,"category_id":17,
      "keypoints":[3,4,1,0,0,0],"num_keypoints":1}]})",
      AnnotationFormat::coco_keypoints);
  EXPECT_EQ(index.categories[0].skeleton[0][0], 0U);
  EXPECT_EQ(index.categories[0].skeleton[0][1], 1U);
  EXPECT_EQ(index.images[0].objects[0].keypoints[0].visibility, 1U);
  EXPECT_EQ(index.images[0].objects[0].keypoints[1].visibility, 0U);
}

TEST(ImageAnnotationTest, CocoPanopticPreservesSegmentIdAndMaskReference) {
  const auto index = parse_annotations(
      R"({"images":[{"id":4,"file_name":"image.jpg","width":10,"height":5}],
    "categories":[{"id":9,"name":"road","isthing":0}],
    "annotations":[{"image_id":4,"file_name":"maps/image.png","segments_info":[
      {"id":16777215,"category_id":9,"area":50,"iscrowd":0,"bbox":[0,0,10,5]}]}]})",
      AnnotationFormat::coco_panoptic);
  EXPECT_FALSE(index.categories[0].is_thing);
  EXPECT_EQ(index.images[0].panoptic_mask_path, "maps/image.png");
  EXPECT_EQ(index.images[0].objects[0].source_id, 16777215);
}

TEST(ImageAnnotationTest, YoloDetectionMapsNormalizedBoxesAndKeepsClassTable) {
  const auto index = parse_annotations(
      "1 0.5 0.5 0.2 0.4\r\n\n", AnnotationFormat::yolo_detection, Yolo());
  const auto& object = index.images[0].objects[0];
  EXPECT_EQ(object.category, 1U);
  EXPECT_EQ(index.categories[1].source_id, 91);
  ASSERT_TRUE(object.box);
  EXPECT_DOUBLE_EQ(object.box->x_min, 40);
  EXPECT_DOUBLE_EQ(object.box->x_max, 60);
  EXPECT_DOUBLE_EQ(object.box->y_min, 15);
  EXPECT_DOUBLE_EQ(object.box->y_max, 35);
  EXPECT_TRUE(parse_annotations("", AnnotationFormat::yolo_detection, Yolo())
                  .images[0]
                  .objects.empty());
}

TEST(ImageAnnotationTest, YoloRejectsWrongDialectNonFiniteAndBadClasses) {
  for (const auto* text : {"2 0.5 0.5 1 1", "0 nan 0.5 1 1", "0 0.5 0.5 0 1",
                           "0.0 0.5 0.5 1 1", "0 0.5 0.5 1 1 0.2", "0 0 0 1 1"})
    EXPECT_THROW(
        parse_annotations(text, AnnotationFormat::yolo_detection, Yolo()),
        jyppx::liuding::SerializationError);
  EXPECT_THROW(parse_annotations("", AnnotationFormat::yolo_detection),
               jyppx::liuding::InvalidArgument);
}

TEST(ImageAnnotationTest, YoloSegmentationAndObbRetainDistinctGeometry) {
  const std::string row = "0 .1 .2 .9 .2 .9 .8 .1 .8";
  const auto segment =
      parse_annotations(row, AnnotationFormat::yolo_segmentation, Yolo());
  EXPECT_FALSE(segment.images[0].objects[0].oriented_box);
  EXPECT_EQ(segment.images[0].objects[0].polygons[0].size(), 4U);
  const auto obb = parse_annotations(row, AnnotationFormat::yolo_obb, Yolo());
  EXPECT_TRUE(obb.images[0].objects[0].polygons.empty());
  ASSERT_TRUE(obb.images[0].objects[0].oriented_box);
  EXPECT_DOUBLE_EQ((*obb.images[0].objects[0].oriented_box)[2].x, 90);
  EXPECT_THROW(parse_annotations("0 .1 .2 .9 .8 .9 .2 .1 .8",
                                 AnnotationFormat::yolo_obb, Yolo()),
               jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, YoloPoseShapeAndVisibilityAreExplicit) {
  auto options = Yolo();
  options.keypoint_count = 2;
  const auto index = parse_annotations("0 .5 .5 1 1 .2 .4 1 0 0 0",
                                       AnnotationFormat::yolo_pose, options);
  EXPECT_DOUBLE_EQ(index.images[0].objects[0].keypoints[0].point.x, 20);
  EXPECT_DOUBLE_EQ(index.images[0].objects[0].keypoints[0].point.y, 20);
  EXPECT_EQ(index.images[0].objects[0].keypoints[0].visibility, 1U);
  EXPECT_EQ(index.images[0].objects[0].keypoints[1].visibility, 0U);
  EXPECT_THROW(parse_annotations("0 .5 .5 1 1 .2 .4 3 0 0 0",
                                 AnnotationFormat::yolo_pose, options),
               jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, YoloOfficialBoundsAcceptFieldToleranceAndClamp) {
  auto options = Yolo();
  options.yolo_bounds = YoloBounds::official;
  // Decimal-quantized corner drift the reference loader accepts: the derived
  // corner exceeds the canvas by 1e-5 px at width 100.
  const auto drift = parse_annotations(
      "0 0.7500001 0.5 0.5 0.5", AnnotationFormat::yolo_detection, options);
  ASSERT_TRUE(drift.images[0].objects[0].box);
  EXPECT_DOUBLE_EQ(drift.images[0].objects[0].box->x_min, 50.00001);
  EXPECT_DOUBLE_EQ(drift.images[0].objects[0].box->x_max, 100);
  // The exact field boundaries of the reference gate import and clamp.
  const auto edges = parse_annotations(
      "0 -0.01 0.5 1.01 0.5", AnnotationFormat::yolo_detection, options);
  ASSERT_TRUE(edges.images[0].objects[0].box);
  EXPECT_DOUBLE_EQ(edges.images[0].objects[0].box->x_min, 0);
  EXPECT_DOUBLE_EQ(edges.images[0].objects[0].box->x_max, 49.5);
  // Fields beyond the reference gate and degenerate rows stay malformed,
  // including boxes that clamp to zero area.
  for (const auto* text :
       {"0 1.02 0.5 0.5 0.5", "0 -0.02 0.5 0.5 0.5", "0 0.5 0.5 1.02 0.5",
        "0 0.5 0.5 0 0.5", "0 -0.01 0.5 0.005 0.5"})
    EXPECT_THROW(
        parse_annotations(text, AnnotationFormat::yolo_detection, options),
        jyppx::liuding::SerializationError);
  // The strict default still rejects the same corner drift.
  EXPECT_THROW(parse_annotations("0 0.7500001 0.5 0.5 0.5",
                                 AnnotationFormat::yolo_detection, Yolo()),
               jyppx::liuding::SerializationError);
  // Pose box fields share the policy; in-range keypoints are unchanged.
  options.keypoint_count = 2;
  const auto pose = parse_annotations("0 0.7500001 0.5 0.5 0.5 .2 .4 1 .3 .5 1",
                                      AnnotationFormat::yolo_pose, options);
  EXPECT_DOUBLE_EQ(pose.images[0].objects[0].box->x_max, 100);
  EXPECT_DOUBLE_EQ(pose.images[0].objects[0].keypoints[0].point.x, 20);
}

TEST(ImageAnnotationTest, RoundedDetectionBoundsOnlyClipDecimalEdgeDrift) {
  const auto format = AnnotationFormat::yolo_detection;
  auto options = Yolo();
  options.yolo_bounds = YoloBounds::rounded_detection;
  const auto index = parse_annotations(
      "0 .25 .750001 .500001 .499999\n0 .750001 .25 .499999 .500001", format,
      options);
  const auto& lower = *index.images[0].objects[0].box;
  const auto& upper = *index.images[0].objects[1].box;
  EXPECT_DOUBLE_EQ(lower.x_min, 0);
  EXPECT_DOUBLE_EQ(lower.y_max, options.height);
  EXPECT_DOUBLE_EQ(upper.x_max, options.width);
  EXPECT_DOUBLE_EQ(upper.y_min, 0);
  EXPECT_NEAR(lower.x_max, 50.00005, 1e-12);
  for (const auto* invalid :
       {"0 .25 .5 .500002 .1", "0 .75 .5 .500002 .1", "0 .5 .25 .1 .500002",
        "0 .5 .75 .1 .500002", "0 -.0000001 .5 .1 .1", "0 .5 .5 0 .1"}) {
    EXPECT_THROW(parse_annotations(invalid, format, options),
                 jyppx::liuding::SerializationError);
  }
  EXPECT_THROW(parse_annotations("", AnnotationFormat::yolo_pose, options),
               jyppx::liuding::InvalidArgument);
  options.yolo_bounds = static_cast<YoloBounds>(255);
  EXPECT_THROW(parse_annotations("", format, options),
               jyppx::liuding::InvalidArgument);
}

const char* kVoc =
    R"(<annotation><filename>img.jpg</filename><size><width>20</width>
  <height>10</height></size><object><name>cat</name><difficult>1</difficult>
  <truncated>1</truncated><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>20</xmax>
  <ymax>10</ymax></bndbox></object></annotation>)";

TEST(ImageAnnotationTest, VocMakesInclusiveCoordinatesAndDifficultExplicit) {
  const auto index = parse_annotations(kVoc, AnnotationFormat::voc);
  EXPECT_EQ(index.categories[0].name, "cat");
  const auto& object = index.images[0].objects[0];
  ASSERT_TRUE(object.box);
  EXPECT_DOUBLE_EQ(object.box->x_min, 0);
  EXPECT_DOUBLE_EQ(object.box->x_max, 20);
  EXPECT_TRUE(object.difficult);
  EXPECT_TRUE(object.truncated);
  auto options = Yolo();
  options.width = 20;
  options.height = 10;
  options.voc_coordinates = VocCoordinates::zero_based_boundary;
  const auto zero = parse_annotations(kVoc, AnnotationFormat::voc, options);
  EXPECT_DOUBLE_EQ(zero.images[0].objects[0].box->x_min, 1);
}

TEST(ImageAnnotationTest, VocRejectsExternalEntitiesAndDuplicateFields) {
  EXPECT_THROW(
      parse_annotations(
          "<!DOCTYPE annotation [<!ENTITY e SYSTEM 'file:///etc/passwd'>]>" +
              std::string(kVoc),
          AnnotationFormat::voc),
      jyppx::liuding::SerializationError);
  EXPECT_THROW(parse_annotations(Replace(kVoc, "<width>20</width>",
                                         "<width>20</width><width>20</width>"),
                                 AnnotationFormat::voc),
               jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, VocJoinsAllTextSegmentsAndRejectsExtraRootElements) {
  const auto bytes =
      Replace(Replace(kVoc, "<name>cat</name>",
                      "<name>ca<!--comment--><![CDATA[t]]></name>"),
              "<xmax>20</xmax>", "<xmax>2<![CDATA[0]]></xmax>");
  const auto index = parse_annotations(bytes, AnnotationFormat::voc);
  EXPECT_EQ(index.categories[0].name, "cat");
  EXPECT_EQ(index.images[0].objects[0].box->x_max, 20);
  EXPECT_THROW(
      parse_annotations(std::string(kVoc) + "<other/>", AnnotationFormat::voc),
      jyppx::liuding::SerializationError);
}

TEST(ImageAnnotationTest, PolygonRejectsDegenerateCrossingAndOverlappingEdges) {
  for (const auto* row : {"0 .1 .1 .2 .2 .3 .3", "0 0 0 1 1 1 0 0 1",
                          "0 0 0 1 0 .5 0 1 1 0 1", "0 0 0 1 0 1 0 0 1"})
    EXPECT_THROW(
        parse_annotations(row, AnnotationFormat::yolo_segmentation, Yolo()),
        jyppx::liuding::SerializationError);
  const auto closed = parse_annotations(
      "0 0 0 1 0 1 1 0 1 0 0", AnnotationFormat::yolo_segmentation, Yolo());
  EXPECT_EQ(closed.images[0].objects[0].polygons[0].size(), 5U);
  auto options = Yolo();
  options.limits.max_geometry_checks = 0;
  EXPECT_THROW(parse_annotations("0 0 0 1 0 1 1 0 1",
                                 AnnotationFormat::yolo_segmentation, options),
               jyppx::liuding::ResourceExhausted);
}

TEST(ImageAnnotationTest, YoloNodeBudgetCountsAllRows) {
  auto options = Yolo();
  options.limits.max_nodes = 9;
  EXPECT_THROW(parse_annotations("0 .5 .5 1 1\n0 .5 .5 1 1",
                                 AnnotationFormat::yolo_detection, options),
               jyppx::liuding::ResourceExhausted);
}

TEST(ImageAnnotationTest, MetadataUsesSharedPointAndXmlNodeBudgets) {
  auto options = Yolo();
  options.categories[0].keypoint_names = {"a", "b"};
  options.categories[1].keypoint_names = {"c", "d"};
  options.limits.max_points = 3;
  EXPECT_THROW(parse_annotations("", AnnotationFormat::yolo_detection, options),
               jyppx::liuding::ResourceExhausted);
  options = {};
  options.limits.max_string_bytes = 16;
  EXPECT_THROW(parse_annotations("<!--" + std::string(17, 'x') + "-->" + kVoc,
                                 AnnotationFormat::voc, options),
               jyppx::liuding::ResourceExhausted);
  options.limits.max_string_bytes = 16384;
  options.limits.max_nodes = 20;
  std::string comments;
  for (int i = 0; i < 21; ++i) comments += "<!--x-->";
  EXPECT_THROW(
      parse_annotations(comments + kVoc, AnnotationFormat::voc, options),
      jyppx::liuding::ResourceExhausted);
}

class AnnotationFileTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static std::atomic<unsigned> counter{0};
    root_ = std::filesystem::temp_directory_path() /
            ("jyppx-annotations-" +
             std::to_string(
                 std::chrono::steady_clock::now().time_since_epoch().count()) +
             "-" + std::to_string(counter.fetch_add(1)));
    ASSERT_TRUE(std::filesystem::create_directory(root_));
  }
  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(root_, error);
  }
  std::filesystem::path Write(const std::filesystem::path& name,
                              const std::string& bytes) {
    const auto path = root_ / name;
    std::ofstream output(path, std::ios::binary);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    output.close();
    EXPECT_TRUE(output.good());
    return path;
  }
  std::filesystem::path root_;
};

TEST_F(AnnotationFileTest, ReadsUnicodeFileAndMatchesMemoryParserDigest) {
  const auto path =
      Write(std::filesystem::path(std::u8string(u8"标注.json")), kCoco);
  const auto result =
      read_annotation_file(path, AnnotationFormat::coco_instances);
  EXPECT_EQ(
      result.source_sha256,
      parse_annotations(kCoco, AnnotationFormat::coco_instances).source_sha256);
  EXPECT_EQ(result.images[0].objects[0].category, 1U);
  const auto yaml = Write("dataset.yaml", "names: [cat, dog]");
  EXPECT_EQ(read_yolo_dataset_yaml_file(yaml).categories.size(), 2U);
  EXPECT_TRUE(read_annotation_file(Write("empty.txt", ""),
                                   AnnotationFormat::yolo_detection, Yolo())
                  .images[0]
                  .objects.empty());
}

TEST_F(AnnotationFileTest, EnforcesByteLimitsAndCancelsBeforeOpening) {
  const auto path = Write("annotations.json", kCoco);
  auto options = Yolo();
  options.limits.max_input_bytes = 8;
  EXPECT_THROW(
      read_annotation_file(path, AnnotationFormat::coco_instances, options),
      jyppx::liuding::ResourceExhausted);
  EXPECT_THROW(read_annotation_file(root_, AnnotationFormat::coco_instances),
               jyppx::liuding::IoError);
  EXPECT_THROW(read_annotation_file(root_ / "missing", AnnotationFormat::voc),
               jyppx::liuding::IoError);
  std::stop_source stop;
  stop.request_stop();
  EXPECT_THROW(read_annotation_file(root_ / "missing", AnnotationFormat::voc,
                                    {}, stop.get_token()),
               jyppx::liuding::Cancelled);
}

TEST(ImageAnnotationTest, LabelMeHandlesRectanglePolygonPointAndGrouping) {
  const auto index = parse_annotations(
      R"({"imagePath":"a.png","imageWidth":20,"imageHeight":10,
    "imageData":null,"shapes":[{"label":"cat","shape_type":"rectangle","points":[[10,8],[2,1]],"group_id":9},
      {"label":"cat","shape_type":"polygon","points":[[0,0],[20,0],[20,10]]},
      {"label":"point","shape_type":"point","points":[[5,5]],"flags":{"ignore":true}}]})",
      AnnotationFormat::labelme);
  ASSERT_EQ(index.images[0].objects.size(), 3U);
  EXPECT_EQ(index.images[0].objects[0].box->x_min, 2);
  EXPECT_EQ(index.images[0].objects[0].group_id, 9);
  EXPECT_EQ(index.images[0].objects[1].polygons[0].size(), 3U);
  EXPECT_EQ(index.images[0].objects[2].keypoints[0].visibility, 2U);
  EXPECT_TRUE(index.images[0].objects[2].ignore);
}

TEST(ImageAnnotationTest,
     LimitsCancellationAndStructuredDiagnosticsApplyToAllReaders) {
  auto options = Yolo();
  options.limits.max_objects = 0;
  EXPECT_THROW(parse_annotations("0 .5 .5 1 1",
                                 AnnotationFormat::yolo_detection, options),
               jyppx::liuding::ResourceExhausted);
  options.limits.max_input_bytes = 1;
  EXPECT_THROW(
      parse_annotations(kCoco, AnnotationFormat::coco_instances, options),
      jyppx::liuding::ResourceExhausted);
  std::stop_source stop;
  stop.request_stop();
  EXPECT_THROW(parse_annotations(kCoco, AnnotationFormat::coco_instances, {},
                                 stop.get_token()),
               jyppx::liuding::Cancelled);
  try {
    parse_annotations("{\"private_label\":1}",
                      AnnotationFormat::coco_instances);
    FAIL();
  } catch (const jyppx::liuding::SerializationError& error) {
    EXPECT_EQ(error.details().component, "data.image.annotations");
    EXPECT_EQ(std::string(error.what()).find("private_label"),
              std::string::npos);
  }
}

TEST(ImageAnnotationTest, IndependentConcurrentCallsKeepOwnedResults) {
  std::vector<std::future<AnnotationIndex>> calls;
  for (int i = 0; i < 16; ++i)
    calls.push_back(std::async(std::launch::async, [] {
      return parse_annotations(kCoco, AnnotationFormat::coco_instances);
    }));
  for (auto& call : calls) {
    const auto result = call.get();
    EXPECT_EQ(result.images[0].objects[0].category, 1U);
    EXPECT_EQ(result.categories[0].name, "猫");
  }
}

TEST(ImageAnnotationTest,
     YoloYamlParsesNamesSplitsAndPoseWithoutExecutingDownloads) {
  const auto spec = parse_yolo_dataset_yaml(R"(path: ../datasets/test
train: [images/train, images/extra]
val: images/val
names: {0: person, 1: 猫}
nc: 2
kpt_shape: [2, 3]
flip_idx: [1, 0]
download: 'never execute this command'
)");
  EXPECT_EQ(spec.root, "../datasets/test");
  EXPECT_EQ(spec.categories[1].name, "猫");
  EXPECT_EQ(spec.train.size(), 2U);
  EXPECT_EQ(spec.validation, (std::vector<std::string>{"images/val"}));
  EXPECT_EQ(spec.keypoint_count, 2U);
  EXPECT_EQ(spec.flip_indices, (std::vector<std::size_t>{1, 0}));
  EXPECT_TRUE(spec.has_download_instruction);
  EXPECT_EQ(spec.source_sha256.size(), 64U);
}

TEST(ImageAnnotationTest,
     YoloYamlRejectsAliasesTagsDuplicatesAndSparseClassIndices) {
  for (const auto* text :
       {"names: &x [cat]\ntrain: *x", "names: !!python/object cat",
        "names: [cat]\nnames: [dog]", "names: {1: cat}",
        "names: [cat]\n---\nnames: [dog]", "names: [cat]\nnc: 2",
        "names: [cat]\nkpt_shape: [2,3]\nflip_idx: [0,0]"})
    EXPECT_THROW(parse_yolo_dataset_yaml(text),
                 jyppx::liuding::SerializationError);
  EXPECT_EQ(parse_yolo_dataset_yaml("names: [cat, dog]").categories.size(), 2U);
}

TEST(ImageAnnotationTest, XmlDeclarationsAreCountedAndBoundedAsMetadata) {
  const std::string declaration = "<?xml version=\"1.0\"?>";
  const auto result =
      parse_annotations(declaration + kVoc, AnnotationFormat::voc);
  ASSERT_EQ(result.images.size(), 1U);
  EXPECT_EQ(result.images[0].image_path, "img.jpg");
  EXPECT_EQ(result.images[0].objects.size(), 1U);
  AnnotationReadOptions options;
  options.limits.max_string_bytes = 16;
  EXPECT_THROW(parse_annotations("<?xml version=\"1.0\" encoding=\"UTF-8\"?>" +
                                     std::string(kVoc),
                                 AnnotationFormat::voc, options),
               jyppx::liuding::ResourceExhausted);
  options = {};
  options.limits.max_nodes = 1;
  EXPECT_THROW(
      parse_annotations(declaration + kVoc, AnnotationFormat::voc, options),
      jyppx::liuding::ResourceExhausted);
  EXPECT_NO_THROW(parse_annotations(kVoc, AnnotationFormat::voc));
}

TEST(ImageAnnotationTest, PanopticRejectsInvalidOptionsAndSourceBeforePixels) {
  VisionAnnotationRecord record;
  record.image_path = "image.png";
  record.width = record.height = 1;
  record.panoptic_mask_path = "mask.png";
  DecodedMask mask;
  mask.width = mask.height = 1;
  mask.encoding = MaskEncoding::panoptic_rgb;
  mask.void_id = 0;
  mask.ids = torch::zeros({1, 1}, torch::kInt64);
  const auto original = mask.ids.clone();
  for (int variant = 0; variant < 8; ++variant) {
    SCOPED_TRACE(variant);
    auto source = record;
    auto input = mask;
    PanopticBindOptions options;
    switch (variant) {
      case 0:
        options.limits.max_dimension = 0;
        break;
      case 1:
        options.limits.max_pixels = 0;
        break;
      case 2:
        options.max_working_bytes = 0;
        break;
      case 3:
        source.panoptic_mask_path.reset();
        break;
      case 4:
        source.panoptic_mask_path = "";
        break;
      case 5:
        input.encoding = MaskEncoding::class_index;
        break;
      case 6:
        input.void_id.reset();
        break;
      case 7:
        input.ids = input.ids.to(torch::kFloat32);
        break;
    }
    try {
      static_cast<void>(bind_panoptic_mask(source, input, 1, options));
      FAIL() << "accepted an invalid panoptic binding";
    } catch (const jyppx::liuding::InvalidArgument& error) {
      EXPECT_EQ(error.details().component, "data.image.panoptic");
      EXPECT_EQ(error.details().operation, variant < 3 ? "bind.limits"
                                           : variant < 5
                                               ? "bind.source_reference"
                                               : "bind.mask");
    }
    EXPECT_FALSE(source.panoptic_mask_materialized);
    EXPECT_TRUE(source.objects.empty());
    EXPECT_TRUE(torch::equal(mask.ids, original));
  }
  EXPECT_NO_THROW(bind_panoptic_mask(record, mask, 1));
}

TEST(ImageAnnotationTest, YoloNullClassesFailAndNullOptionalSplitsAreEmpty) {
  for (const auto* document :
       {"names: null", "names: [cat, null]", "names: [cat]\nval: [null]"}) {
    SCOPED_TRACE(document);
    EXPECT_THROW(parse_yolo_dataset_yaml(document),
                 jyppx::liuding::SerializationError);
  }
  const auto optional =
      parse_yolo_dataset_yaml("names: [cat]\ntrain: null\nval: ~\ntest:");
  EXPECT_TRUE(optional.train.empty());
  EXPECT_TRUE(optional.validation.empty());
  EXPECT_TRUE(optional.test.empty());
  EXPECT_EQ(parse_yolo_dataset_yaml("names: [cat]\ntrain: images/train")
                .categories.front()
                .name,
            "cat");
}

}  // namespace
