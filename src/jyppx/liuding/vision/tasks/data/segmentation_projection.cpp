// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "segmentation_projection.hpp"

#ifdef JYPPX_VISION_WITH_OPENCV
#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#endif

namespace jyppx::liuding::vision::tasks::detail {
TaskTargets project_opencv_overlap_targets(const data::image::ImageBatch& batch,
                                           Tensor boxes,
                                           const YoloTaskOptions& task,
                                           const YoloDataOptions& data) {
#ifndef JYPPX_VISION_WITH_OPENCV
  static_cast<void>(batch);
  static_cast<void>(boxes);
  static_cast<void>(task);
  static_cast<void>(data);
  throw NotImplemented("OpenCV segmentation projection was not built");
#else
  using I = std::int64_t;
  const I n = batch.images.size(0), h = batch.images.size(2),
          w = batch.images.size(3), rows = boxes.size(0);
  const I mh = h / task.segmentation_mask_ratio,
          mw = w / task.segmentation_mask_ratio, cap = task.max_mask_elements;
  if (h < 1 || w < 1 || mh < 1 || mw < 1 || cap < 1)
    throw InvalidArgument("Segmentation projection requires a nonempty grid");
  const auto bound = [cap](std::initializer_list<I> dimensions) {
    I count = 1;
    for (const I dimension : dimensions) {
      if (dimension < 0 || (dimension && count > cap / dimension))
        throw ResourceExhausted(
            "Segmentation projection element bound exceeded");
      count *= dimension;
    }
  };
  if (h > (std::numeric_limits<int>::max)() ||
      w > (std::numeric_limits<int>::max)() ||
      rows >= (std::numeric_limits<int>::max)() ||
      mh > (std::numeric_limits<int>::max)() / mw)
    throw ResourceExhausted("Segmentation projection dimension bound exceeded");
  bound({rows, mh, mw});
  bound({n, mh, mw});
  bound({rows});
  if (rows) bound({h, w});
  // Retain one uint8 mask per object, plus one reusable full canvas. No class
  // planes or full-resolution per-object float tensors are allocated.
  auto host = torch::TensorOptions().device(torch::kCPU);
  auto small = torch::empty({rows, mh, mw}, host.dtype(torch::kUInt8));
  auto output = torch::zeros({rows, mh, mw}, host.dtype(torch::kFloat32));
  auto labels = torch::full({n, mh, mw}, -1, host.dtype(torch::kInt64));
  auto order = torch::empty({rows}, host.dtype(torch::kInt64));
  auto* ordered = order.mutable_data_ptr<I>();
  auto* values = output.mutable_data_ptr<float>();
  auto* classes = labels.mutable_data_ptr<I>();
  cv::Mat full;
  if (rows) full = cv::Mat(static_cast<int>(h), static_cast<int>(w), CV_8UC1);
  I source_row = 0, output_row = 0;
  for (I image = 0; image < n; ++image) {
    struct Row {
      I source;
      std::size_t category;
      int area;
    };
    std::vector<Row> selected;
    const auto& annotation = batch.items[image].annotation;
    if (annotation)
      for (const auto& object : annotation->objects) {
        if (object.ignore || (data.exclude_crowd && object.crowd) ||
            (data.exclude_difficult && object.difficult))
          continue;
        if (source_row >= rows || object.rle || object.polygons.size() != 1 ||
            object.polygons[0].size() < 3)
          throw InvalidArgument(
              "OpenCV overlap requires one polygon per object");
        const auto& polygon = object.polygons[0];
        if (polygon.size() > static_cast<std::uint64_t>(cap / 2) ||
            polygon.size() >
                static_cast<std::size_t>((std::numeric_limits<int>::max)()))
          throw ResourceExhausted("Segmentation polygon point bound exceeded");
        std::vector<cv::Point> points;
        points.reserve(polygon.size());
        for (const auto& p : polygon) {
          // Leave a coordinate margin for OpenCV's integer edge arithmetic.
          constexpr double limit = 1 << 24;
          if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
              std::abs(p.x) > limit || std::abs(p.y) > limit)
            throw InvalidArgument(
                "Invalid OpenCV segmentation polygon coordinate");
          points.emplace_back(static_cast<int>(p.x), static_cast<int>(p.y));
        }
        full.setTo(0);
        const cv::Point* contour = points.data();
        const int count = static_cast<int>(points.size());
        cv::fillPoly(full, &contour, &count, 1, cv::Scalar(1), cv::LINE_8);
        cv::Mat mask(static_cast<int>(mh), static_cast<int>(mw), CV_8UC1,
                     small[source_row].mutable_data_ptr<std::uint8_t>());
        cv::resize(full, mask, {static_cast<int>(mw), static_cast<int>(mh)}, 0,
                   0, cv::INTER_LINEAR);
        selected.push_back(
            {source_row++, object.category, cv::countNonZero(mask)});
      }
    // Stable ties are part of this policy, independent of an external array
    // library's version-specific default sorting algorithm.
    std::stable_sort(
        selected.begin(), selected.end(),
        [](const Row& a, const Row& b) { return a.area > b.area; });
    bound({mh, mw});
    std::vector<I> owner(static_cast<std::size_t>(mh * mw), -1);
    for (std::size_t local = 0; local < selected.size(); ++local) {
      const auto& row = selected[local];
      const auto* mask = small[row.source].const_data_ptr<std::uint8_t>();
      for (I pixel = 0; pixel < mh * mw; ++pixel)
        if (mask[pixel]) owner[pixel] = static_cast<I>(local);
      ordered[output_row + local] = row.source;
    }
    for (I pixel = 0; pixel < mh * mw; ++pixel) {
      const I local = owner[pixel];
      if (local < 0) continue;
      values[(output_row + local) * mh * mw + pixel] = 1;
      classes[image * mh * mw + pixel] =
          static_cast<I>(selected[local].category);
    }
    output_row += static_cast<I>(selected.size());
  }
  if (source_row != rows || output_row != rows)
    throw InvalidArgument(
        "Segmentation mask projection lost target row identity");
  const auto device = batch.images.device();
  TaskTargets result;
  result.boxes = boxes.index_select(0, order.to(device));
  result.masks = output.to(device);
  result.semantic_labels = labels.to(device);
  result.keypoints = result.oriented_boxes = torch::empty({0}, boxes.options());
  return result;
#endif
}
}  // namespace jyppx::liuding::vision::tasks::detail
