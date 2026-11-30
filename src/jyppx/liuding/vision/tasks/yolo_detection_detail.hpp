// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_YOLO_DETECTION_DETAIL_HPP
#define JYPPX_LIUDING_VISION_TASKS_YOLO_DETECTION_DETAIL_HPP

#include <jyppx/liuding/vision/tasks/yolo_detection.hpp>

namespace jyppx::liuding::vision::tasks::detail {
// Call-local owning handles. Rich heads consume the already validated,
// detached assignment; nothing is cached or retained across training steps.
struct YoloDetectionEvaluation {
  YoloDetectionLoss loss;
  YoloAssignment assignment;
};

YoloDetectionEvaluation evaluate_yolo_detection(
    const Tensor& raw, const Tensor& targets,
    std::array<std::int64_t, 2> image_size, const YoloDetectionOptions& options,
    bool contiguous_scores = false);
}  // namespace jyppx::liuding::vision::tasks::detail

#endif  // JYPPX_LIUDING_VISION_TASKS_YOLO_DETECTION_DETAIL_HPP
