// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_DATA_SEGMENTATION_PROJECTION_HPP
#define JYPPX_LIUDING_VISION_TASKS_DATA_SEGMENTATION_PROJECTION_HPP

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/tasks/data/targets.hpp>

namespace jyppx::liuding::vision::tasks::detail {
inline void check_segmentation_projection(const YoloTaskOptions& o) {
  if ((o.segmentation_targets != SegmentationTargetProjection::canonical &&
       o.segmentation_targets !=
           SegmentationTargetProjection::opencv_overlap) ||
      o.segmentation_mask_ratio < 1 || o.segmentation_mask_ratio > 64 ||
      (o.segmentation_targets == SegmentationTargetProjection::canonical &&
       o.segmentation_mask_ratio != 4) ||
      (o.segmentation_targets == SegmentationTargetProjection::opencv_overlap &&
       (o.task != TaskKind::instance_segment || !o.generation26 ||
        o.segmentation_loss !=
            SegmentationLossProfile::positive_area_bce_dice)))
    throw InvalidArgument("Inapplicable segmentation target projection");
}
TaskTargets project_opencv_overlap_targets(const data::image::ImageBatch& batch,
                                           Tensor boxes,
                                           const YoloTaskOptions& task,
                                           const YoloDataOptions& data);
}  // namespace jyppx::liuding::vision::tasks::detail
#endif  // JYPPX_LIUDING_VISION_TASKS_DATA_SEGMENTATION_PROJECTION_HPP
