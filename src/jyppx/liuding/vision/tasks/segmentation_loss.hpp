// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_SEGMENTATION_LOSS_HPP
#define JYPPX_LIUDING_VISION_TASKS_SEGMENTATION_LOSS_HPP

#include <jyppx/liuding/vision/tasks/task.hpp>

namespace jyppx::liuding::vision::tasks::detail {
// Validates independent mask/class-map supervision and bounds every expanded
// image tensor before allocating it. No persistent or cross-batch workspace.
std::array<Tensor, 2> positive_area_segmentation_loss(
    const Tensor& raw, const Tensor& prototypes, const Tensor& semantic,
    const TaskTargets& targets, const YoloAssignment& assignment,
    std::array<std::int64_t, 2> image_size, const YoloTaskOptions& options,
    bool detach_auxiliary);
}  // namespace jyppx::liuding::vision::tasks::detail
#endif  // JYPPX_LIUDING_VISION_TASKS_SEGMENTATION_LOSS_HPP
