// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_MASK_RCNN_HPP
#define JYPPX_LIUDING_VISION_TASKS_MASK_RCNN_HPP
/** @file mask_rcnn.hpp @brief Complete native Mask R-CNN objective and decode.
 */
#include <jyppx/liuding/vision/tasks/faster_rcnn.hpp>
#include <jyppx/liuding/vision/tasks/results.hpp>

namespace jyppx::liuding::vision::tasks {
struct MaskRcnnTaskOptions {
  FasterRcnnTaskOptions detector;
  std::int64_t max_mask_elements = 67108864;
  std::int64_t max_mask_samples = 67108864;
};
/** @brief Adaptive, unaligned ROIAlign projection of binary [T,H,W] targets
 * onto [P,28,28]. rois=[P,5] batch/xyxy; indices=[P] int64 refer to original
 * target rows. Targets/coordinates are detached; host projection uses FP32
 * bilinear arithmetic and returns on rois.device(). Each sample/output budget
 * is checked before allocation/work; invalid or nonbinary targets fail.
 */
Tensor project_mask_rcnn_targets(const Tensor& masks, const Tensor& rois,
                                 const Tensor& indices,
                                 const MaskRcnnTaskOptions& options = {});
/** @brief Four detector terms plus class-selected mean mask BCE. Empty
 * positives produce a differentiable zero; target row identity is validated.
 * Raw input uses MaskRcnnOutput's fixed16 layout. Training uses the detector's
 * sampled ROIs; validation uses unsampled proposal matching without RNG draws.
 */
TaskLoss mask_rcnn_loss(std::span<const Tensor> outputs,
                        const TaskTargets& targets,
                        const MaskRcnnTaskOptions& options = {},
                        bool training = true);
/** @brief Native Trainer binding for images/boxes/image_sizes invocation and
 * the common boxes,masks,keypoints,oriented_boxes target tuple. */
training::StepFunction make_mask_rcnn_step(
    const MaskRcnnTaskOptions& options = {});
/** @brief Pastes [N,1,28,28] probabilities at regressed [N,4] xyxy boxes using
 * one-pixel padding, expanded integer boxes and bilinear resize. Returns owning
 * bool CPU [N,H,W]. Work and output are bounded by max_mask_elements.
 */
Tensor paste_mask_rcnn_masks(const Tensor& probabilities, const Tensor& boxes,
                             std::array<std::int64_t, 2> image_size,
                             const ResultOptions& options = {});
}  // namespace jyppx::liuding::vision::tasks
#endif  // JYPPX_LIUDING_VISION_TASKS_MASK_RCNN_HPP
