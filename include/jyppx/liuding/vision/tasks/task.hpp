// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
#ifndef JYPPX_LIUDING_VISION_TASKS_TASK_HPP
#define JYPPX_LIUDING_VISION_TASKS_TASK_HPP
/** @file task.hpp @brief Fixed task targets, native criteria and Trainer
 * bindings. */
#include <jyppx/liuding/vision/tasks/yolo_detection.hpp>

#include <functional>
#include <map>
#include <span>
#include <string>
#include <vector>
namespace jyppx::liuding::vision::tasks {
/** @brief Task identity is independent of model packages. */
enum class TaskKind {
  detect = 0,
  classify = 1,
  instance_segment = 2,
  pose = 3,
  obb = 4,
  classify_multilabel = 5,
  semantic_segment = 6,
  depth = 7,
  pretrain_simmim = 8,
  reid = 9
};
/** @brief Stable serialized task names, independent of enum ordinals. */
std::string_view task_name(TaskKind task);
/** @brief Parses an exact stable name and rejects unknown values. */
TaskKind parse_task(std::string_view name);
/** @brief Tasks whose output is a dense field, rather than object rows. */
bool is_dense_task(TaskKind task) noexcept;
/** @brief Explicit segmentation objective; never inferred from weights. */
enum class SegmentationLossProfile {
  score_weighted = 0,  ///< Score weighting and pixel-count crop normalization.
  positive_area_bce_dice =
      1  ///< YOLO26 positive/box-area mask mean and BCE+Dice.
};
/** @brief Mask rasterization and overlap policy, independent of the loss. */
enum class SegmentationTargetProjection {
  canonical = 0,      ///< Pixel-center union at full image resolution.
  opencv_overlap = 1  ///< Integer polygon fill, linear shrink, area overlap.
};
/** @brief Rich targets retain one common box-row/object order. */
struct TaskTargets {
  Tensor boxes;  ///< Floating [T,6] batch/class/xyxy canvas pixels.
  Tensor masks;  ///< Optional [T,H,W] bool or floating binary instance masks.
  Tensor keypoints;  ///< Optional [T,K,3] xy/COCO visibility, canvas pixels.
  Tensor oriented_boxes;  ///< Optional [T,5] cx/cy/w/h/angle in radians.
  Tensor
      semantic_labels;  ///< Reference segmentation: int64 [B,H,W], -1 for
                        ///< background, otherwise class ID; same grid as masks.
};
/** @brief Frozen raw-layout, criterion and dual-branch schedule. */
struct YoloTaskOptions {
  TaskKind task = TaskKind::detect;
  YoloDetectionOptions detection;
  bool end_to_end = false;
  bool generation26 = false;
  std::int64_t mask_channels = 32;
  std::int64_t keypoints = 17;
  std::int64_t keypoint_dimensions = 3;
  double mask_gain = 7.5;
  double pose_gain = 12.;
  double visibility_gain = 1.;
  double semantic_gain = 1.;
  double flow_gain = 1.;
  double one_to_many_initial = 1.;  ///< YOLO26 bindings select .8. Generation26
                                    ///< uses complementary one-to-one weight.
  double one_to_many_final = .1;
  std::uint64_t schedule_epochs =
      100;  ///< Generation26 reaches its final gain
            ///< at max(epochs-1,1); others at epochs.
  std::vector<double> keypoint_sigmas;  ///< Empty selects uniform 1/K.
  std::int64_t max_mask_elements = 67108864;
  double angle_gain = 1.;  ///< Generation26 OBB wrapped-angle loss gain.
  std::int64_t one_to_one_topk = 7;  ///< Generation26 secondary assignment.
  bool fixed_branch_gains = false;   ///< Generation26 fixed independent gains.
  double fixed_many_gain = 1., fixed_one_gain = 1.;
  SegmentationLossProfile segmentation_loss =
      SegmentationLossProfile::score_weighted;
  ///< positive_area_bce_dice requires YOLO26 instance segmentation and explicit
  ///< semantic_labels. It uses box_gain for both mask and semantic terms,
  ///< bilinearly resizes prototypes to the mask grid, and limits each expanded
  ///< intermediate to max_mask_elements (not total allocator memory).
  SegmentationTargetProjection segmentation_targets =
      SegmentationTargetProjection::canonical;
  std::int64_t segmentation_mask_ratio = 4;
  ///< opencv_overlap requires positive_area_bce_dice and the OpenCV backend.
  ///< One polygon per object; stable descending mask area, later rows win
  ///< overlap. Ratio [1,64] divides each canvas dimension with floor rounding.
  ///< Canonical ignores no custom ratio: only its default value4 is accepted.
};
/** @brief Scalar differentiable loss and unscaled named observations. */
struct TaskLoss {
  Tensor total;
  std::map<std::string, Tensor> components;
};
/** @brief Optional differentiable YOLO26 pose flow owned by the same model
 * state. */
using PoseLogProbability = std::function<Tensor(const Tensor&)>;
/** @brief Applies exact raw-layout checks and task-specific native criterion.
 * No optimizer, backward, random draws or mode mutations. Epoch selects the
 * declared dual-branch loss schedule. All sensitive arithmetic is float32.
 */
TaskLoss yolo_task_loss(std::span<const Tensor> outputs,
                        const TaskTargets& targets,
                        std::array<std::int64_t, 2> image_size,
                        const YoloTaskOptions& options = {},
                        std::uint64_t epoch = 0,
                        PoseLogProbability pose_flow = {});
/** @brief Hard [B] int64 or soft [B,C] probability cross entropy with
 * smoothing. Class weights, when supplied, are fixed train-only nonnegative [C]
 * weights.
 */
Tensor classification_loss(const Tensor& logits, const Tensor& targets,
                           double label_smoothing = 0,
                           const Tensor& class_weights = {});
/** @brief Binds fixed tuple outputs and a tensor/TaskTargets tuple to Trainer.
 * Target tuple order is boxes,masks,keypoints,oriented_boxes, with an optional
 * fifth semantic_labels tensor for the explicit segmentation objective; absent
 * auxiliary targets are empty tensors. Trainer retains exclusive
 * backward/update ownership.
 */
training::StepFunction make_yolo_task_step(const YoloTaskOptions& options = {},
                                           PoseLogProbability pose_flow = {});
/** @brief Existing classification adapters can use this same native task
 * binding. */
training::StepFunction make_classification_step(
    double label_smoothing = 0, const Tensor& class_weights = {});
}  // namespace jyppx::liuding::vision::tasks
#endif  // JYPPX_LIUDING_VISION_TASKS_TASK_HPP
