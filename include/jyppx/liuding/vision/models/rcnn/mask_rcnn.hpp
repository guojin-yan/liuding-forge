// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_RCNN_MASK_RCNN_HPP
#define JYPPX_LIUDING_VISION_MODELS_RCNN_MASK_RCNN_HPP
/** @file mask_rcnn.hpp @brief Native two-stage instance segmentation. */
#include <jyppx/liuding/vision/models/rcnn/faster_rcnn.hpp>

namespace jyppx::liuding::models::rcnn {
/** @brief Randomly initialized native R50-FPN detector plus class-specific mask
 * head. Classes exclude background. Budgets limit individual tensors, not
 * total process memory or backend workspaces. No weights or preprocessing are
 * implicit; this profile retains the existing native Faster R-CNN semantics.
 */
struct MaskRcnnOptions {
  FasterRcnnOptions detector;
  std::int64_t mask_channels = 256;
  std::int64_t max_mask_rois = 4096;
  std::int64_t max_mask_elements = 67108864;
};
/** @brief Fixed 16-tensor raw contract.
 * Order: the nine FasterRcnnOutput tensors, mask_logits [P,C+1,28,28],
 * mask_rois [P,5], matched_target_indices [P] int64, then four NCHW FPN maps.
 * In training, P contains sampled positive ROIs and target indices reference
 * original target rows (including interleaved images and duplicate boxes).
 * In evaluation with targets, mask ROIs are deterministically matched positive
 * proposals for validation loss. Inference without targets has P=0; callers
 * decode boxes first and invoke forward_masks() on final regressed boxes.
 * FPN maps share this forward's graph; retaining raw output retains
 * activations.
 */
struct MaskRcnnOutput {
  FasterRcnnOutput detector;
  Tensor mask_logits, mask_rois, matched_target_indices;
  std::vector<Tensor> features;
  std::vector<Tensor> tensors() const;
};
/** @brief Owns one backbone/FPN/RPN/box head and a four-convolution mask head.
 * Images are normalized floating NCHW, padded to multiples of 32. No repeated
 * backbone pass, detached feature cache, Python runtime or network access.
 * Mode/device/state access requires caller synchronization, as for LibTorch.
 */
class MaskRcnnImpl final : public torch::nn::Module {
 public:
  explicit MaskRcnnImpl(const MaskRcnnOptions& options = {});
  ~MaskRcnnImpl() override;
  MaskRcnnOutput forward(const Tensor& images, const Tensor& targets = {},
                         const Tensor& image_sizes = {});
  /** @brief Class-specific logits for final boxes, using this forward's FPN.
   * features must be the four same-device maps returned by forward(); rois is
   * [P,5] batch/xyxy in canvas pixels. ROI coordinates are detached. Each
   * intermediate respects max_mask_elements; P respects max_mask_rois.
   * Empty ROIs preserve gradients to features and all mask-head parameters.
   */
  Tensor forward_masks(const std::vector<Tensor>& features, const Tensor& rois);
  const MaskRcnnOptions& options() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(MaskRcnn);
/** @brief Adapts the owning module; inputs are images, boxes [T,6], image_sizes
 * [B,2]. Empty boxes are valid negatives/inference inputs. */
nn::ModelAdapter adapt(MaskRcnn model);
nn::ModelAdapter create_mask_rcnn_resnet50_fpn(
    const MaskRcnnOptions& options = {});
}  // namespace jyppx::liuding::models::rcnn
#endif  // JYPPX_LIUDING_VISION_MODELS_RCNN_MASK_RCNN_HPP
