// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "segmentation_loss.hpp"

#include <jyppx/liuding/foundation/error.hpp>

#include <ATen/autocast_mode.h>

namespace jyppx::liuding::vision::tasks::detail {
namespace {
using I = std::int64_t;
void Bound(std::initializer_list<I> dimensions, I maximum) {
  I elements = 1;
  for (const I dimension : dimensions) {
    if (dimension < 0 || (dimension && elements > maximum / dimension))
      throw ResourceExhausted(
          "Segmentation intermediate element bound exceeded");
    elements *= dimension;
  }
}
Tensor Bce(const Tensor& logits, const Tensor& target) {
  return torch::nn::functional::binary_cross_entropy_with_logits(
      logits, target,
      torch::nn::functional::BinaryCrossEntropyWithLogitsFuncOptions()
          .reduction(torch::kNone));
}
}  // namespace

std::array<Tensor, 2> positive_area_segmentation_loss(
    const Tensor& raw, const Tensor& prototypes, const Tensor& semantic,
    const TaskTargets& t, const YoloAssignment& assignment,
    std::array<I, 2> size, const YoloTaskOptions& o, bool detach_auxiliary) {
  const c10::impl::ExcludeDispatchKeyGuard full_precision(
      at::autocast::get_autocast_dispatch_key_from_device_type(
          raw.device().type()));
  const I batch = raw.size(0), channels = o.mask_channels;
  if (!prototypes.defined() || prototypes.dim() != 4 ||
      !prototypes.is_floating_point() || prototypes.device() != raw.device() ||
      prototypes.size(0) != batch || prototypes.size(1) != channels ||
      prototypes.size(2) < 1 || prototypes.size(3) < 1 || !semantic.defined() ||
      semantic.dim() != 4 || !semantic.is_floating_point() ||
      semantic.device() != raw.device() || semantic.size(0) != batch ||
      semantic.size(1) != o.detection.num_classes || semantic.size(2) < 1 ||
      semantic.size(3) < 1 || !t.masks.defined() || t.masks.dim() != 3 ||
      (t.masks.scalar_type() != torch::kBool && !t.masks.is_floating_point()) ||
      t.masks.device() != raw.device() || t.masks.size(0) != t.boxes.size(0) ||
      t.masks.size(1) < 1 || t.masks.size(2) < 1 ||
      !t.semantic_labels.defined() || t.semantic_labels.dim() != 3 ||
      t.semantic_labels.scalar_type() != torch::kInt64 ||
      t.semantic_labels.device() != raw.device() ||
      t.semantic_labels.sizes() !=
          torch::IntArrayRef({batch, t.masks.size(1), t.masks.size(2)}))
    throw InvalidArgument(
        "Positive-area segmentation requires prototypes, binary row masks and "
        "explicit int64 class maps");
  const I h = t.masks.size(1), w = t.masks.size(2);
  const I cap = o.max_mask_elements;
  Bound({batch, channels, prototypes.size(2), prototypes.size(3)}, cap);
  Bound({t.masks.size(0), h, w}, cap);
  Bound({batch, channels, h, w}, cap);
  Bound({batch, o.detection.num_classes, semantic.size(2), semantic.size(3)},
        cap);
  Bound({batch, h, w}, cap);
  Bound({batch, channels, raw.size(2)}, cap);
  if (!torch::isfinite(prototypes).all().item<bool>() ||
      !torch::isfinite(semantic).all().item<bool>() ||
      !torch::isfinite(t.masks).all().item<bool>() ||
      !((t.masks == 0) | (t.masks == 1)).all().item<bool>() ||
      !((t.semantic_labels >= -1) &
        (t.semantic_labels < o.detection.num_classes))
           .all()
           .item<bool>())
    throw InvalidArgument(
        "Segmentation supervision or auxiliary prediction is invalid");
  auto proto =
      (detach_auxiliary ? prototypes.detach() : prototypes).to(torch::kFloat32);
  auto sem =
      (detach_auxiliary ? semantic.detach() : semantic).to(torch::kFloat32);
  const I base = o.detection.reg_max * 4 + o.detection.num_classes;
  auto coefficients = raw.slice(1, base, base + channels).to(torch::kFloat32);
  auto mask_loss = (proto * 0).sum() + (coefficients * 0).sum();
  const auto count = assignment.foreground.sum();
  if (count.item<I>() == 0) return {mask_loss, (sem * 0).sum()};
  Bound({batch, raw.size(2), 4}, cap);
  // Check all per-image positive expansions before interpolation or logits.
  std::vector<Tensor> anchors;
  for (I image = 0; image < batch; ++image) {
    anchors.push_back(assignment.foreground[image].nonzero().flatten());
    Bound({anchors.back().numel(), h, w}, cap);
    Bound({anchors.back().numel(), channels}, cap);
  }
  if (proto.size(2) != h || proto.size(3) != w)
    proto = torch::nn::functional::interpolate(
        proto, torch::nn::functional::InterpolateFuncOptions()
                   .size(std::vector<I>{h, w})
                   .mode(torch::kBilinear)
                   .align_corners(false));
  const auto canvas = torch::tensor(
      std::vector<float>{
          static_cast<float>(size[1]), static_cast<float>(size[0]),
          static_cast<float>(size[1]), static_cast<float>(size[0])},
      proto.options());
  const auto extent = torch::tensor(
      std::vector<float>{static_cast<float>(w), static_cast<float>(h),
                         static_cast<float>(w), static_cast<float>(h)},
      proto.options());
  const auto normalized = assignment.boxes / canvas;
  const auto sides = normalized.slice(2, 2, 4) - normalized.slice(2, 0, 2);
  const auto areas = sides.prod(2);
  const auto crop = normalized * extent;
  const auto xs = torch::arange(w, proto.options()).view({1, 1, w});
  const auto ys = torch::arange(h, proto.options()).view({1, h, 1});
  for (I image = 0; image < batch; ++image) {
    const auto& ids = anchors[image];
    if (ids.numel() == 0) continue;
    const auto rows = assignment.target_indices[image].index_select(0, ids);
    const auto weights =
        coefficients[image].transpose(0, 1).index_select(0, ids);
    const auto logits = torch::einsum("im,mhw->ihw", {weights, proto[image]});
    const auto target = t.masks.index_select(0, rows).to(torch::kFloat32);
    const auto bounds = crop[image].index_select(0, ids);
    const auto area = areas[image].index_select(0, ids);
    if (!(area > 0).all().item<bool>())
      throw InvalidArgument("Segmentation box area collapses in float32");
    const auto inside = (xs >= bounds.select(1, 0).view({-1, 1, 1})) &
                        (xs < bounds.select(1, 2).view({-1, 1, 1})) &
                        (ys >= bounds.select(1, 1).view({-1, 1, 1})) &
                        (ys < bounds.select(1, 3).view({-1, 1, 1}));
    mask_loss =
        mask_loss + ((Bce(logits, target) * inside).mean({1, 2}) / area).sum();
  }
  auto labels = t.semantic_labels.unsqueeze(1);
  // Nearest sampling commutes with the class expansion. Resize the single
  // class map first to avoid allocating C full-resolution mask planes.
  if (h != sem.size(2) || w != sem.size(3))
    labels = torch::nn::functional::interpolate(
                 labels.to(torch::kFloat32),
                 torch::nn::functional::InterpolateFuncOptions()
                     .size(std::vector<I>{sem.size(2), sem.size(3)})
                     .mode(torch::kNearest))
                 .to(torch::kInt64);
  auto supervision = torch::zeros_like(sem);
  supervision.scatter_(1, labels.clamp_min(0),
                       (labels >= 0).to(torch::kFloat32));
  const auto probability = sem.sigmoid();
  const auto intersection = (probability * supervision).sum({2, 3});
  const auto denominator = probability.sum({2, 3}) + supervision.sum({2, 3});
  const auto dice =
      (1 - (2 * intersection + 1) / (denominator + 1)).mean(1).mean();
  // A mean-reduction BCE also preserves its backward's divide-after-scale
  // rounding; reducing unreduced BCE outside the operator differs in FP32.
  const auto semantic_bce =
      torch::nn::functional::binary_cross_entropy_with_logits(sem, supervision);
  return {mask_loss / count, semantic_bce * .5 + dice * .5};
}
}  // namespace jyppx::liuding::vision::tasks::detail
