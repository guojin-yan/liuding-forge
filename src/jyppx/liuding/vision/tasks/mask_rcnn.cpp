// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/tasks/mask_rcnn.hpp>

#include <torch/nn/functional/loss.h>
#include <torch/nn/functional/padding.h>
#include <torch/nn/functional/upsampling.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace jyppx::liuding::vision::tasks {
namespace {
using I = std::int64_t;
constexpr I kMaskSide = 28;
void Validate(const MaskRcnnTaskOptions& o) {
  if (o.max_mask_elements < 1 || o.max_mask_elements > (I{1} << 30) ||
      o.max_mask_samples < 1 || o.max_mask_samples > (I{1} << 30))
    throw InvalidArgument("Invalid Mask R-CNN projection budgets");
}
float Bilinear(const float* data, I h, I w, float y, float x) {
  if (y < -1 || y > h || x < -1 || x > w) return 0;
  y = (std::max)(y, 0.f);
  x = (std::max)(x, 0.f);
  I yl = static_cast<I>(y), xl = static_cast<I>(x);
  I yh = yl + 1, xh = xl + 1;
  if (yl >= h - 1) {
    yl = yh = h - 1;
    y = static_cast<float>(yl);
  }
  if (xl >= w - 1) {
    xl = xh = w - 1;
    x = static_cast<float>(xl);
  }
  const float ly = y - yl, lx = x - xl, hy = 1 - ly, hx = 1 - lx;
  return hy * hx * data[yl * w + xl] + hy * lx * data[yl * w + xh] +
         ly * hx * data[yh * w + xl] + ly * lx * data[yh * w + xh];
}
}  // namespace
Tensor project_mask_rcnn_targets(const Tensor& masks, const Tensor& rois,
                                 const Tensor& indices,
                                 const MaskRcnnTaskOptions& o) {
  Validate(o);
  torch::NoGradGuard guard;
  if (!masks.defined() || masks.dim() != 3 || masks.size(1) < 1 ||
      masks.size(2) < 1 ||
      (!masks.is_floating_point() && masks.scalar_type() != torch::kBool) ||
      !rois.defined() || rois.dim() != 2 || rois.size(1) != 5 ||
      !rois.is_floating_point() || !indices.defined() || indices.dim() != 1 ||
      indices.scalar_type() != torch::kInt64 ||
      indices.size(0) != rois.size(0) || masks.device() != rois.device() ||
      indices.device() != rois.device())
    throw InvalidArgument(
        "Mask projection requires binary [T,H,W], [P,5] ROIs and int64 [P] "
        "indices");
  if (masks.numel() > o.max_mask_elements ||
      rois.size(0) > o.max_mask_elements / kMaskSide / kMaskSide)
    throw ResourceExhausted("Mask R-CNN target/output element bound exceeded");
  if (!torch::isfinite(rois).all().item<bool>() ||
      !((masks == 0) | (masks == 1)).all().item<bool>())
    throw InvalidArgument("Mask R-CNN targets must be binary and ROIs finite");
  auto host_masks =
      masks.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  auto host_rois = rois.detach().to(torch::kCPU, torch::kFloat32).contiguous();
  auto host_indices = indices.to(torch::kCPU).contiguous();
  const auto r = host_rois.accessor<float, 2>();
  const auto ids = host_indices.accessor<I, 1>();
  const I h = masks.size(1), w = masks.size(2), count = rois.size(0);
  std::vector<std::pair<I, I>> grids;
  I samples = 0;
  for (I n = 0; n < count; ++n) {
    if (ids[n] < 0 || ids[n] >= masks.size(0) || r[n][0] < 0 ||
        r[n][0] != std::floor(r[n][0]) || r[n][3] < r[n][1] ||
        r[n][4] < r[n][2])
      throw InvalidArgument("Invalid mask ROI identity or extent");
    const double gh =
        std::ceil((std::max)(double(r[n][4]) - r[n][2], 1.) / kMaskSide);
    const double gw =
        std::ceil((std::max)(double(r[n][3]) - r[n][1], 1.) / kMaskSide);
    if (gh > o.max_mask_samples || gw > o.max_mask_samples ||
        gh > o.max_mask_samples / kMaskSide / kMaskSide / gw ||
        samples > o.max_mask_samples - kMaskSide * kMaskSide *
                                           static_cast<I>(gh) *
                                           static_cast<I>(gw))
      throw ResourceExhausted("Mask R-CNN adaptive sampling bound exceeded");
    grids.emplace_back(static_cast<I>(gh), static_cast<I>(gw));
    samples += kMaskSide * kMaskSide * grids.back().first * grids.back().second;
  }
  auto output = torch::empty({count, kMaskSide, kMaskSide}, torch::kFloat32);
  auto out = output.accessor<float, 3>();
  for (I n = 0; n < count; ++n) {
    const auto [gh, gw] = grids[n];
    const float bh = (std::max)(r[n][4] - r[n][2], 1.f) / kMaskSide;
    const float bw = (std::max)(r[n][3] - r[n][1], 1.f) / kMaskSide;
    const auto* input = host_masks.data_ptr<float>() + ids[n] * h * w;
    for (I py = 0; py < kMaskSide; ++py)
      for (I px = 0; px < kMaskSide; ++px) {
        float sum = 0;
        for (I iy = 0; iy < gh; ++iy)
          for (I ix = 0; ix < gw; ++ix) {
            const float y = r[n][2] + py * bh + (iy + .5f) * bh / gh;
            const float x = r[n][1] + px * bw + (ix + .5f) * bw / gw;
            sum += Bilinear(input, h, w, y, x);
          }
        out[n][py][px] = sum / static_cast<float>(gh * gw);
      }
  }
  return output.to(rois.device());
}
TaskLoss mask_rcnn_loss(std::span<const Tensor> x, const TaskTargets& t,
                        const MaskRcnnTaskOptions& o, bool training) {
  Validate(o);
  if (x.size() != 16 || !t.boxes.defined() || !t.masks.defined() ||
      t.boxes.dim() != 2 || t.boxes.size(1) != 6 || t.masks.dim() != 3 ||
      t.masks.size(0) != t.boxes.size(0))
    throw InvalidArgument(
        "Mask R-CNN requires 16 raw tensors and object-aligned masks");
  const auto& logits = x[9];
  const auto& rois = x[10];
  const auto& ids = x[11];
  if (logits.dim() != 4 || logits.size(1) != o.detector.num_classes + 1 ||
      logits.size(2) != kMaskSide || logits.size(3) != kMaskSide ||
      rois.dim() != 2 || rois.size(1) != 5 || rois.size(0) != logits.size(0) ||
      logits.device() != rois.device() || logits.device() != t.boxes.device())
    throw InvalidArgument("Invalid Mask R-CNN logits/ROI contract");
  auto expected = project_mask_rcnn_targets(t.masks, rois, ids, o);
  if (ids.numel()) {
    auto targets = t.boxes.index_select(0, ids);
    if (!(targets.select(1, 0) == rois.select(1, 0)).all().item<bool>())
      throw InvalidArgument(
          "Mask R-CNN matched target belongs to another image");
  }
  auto result = faster_rcnn_loss(x.first(9), t.boxes, o.detector, training);
  auto mask = logits.to(torch::kFloat32).sum() * 0;
  if (ids.numel()) {
    const auto labels =
        t.boxes.index_select(0, ids).select(1, 1).to(torch::kInt64) + 1;
    auto rows = torch::arange(ids.size(0), ids.options());
    mask = torch::nn::functional::binary_cross_entropy_with_logits(
        logits.index({rows, labels}).to(torch::kFloat32), expected);
  }
  result.total = result.total + mask;
  result.components.emplace("roi.mask", mask);
  return result;
}
training::StepFunction make_mask_rcnn_step(const MaskRcnnTaskOptions& o) {
  Validate(o);
  return [o](const training::StepInput& input) {
    if (input.invocation.positional.size() != 3 || !input.target ||
        !input.target->isTuple() ||
        input.target->toTupleRef().elements().size() < 2)
      throw InvalidArgument(
          "Mask R-CNN step requires images/boxes/sizes and rich target tuple");
    const auto& targets = input.target->toTupleRef().elements();
    const auto images = input.invocation.positional[0].toTensor();
    const auto masks = targets[1].toTensor();
    if (images.dim() != 4 || masks.dim() != 3 ||
        masks.size(1) != images.size(2) || masks.size(2) != images.size(3))
      throw InvalidArgument(
          "Mask R-CNN target masks must match the image canvas");
    auto prediction = input.model.invoke(input.invocation);
    if (!prediction.value.isTuple())
      throw InvalidArgument("Invalid Mask R-CNN raw tuple");
    std::vector<Tensor> raw;
    for (const auto& v : prediction.value.toTupleRef().elements())
      raw.push_back(v.toTensor());
    if (!torch::equal(targets[0].toTensor(),
                      input.invocation.positional[1].toTensor()))
      throw InvalidArgument(
          "Mask R-CNN invocation and rich target row order differ");
    auto loss =
        mask_rcnn_loss(raw, {.boxes = targets[0].toTensor(), .masks = masks}, o,
                       input.context.phase == training::StepPhase::training);
    training::StepOutput result;
    result.loss = loss.total;
    result.prediction = std::move(prediction);
    result.sample_count = static_cast<std::uint64_t>(raw[0].size(0));
    for (const auto& [name, value] : loss.components)
      result.metrics["loss." + name] = value.detach().item<double>();
    return result;
  };
}
Tensor paste_mask_rcnn_masks(const Tensor& probabilities, const Tensor& boxes,
                             std::array<I, 2> size, const ResultOptions& o) {
  torch::NoGradGuard guard;
  if (!probabilities.defined() || probabilities.dim() != 4 ||
      probabilities.size(1) != 1 || probabilities.size(2) != kMaskSide ||
      probabilities.size(3) != kMaskSide ||
      !probabilities.is_floating_point() || !boxes.defined() ||
      boxes.dim() != 2 || boxes.size(1) != 4 ||
      boxes.size(0) != probabilities.size(0) || !boxes.is_floating_point() ||
      size[0] < 1 || size[1] < 1 || o.max_mask_elements < 1 ||
      !std::isfinite(o.mask_threshold) || o.mask_threshold < 0 ||
      o.mask_threshold > 1)
    throw InvalidArgument("Invalid Mask R-CNN paste inputs/options");
  const I n = boxes.size(0), h = size[0], w = size[1];
  if (h > o.max_mask_elements / w || n > o.max_mask_elements / h / w ||
      probabilities.numel() > o.max_mask_elements)
    throw ResourceExhausted("Mask R-CNN pasted output bound exceeded");
  auto b = boxes.to(torch::kCPU, torch::kFloat32).contiguous();
  auto p = probabilities.to(torch::kCPU, torch::kFloat32);
  if (!torch::isfinite(b).all().item<bool>() ||
      !torch::isfinite(p).all().item<bool>() || !(p >= 0).all().item<bool>() ||
      !(p <= 1).all().item<bool>() ||
      !(b.slice(1, 2, 4) >= b.slice(1, 0, 2)).all().item<bool>())
    throw InvalidArgument(
        "Mask R-CNN paste needs finite boxes and probabilities");
  const float scale = float(kMaskSide + 2) / kMaskSide;
  auto center = (b.slice(1, 2, 4) + b.slice(1, 0, 2)) * .5;
  auto half = (b.slice(1, 2, 4) - b.slice(1, 0, 2)) * .5 * scale;
  auto expanded = torch::cat({center - half, center + half}, 1);
  // Check floating coordinates before conversion; huge values must not invoke
  // undefined float-to-integer conversion or allocate an unbounded resize.
  if (expanded.numel() &&
      expanded.abs().max().item<double>() > double(I{1} << 30))
    throw ResourceExhausted("Mask R-CNN paste coordinate bound exceeded");
  auto integer = expanded.to(torch::kInt64).contiguous();
  const auto rows = integer.accessor<I, 2>();
  for (I i = 0; i < n; ++i) {
    const I rh = (std::max)(rows[i][3] - rows[i][1] + 1, I{1});
    const I rw = (std::max)(rows[i][2] - rows[i][0] + 1, I{1});
    if (rh > o.max_mask_elements / rw)
      throw ResourceExhausted("Mask R-CNN paste resize bound exceeded");
  }
  auto output = torch::zeros({n, h, w}, torch::kBool);
  for (I i = 0; i < n; ++i) {
    const I x0 = rows[i][0], y0 = rows[i][1];
    const I rh = (std::max)(rows[i][3] - y0 + 1, I{1}),
            rw = (std::max)(rows[i][2] - x0 + 1, I{1});
    auto padded = torch::nn::functional::pad(
        p.slice(0, i, i + 1),
        torch::nn::functional::PadFuncOptions({1, 1, 1, 1}));
    auto resized = torch::nn::functional::interpolate(
        padded, torch::nn::functional::InterpolateFuncOptions()
                    .size(std::vector<I>{rh, rw})
                    .mode(torch::kBilinear)
                    .align_corners(false))[0][0];
    const I left = (std::max)(x0, I{0}), top = (std::max)(y0, I{0});
    const I right = (std::min)(rows[i][2] + 1, w),
            bottom = (std::min)(rows[i][3] + 1, h);
    if (right > left && bottom > top)
      output[i]
          .slice(0, top, bottom)
          .slice(1, left, right)
          .copy_(resized.slice(0, top - y0, bottom - y0)
                     .slice(1, left - x0, right - x0) >= o.mask_threshold);
  }
  return output;
}
}  // namespace jyppx::liuding::vision::tasks
