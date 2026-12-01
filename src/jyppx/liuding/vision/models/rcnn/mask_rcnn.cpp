// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/models/registry.hpp>
#include <jyppx/liuding/vision/models/rcnn/mask_rcnn.hpp>
#include <jyppx/liuding/vision/ops/boxes.hpp>
#include <jyppx/liuding/vision/ops/roi.hpp>

#include <torch/nn.h>

namespace jyppx::liuding::models::rcnn {
namespace {
using I = std::int64_t;
void CheckElements(I rows, I channels, I side, I limit) {
  if (rows < 0 || channels < 1 || limit < 1 ||
      (rows && (channels > limit / side / side ||
                rows > limit / side / side / channels)))
    throw ResourceExhausted("Mask R-CNN mask-head element bound exceeded");
}
}  // namespace
struct MaskRcnnImpl::Impl {
  MaskRcnnOptions options;
  FasterRcnn detector{nullptr};
  torch::nn::Sequential mask_head{nullptr};
  torch::nn::ConvTranspose2d mask_deconv{nullptr};
  torch::nn::Conv2d mask_predictor{nullptr};
  Impl(MaskRcnnImpl& owner, const MaskRcnnOptions& o) : options(o) {
    if (o.mask_channels < 1 || o.mask_channels > 2048 || o.max_mask_rois < 1 ||
        o.max_mask_rois > 32768 || o.max_mask_elements < 1 ||
        o.max_mask_elements > (I{1} << 30))
      throw InvalidArgument("Invalid Mask R-CNN head or resource settings");
    models::ModelOptions base;
    base.resnet.num_classes = 0;
    detector = owner.register_module(
        "detector",
        FasterRcnn(models::create_feature_extractor("resnet50", base),
                   models::model_feature_spec("resnet50", base), o.detector));
    mask_head = owner.register_module("mask_head", torch::nn::Sequential());
    for (I i = 0; i < 4; ++i) {
      mask_head->push_back(torch::nn::Conv2d(
          torch::nn::Conv2dOptions(
              i ? o.mask_channels : o.detector.fpn_channels, o.mask_channels, 3)
              .padding(1)));
      mask_head->push_back(torch::nn::ReLU());
    }
    mask_deconv = owner.register_module(
        "mask_deconv",
        torch::nn::ConvTranspose2d(torch::nn::ConvTranspose2dOptions(
                                       o.mask_channels, o.mask_channels, 2)
                                       .stride(2)));
    mask_predictor = owner.register_module(
        "mask_predictor", torch::nn::Conv2d(torch::nn::Conv2dOptions(
                              o.mask_channels, o.detector.num_classes + 1, 1)));
    torch::NoGradGuard guard;
    for (const auto& module : mask_head->children()) {
      if (auto conv =
              std::dynamic_pointer_cast<torch::nn::Conv2dImpl>(module)) {
        torch::nn::init::kaiming_normal_(conv->weight, 0, torch::kFanOut,
                                         torch::kReLU);
        conv->bias.zero_();
      }
    }
    for (auto tensor : {mask_deconv->weight, mask_predictor->weight})
      torch::nn::init::kaiming_normal_(tensor, 0, torch::kFanOut, torch::kReLU);
    mask_deconv->bias.zero_();
    mask_predictor->bias.zero_();
  }
};
MaskRcnnImpl::MaskRcnnImpl(const MaskRcnnOptions& options)
    : impl_(std::make_unique<Impl>(*this, options)) {}
MaskRcnnImpl::~MaskRcnnImpl() = default;
const MaskRcnnOptions& MaskRcnnImpl::options() const noexcept {
  return impl_->options;
}
std::vector<Tensor> MaskRcnnOutput::tensors() const {
  auto result = detector.tensors();
  result.insert(result.end(), {mask_logits, mask_rois, matched_target_indices});
  result.insert(result.end(), features.begin(), features.end());
  return result;
}
Tensor MaskRcnnImpl::forward_masks(const std::vector<Tensor>& features,
                                   const Tensor& rois) {
  const auto& o = impl_->options;
  if (features.size() != 4 || !rois.defined() || rois.dim() != 2 ||
      rois.size(1) != 5 || !rois.is_floating_point())
    throw InvalidArgument("Mask R-CNN requires four FPN maps and [P,5] ROIs");
  if (rois.size(0) > o.max_mask_rois)
    throw ResourceExhausted("Mask R-CNN mask ROI bound exceeded");
  for (const auto& f : features)
    if (!f.defined() || f.dim() != 4 || f.size(1) != o.detector.fpn_channels ||
        f.device() != rois.device() || f.scalar_type() != rois.scalar_type() ||
        f.size(0) != features[0].size(0) || f.size(2) < 1 || f.size(3) < 1)
      throw InvalidArgument("Mask R-CNN FPN channel/device/dtype mismatch");
  for (auto [channels, side] :
       {std::pair{o.detector.fpn_channels, I{14}},
        std::pair{o.mask_channels, I{14}}, std::pair{o.mask_channels, I{28}},
        std::pair{o.detector.num_classes + 1, I{28}}})
    CheckElements(rois.size(0), channels, side, o.max_mask_elements);
  auto pooled = vision_ops::multiscale_roi_align(
      features, rois, {4, 8, 16, 32},
      {.output_size = {14, 14},
       .sampling_ratio = 2,
       .max_rois = o.max_mask_rois,
       .max_output_elements = o.max_mask_elements});
  return impl_->mask_predictor(
      torch::relu(impl_->mask_deconv(impl_->mask_head->forward(pooled))));
}
MaskRcnnOutput MaskRcnnImpl::forward(const Tensor& images,
                                     const Tensor& targets,
                                     const Tensor& sizes) {
  MaskRcnnOutput result;
  Tensor matched;
  result.detector = impl_->detector->forward_with_features(
      images, targets, sizes, &result.features, &matched);
  const auto& raw = result.detector;
  Tensor positive;
  {
    torch::NoGradGuard guard;
    if (is_training()) {
      positive = (raw.labels > 0).nonzero().flatten();
    } else {
      // Validation does not sample ROIs or mutate detector labels/RNG.
      matched.fill_(-1);
      if (targets.defined() && targets.size(0)) {
        for (I b = 0; b < images.size(0); ++b) {
          auto rows = (raw.proposals.select(1, 0) == b).nonzero().flatten();
          auto ids = (targets.select(1, 0) == b).nonzero().flatten();
          if (!rows.numel() || !ids.numel()) continue;
          auto iou = vision_ops::pairwise_box_iou(
              raw.proposals.index_select(0, rows).slice(1, 1, 5),
              targets.index_select(0, ids).slice(1, 2, 6));
          auto best = iou.max(1);
          matched.index_copy_(
              0, rows,
              torch::where(std::get<0>(best) >= .5,
                           ids.index_select(0, std::get<1>(best)),
                           torch::full_like(rows, -1)));
        }
      }
      positive = (matched >= 0).nonzero().flatten();
    }
    result.mask_rois = raw.proposals.index_select(0, positive);
    result.matched_target_indices = matched.index_select(0, positive);
  }
  result.mask_logits = forward_masks(result.features, result.mask_rois);
  return result;
}
nn::ModelAdapter adapt(MaskRcnn model) {
  nn::InvocationSchema schema;
  schema.positional = {
      ValueSchema::tensor(TensorSchema{.rank = 4}, "images"),
      ValueSchema::tensor(TensorSchema{.rank = 2}, "targets"),
      ValueSchema::tensor(TensorSchema{.rank = 2}, "image_sizes")};
  std::vector<ValueSchema> outputs(16, ValueSchema::tensor());
  return nn::adapt_module(
      model.ptr(),
      [](MaskRcnnImpl& concrete, const nn::Invocation& input) {
        auto output = concrete.forward(input.positional[0].toTensor(),
                                       input.positional[1].toTensor(),
                                       input.positional[2].toTensor());
        std::vector<c10::IValue> values;
        for (auto& tensor : output.tensors()) values.emplace_back(tensor);
        return c10::IValue(c10::ivalue::Tuple::create(std::move(values)));
      },
      std::move(schema),
      ValueSchema::tuple(std::move(outputs), "mask_rcnn_raw"));
}
nn::ModelAdapter create_mask_rcnn_resnet50_fpn(const MaskRcnnOptions& options) {
  return adapt(MaskRcnn(options));
}
}  // namespace jyppx::liuding::models::rcnn
