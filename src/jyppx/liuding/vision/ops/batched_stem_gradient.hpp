// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_PRIVATE_BATCHED_STEM_GRADIENT_HPP
#define JYPPX_LIUDING_VISION_PRIVATE_BATCHED_STEM_GRADIENT_HPP

#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/torch.h>
#include <torch/version.h>

#include <ATen/autocast_mode.h>
#include <ATen/ops/convolution_backward.h>
#include <ATen/ops/im2col.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <cstdint>

namespace jyppx::liuding::vision::detail {
// Bound columns plus per-sample weight gradients to 512 MiB of FP32 storage.
// This is temporary tensor storage, not a cap on backend or total GPU memory.
inline bool batched_stem_workspace_fits(std::int64_t batch, std::int64_t height,
                                        std::int64_t width,
                                        std::int64_t channels) {
  constexpr std::int64_t limit = 1LL << 27;
  if (batch <= 0 || height <= 0 || width <= 0 || channels <= 0) return false;
  const auto oh = height / 2 + height % 2, ow = width / 2 + width % 2;
  std::int64_t columns = 27;
  for (auto extent : {batch, oh, ow}) {
    if (extent > limit / columns) return false;
    columns *= extent;
  }
  if (batch > limit / 27 || channels > limit / (batch * 27)) return false;
  return batch * 27 * channels <= limit - columns;
}

inline bool batched_stem_stream_capturing(const torch::Tensor& input) {
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14)
  const auto* implementation =
      c10::impl::getDeviceGuardImpl(input.device().type());
  return implementation->isStreamCapturing(
      implementation->getStream(input.device()));
#else
  return true;
#endif
}

inline bool can_batch_stem_gradient(const torch::Tensor& input,
                                    const torch::Tensor& weight) {
#if defined(USE_ROCM)
  return torch::GradMode::is_enabled() && input.is_cuda() &&
         input.scalar_type() == torch::kFloat32 && input.dim() == 4 &&
         input.size(1) == 3 && input.is_contiguous() &&
         weight.scalar_type() == torch::kFloat32 && weight.dim() == 4 &&
         weight.sizes() == at::IntArrayRef({32, 3, 3, 3}) &&
         weight.is_contiguous() && weight.device() == input.device() &&
         weight.requires_grad() &&
         batched_stem_workspace_fits(input.size(0), input.size(2),
                                     input.size(3), weight.size(0)) &&
         !at::autocast::is_autocast_enabled(at::kCUDA) &&
         !at::globalContext().deterministicAlgorithms() &&
         !torch::jit::tracer::isTracing() &&
         !batched_stem_stream_capturing(input);
#else
  static_cast<void>(input);
  static_cast<void>(weight);
  return false;
#endif
}

class BatchedStemGradient
    : public torch::autograd::Function<BatchedStemGradient> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* context,
                               torch::Tensor input, torch::Tensor weight) {
    context->save_for_backward({input, weight});
    return at::conv2d(input, weight, std::nullopt, {2, 2}, {1, 1}, {1, 1}, 1);
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* context,
      torch::autograd::variable_list gradients) {
    TORCH_CHECK(!at::autocast::is_autocast_enabled(at::kCUDA),
                "Batched stem gradient does not accept backward autocast");
    const auto saved = context->get_saved_variables();
    const auto& input = saved.at(0);
    const auto& weight = saved.at(1);
    const auto& gradient = gradients.at(0);
    const bool need_input = context->needs_input_grad(0);
    const bool need_weight = context->needs_input_grad(1);
    // Higher derivatives use the original differentiable backward. A view
    // adjoint must not silently add a large contiguous copy to the workspace.
    if (torch::GradMode::is_enabled() || !gradient.is_contiguous() ||
        at::globalContext().deterministicAlgorithms() ||
        batched_stem_stream_capturing(input)) {
      auto result = at::convolution_backward(
          gradient, input, weight, std::nullopt, {2, 2}, {1, 1}, {1, 1}, false,
          {0, 0}, 1, {need_input, need_weight, false});
      return {std::get<0>(result), std::get<1>(result)};
    }
    torch::Tensor input_gradient, weight_gradient;
    if (need_input)
      input_gradient = std::get<0>(at::convolution_backward(
          gradient, input, weight, std::nullopt, {2, 2}, {1, 1}, {1, 1}, false,
          {0, 0}, 1, {true, false, false}));
    if (need_weight) {
      auto columns = at::im2col(input, {3, 3}, {1, 1}, {1, 1}, {2, 2});
      auto output = gradient.view({gradient.size(0), gradient.size(1), -1});
      weight_gradient =
          at::bmm(output, columns.transpose(1, 2)).sum(0).view(weight.sizes());
    }
    return {input_gradient, weight_gradient};
  }
};
}  // namespace jyppx::liuding::vision::detail
#endif
