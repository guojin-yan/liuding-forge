// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "db_upsample.hpp"

#include "db_upsample_launch.hpp"

#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/jit/frontend/tracer.h>

#include <ATen/autocast_mode.h>
#include <ATen/hip/HIPContextLight.h>
#include <ATen/ops/conv_transpose2d.h>
#include <ATen/ops/convolution_backward.h>
#include <ATen/ops/empty.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <string_view>
#include <tuple>

namespace jyppx::liuding::models::ocr::detail {
namespace {
using at::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

bool packed(const Tensor& tensor, at::Device device, at::IntArrayRef shape) {
  return tensor.defined() && tensor.device() == device &&
         tensor.scalar_type() == at::kFloat &&
         tensor.layout() == at::kStrided && tensor.sizes() == shape &&
         tensor.is_contiguous() && !tensor.is_neg() && !tensor.is_conj();
}

bool packed_operands(const Tensor& input, const Tensor& weight) {
  return input.is_cuda() &&
         packed(input, input.device(),
                {kDbBatch, kDbChannels, kDbSide, kDbSide}) &&
         packed(weight, input.device(), {kDbChannels, 1, 2, 2});
}

bool ordinary_execution(const Tensor& input) {
  return !at::autocast::is_autocast_enabled(at::kCUDA) &&
         !at::globalContext().deterministicAlgorithms() &&
         !torch::jit::tracer::isTracing() &&
         !c10::cuda::getCurrentCUDAStream(input.get_device()).is_capturing();
}

class DbUpsample : public torch::autograd::Function<DbUpsample> {
 public:
  static Tensor forward(AutogradContext* context, Tensor input, Tensor weight,
                        Tensor bias) {
    context->save_for_backward({input, weight});
    return at::conv_transpose2d(input, weight, bias, {2, 2});
  }

  static variable_list backward(AutogradContext* context,
                                variable_list gradients) {
    const auto saved = context->get_saved_variables();
    const auto& input = saved.at(0);
    const auto& weight = saved.at(1);
    const auto& dy = gradients.at(0);
    c10::cuda::CUDAGuard guard(input.device());
    const bool need_input = context->needs_input_grad(0);
    const bool need_weight = context->needs_input_grad(1);
    const bool need_bias = context->needs_input_grad(2);
    // Retain differentiable ATen backward for higher derivatives and handle
    // noncontiguous incoming gradients without an extra image-sized copy.
    const bool ordered =
        need_weight && !at::GradMode::is_enabled() &&
        packed_operands(input, weight) && ordinary_execution(input) &&
        packed(dy, input.device(), {kDbBatch, 1, 2 * kDbSide, 2 * kDbSide});
    Tensor dx, dw, db;
    if (need_input || need_bias || !ordered) {
      std::tie(dx, dw, db) = at::convolution_backward(
          dy, input, weight, at::IntArrayRef{1}, {2, 2}, {0, 0}, {1, 1}, true,
          {0, 0}, 1, {need_input, need_weight && !ordered, need_bias});
    }
    if (ordered) {
      auto partial =
          at::empty({kDbBatch * kDbParts, kDbWeights}, input.options());
      dw = at::empty(weight.sizes(), weight.options());
      const auto status = launch_db_weight_gradient(
          input.const_data_ptr<float>(), dy.const_data_ptr<float>(),
          partial.mutable_data_ptr<float>(), dw.mutable_data_ptr<float>(),
          c10::cuda::getCurrentCUDAStream(input.get_device()).stream());
      TORCH_CHECK(status == 0,
                  "DB upsampling weight gradient launch failed: ", status);
    }
    return {dx, dw, db};
  }
};
}  // namespace

Tensor try_db_upsample(const Tensor& input, const Tensor& weight,
                       const Tensor& bias) {
  if (!at::GradMode::is_enabled() || !packed_operands(input, weight) ||
      !weight.requires_grad() || !packed(bias, input.device(), {1}) ||
      !ordinary_execution(input))
    return {};
  const auto* device = at::cuda::getDeviceProperties(input.get_device());
  const std::string_view arch(device->gcnArchName);
  if (arch.substr(0, arch.find(':')) != "gfx1100" ||
      std::string_view(device->name) != "AMD Radeon PRO W7900")
    return {};
  return DbUpsample::apply(input, weight, bias);
}
}  // namespace jyppx::liuding::models::ocr::detail
