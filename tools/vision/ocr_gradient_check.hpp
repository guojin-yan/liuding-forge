// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "../../src/jyppx/liuding/training/gradient_finiteness.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <torch/nn/module.h>
#include <torch/optim/adam.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vision_ocr_cli::detail {

inline std::optional<std::size_t> first_nonfinite_adam_gradient(
    std::span<const torch::Tensor> gradients) {
  const bool cpu_float32 = std::all_of(
      gradients.begin(), gradients.end(), [](const torch::Tensor& gradient) {
        return !gradient.defined() ||
               (gradient.device().is_cpu() &&
                gradient.layout() == torch::kStrided &&
                gradient.scalar_type() == torch::kFloat32 &&
                gradient.is_contiguous());
      });
  if (!cpu_float32)
    return jyppx::liuding::training::detail::first_nonfinite_gradient(gradients);

  // Scan each contiguous CPU gradient once without a tensor-sized mask.
  for (std::size_t i = 0; i < gradients.size(); ++i) {
    const auto& gradient = gradients[i];
    if (!gradient.defined()) continue;
    const auto count = gradient.numel();
    if (count == 0) continue;
    const auto* data = gradient.const_data_ptr<float>();
    bool finite = true;
    for (std::int64_t element = 0; element < count; ++element)
      finite &= std::isfinite(data[element]);
    if (!finite) return i;
  }
  return std::nullopt;
}

inline void check_adam_gradients(const torch::optim::Adam& optimizer,
                                 const torch::nn::Module& model,
                                 std::string_view task, std::uint64_t step,
                                 std::uint64_t batch_index) {
  std::vector<torch::Tensor> gradients;
  std::size_t count = 0;
  for (const auto& group : optimizer.param_groups()) count += group.params().size();
  gradients.reserve(count);
  for (const auto& group : optimizer.param_groups())
    for (const auto& parameter : group.params()) gradients.push_back(parameter.grad());

  const auto failed = first_nonfinite_adam_gradient(gradients);
  if (!failed) return;

  auto index = *failed;
  std::string name = "optimizer_parameter[" + std::to_string(index) + "]";
  for (const auto& group : optimizer.param_groups()) {
    if (index >= group.params().size()) {
      index -= group.params().size();
      continue;
    }
    const auto* parameter = group.params()[index].unsafeGetTensorImpl();
    for (const auto& named : model.named_parameters()) {
      if (named.value().unsafeGetTensorImpl() == parameter) {
        name = named.key();
        break;
      }
    }
    break;
  }
  throw jyppx::liuding::NumericalError(
      "Nonfinite OCR gradient task=" + std::string(task) +
      " step=" + std::to_string(step) +
      " batch_index=" + std::to_string(batch_index) + " parameter=" + name +
      ". Resume from the last valid checkpoint after resolving the cause.");
}

}  // namespace vision_ocr_cli::detail
