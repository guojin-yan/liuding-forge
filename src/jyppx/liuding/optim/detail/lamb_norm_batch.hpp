// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_OPTIM_DETAIL_LAMB_NORM_BATCH_HPP
#define JYPPX_LIUDING_OPTIM_DETAIL_LAMB_NORM_BATCH_HPP

#include <torch/types.h>
#include <torch/version.h>

#include <ATen/ops/stack.h>
#if defined(USE_ROCM) &&        \
    (TORCH_VERSION_MAJOR > 2 || \
     (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14))
#include <ATen/hip/HIPGraph.h>
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace jyppx::liuding::optim::lamb_detail {

/** @brief Selects groups whose delayed parameter writes are independent. */
inline bool CanBatchLambNorms(std::span<const torch::Tensor> parameters) {
#if defined(USE_ROCM) &&        \
    (TORCH_VERSION_MAJOR > 2 || \
     (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14))
  if (parameters.empty() || !parameters.front().defined() ||
      !parameters.front().is_cuda())
    return false;
  if (at::cuda::is_graph_capture_active()) return false;
  using Range = std::pair<std::uintptr_t, std::uintptr_t>;
  std::vector<Range> writes, reads;
  const auto device = parameters.front().device();
  const auto range = [](const torch::Tensor& tensor, Range& result) {
    const auto first =
        reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
    const auto bytes = tensor.nbytes();
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - first)
      return false;
    result = {first, first + bytes};
    return true;
  };
  for (const auto& parameter : parameters) {
    if (!parameter.defined() || parameter.layout() != c10::Layout::Strided ||
        !parameter.is_cuda() || parameter.device() != device ||
        parameter.scalar_type() != torch::kFloat32 ||
        !parameter.is_contiguous() || parameter.numel() == 0 ||
        parameter.is_conj() || parameter.is_neg())
      return false;
    Range write;
    if (!range(parameter, write)) return false;
    writes.push_back(write);
    const auto gradient = parameter.grad();
    if (!gradient.defined()) continue;
    if (gradient.layout() != c10::Layout::Strided ||
        gradient.device() != device ||
        gradient.scalar_type() != torch::kFloat32 ||
        gradient.sizes() != parameter.sizes() || !gradient.is_contiguous() ||
        gradient.is_conj() || gradient.is_neg())
      return false;
    Range read;
    if (!range(gradient, read)) return false;
    reads.push_back(read);
  }
  std::sort(writes.begin(), writes.end());
  for (std::size_t index = 1; index < writes.size(); ++index)
    if (writes[index - 1].second > writes[index].first) return false;
  for (const auto& read : reads) {
    const auto next =
        std::lower_bound(writes.begin(), writes.end(), read.first,
                         [](const Range& write, std::uintptr_t first) {
                           return write.second <= first;
                         });
    if (next != writes.end() && next->first < read.second) return false;
  }
  return !reads.empty();
#else
  static_cast<void>(parameters);
  return false;
#endif
}

/** @brief Per-step scratch that preserves the scalar LAMB norm calculation. */
class LambNormBatch {
 public:
  static constexpr std::size_t kMaximumParameters = 16;
  static constexpr std::size_t kMaximumDirectionBytes = 8U * 1024U * 1024U;

  LambNormBatch(double learning_rate, double maximum_weight_norm)
      : learning_rate_(learning_rate),
        maximum_weight_norm_(maximum_weight_norm) {
    pending_.reserve(kMaximumParameters);
    norms_.reserve(2 * kMaximumParameters);
  }

  /** @brief Flushes before the next direction is computed or allocated. */
  void prepare(std::size_t next_bytes) {
    if (!pending_.empty() &&
        (pending_.size() == kMaximumParameters ||
         next_bytes > kMaximumDirectionBytes - direction_bytes_))
      flush();
  }

  /** @brief Retains at most a bounded chunk, or one oversized direction. */
  void append(const torch::Tensor& parameter, torch::Tensor direction) {
    pending_.push_back({parameter, std::move(direction)});
    norms_.push_back(parameter.norm());
    norms_.push_back(pending_.back().second.norm());
    direction_bytes_ += parameter.nbytes();
    if (direction_bytes_ >= kMaximumDirectionBytes ||
        pending_.size() == kMaximumParameters)
      flush();
  }

  /** @brief Copies norms once, then applies the original host-double alpha. */
  void flush() {
    if (pending_.empty()) return;
    const auto host = at::stack(norms_).to(torch::kCPU).contiguous();
    const auto* values = host.const_data_ptr<float>();
    for (std::size_t index = 0; index < pending_.size(); ++index) {
      const auto weight_norm = std::min(static_cast<double>(values[2 * index]),
                                        maximum_weight_norm_);
      const auto direction_norm = static_cast<double>(values[2 * index + 1]);
      const auto trust_ratio = weight_norm == 0.0 || direction_norm == 0.0
                                   ? 1.0
                                   : weight_norm / direction_norm;
      pending_[index].first.add_(pending_[index].second,
                                 -learning_rate_ * trust_ratio);
    }
    pending_.clear();
    norms_.clear();
    direction_bytes_ = 0;
  }

 private:
  double learning_rate_;
  double maximum_weight_norm_;
  std::size_t direction_bytes_ = 0;
  std::vector<std::pair<torch::Tensor, torch::Tensor>> pending_;
  std::vector<torch::Tensor> norms_;
};

}  // namespace jyppx::liuding::optim::lamb_detail

#endif  // JYPPX_LIUDING_OPTIM_DETAIL_LAMB_NORM_BATCH_HPP
