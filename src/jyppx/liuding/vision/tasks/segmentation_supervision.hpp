// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_SEGMENTATION_SUPERVISION_HPP
#define JYPPX_LIUDING_VISION_TASKS_SEGMENTATION_SUPERVISION_HPP

#include <jyppx/liuding/core/types.hpp>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace jyppx::liuding::vision::tasks::detail {
struct MaskRowSupervision {
  Tensor target, inside, area;
};

// One loss branch owns these constants. Retain at most 8 MiB of logical FP32
// target/bool crop/FP32 area data and 4096 slots. Tensor storage aliases,
// allocator rounding, factory temporaries, and backend workspace are not a
// total bound. Target gradients keep separate preparation nodes and the
// original graph.
class MaskRowSupervisionCache {
 public:
  static constexpr std::int64_t max_rows = 4096;
  static constexpr std::int64_t max_bytes = 8 * 1024 * 1024;

  MaskRowSupervisionCache(std::int64_t rows, std::int64_t height,
                          std::int64_t width, bool target_requires_grad) {
    if (target_requires_grad || rows < 1 || rows > max_rows || height < 1 ||
        width < 1 || height > (max_bytes - 4) / 5 / width)
      return;
    capacity_ = (std::min)(rows, max_bytes / (height * width * 5 + 4));
    values_.resize(static_cast<std::size_t>(rows));
  }

  template <class Prepare>
  MaskRowSupervision get(std::int64_t row, Prepare&& prepare) {
    if (row < 0 || static_cast<std::uint64_t>(row) >= values_.size())
      return prepare();
    auto& value = values_[static_cast<std::size_t>(row)];
    if (value.target.defined()) return value;
    if (retained_ == capacity_) return prepare();
    value = prepare();
    ++retained_;
    return value;
  }

 private:
  std::vector<MaskRowSupervision> values_;
  std::int64_t retained_ = 0, capacity_ = 0;
};
}  // namespace jyppx::liuding::vision::tasks::detail
#endif  // JYPPX_LIUDING_VISION_TASKS_SEGMENTATION_SUPERVISION_HPP
