// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_YOLO_TASK_INDICES_HPP
#define JYPPX_LIUDING_VISION_TASKS_YOLO_TASK_INDICES_HPP

#include <jyppx/liuding/core/types.hpp>

#include <algorithm>
#include <cstdint>

namespace jyppx::liuding::vision::tasks::detail {
// Inputs come from the validated call-local assignment. Snapshots contain only
// discrete IDs and never change the order of the visitor's floating operations.
// Positive snapshots contain at most 4096*3 int64 CPU elements and explicitly
// create at most 4096*4 int64 device elements; label snapshots have 4096*2 IDs.
// Backend indexing/copy workspace is excluded; this is not an allocator bound.
inline constexpr std::int64_t yolo_index_chunk_rows = 4096;

template <class Visitor>
void visit_yolo_positive_indices(const Tensor& positive,
                                 const Tensor& target_indices,
                                 Visitor&& visit) {
  using I = std::int64_t;
  if (!positive.is_cuda()) {
    for (I i = 0; i < positive.size(0); ++i) {
      const I b = positive[i][0].template item<I>();
      const I a = positive[i][1].template item<I>();
      visit(b, a, target_indices[b][a].template item<I>());
    }
    return;
  }
  for (I begin = 0; begin < positive.size(0);) {
    const I end =
        begin + (std::min)(yolo_index_chunk_rows, positive.size(0) - begin);
    const auto selected = positive.slice(0, begin, end);
    const auto host =
        torch::cat({selected,
                    target_indices
                        .index({selected.select(1, 0), selected.select(1, 1)})
                        .unsqueeze(1)},
                   1)
            .to(torch::kCPU)
            .contiguous();
    const auto* ids = host.template const_data_ptr<I>();
    for (I i = 0; i < end - begin; ++i)
      visit(ids[3 * i], ids[3 * i + 1], ids[3 * i + 2]);
    begin = end;
  }
}

template <class Visitor>
void visit_yolo_target_labels(const Tensor& boxes, Visitor&& visit) {
  using I = std::int64_t;
  if (!boxes.is_cuda()) {
    for (I row = 0; row < boxes.size(0); ++row)
      visit(row, boxes[row][0].template item<I>(),
            boxes[row][1].template item<I>());
    return;
  }
  for (I begin = 0; begin < boxes.size(0);) {
    const I end =
        begin + (std::min)(yolo_index_chunk_rows, boxes.size(0) - begin);
    const auto host = boxes.slice(0, begin, end)
                          .slice(1, 0, 2)
                          .detach()
                          .to(torch::kCPU, torch::kInt64)
                          .contiguous();
    const auto* ids = host.template const_data_ptr<I>();
    for (I i = 0; i < end - begin; ++i)
      visit(begin + i, ids[2 * i], ids[2 * i + 1]);
    begin = end;
  }
}
}  // namespace jyppx::liuding::vision::tasks::detail
#endif  // JYPPX_LIUDING_VISION_TASKS_YOLO_TASK_INDICES_HPP
