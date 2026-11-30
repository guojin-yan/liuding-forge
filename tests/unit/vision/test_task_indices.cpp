// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/tasks/yolo_task_indices.hpp"

#include <torch/torch.h>

#include <gtest/gtest.h>
#include <stdexcept>

namespace jyppx::liuding::vision::tests {
namespace {
using I = std::int64_t;
namespace detail = tasks::detail;

void CheckPositiveIds(const Device& device) {
  torch::set_num_threads(1);
  for (const I count : {0, 1, 4095, 4096, 4097, 8193}) {
    SCOPED_TRACE(count);
    const auto sequence = torch::arange(count, torch::kInt64);
    auto storage = torch::zeros({count, 5}, torch::kInt64);
    auto indices = storage.slice(1, 1, 5, 2);
    indices.select(1, 0).copy_(sequence % 3);
    indices.select(1, 1).copy_(sequence * 17 % 87);
    auto rows = torch::arange(3 * 87, torch::kInt64).view({3, 87});
    // Keep both index operands as legal strided views, including a storage
    // offset in the positive coordinates.
    storage = storage.to(device);
    indices = storage.slice(1, 1, 5, 2);
    rows = rows.to(device).transpose(0, 1).contiguous().transpose(0, 1);
    const auto saved_indices = indices.clone(), saved_rows = rows.clone();
    const auto index_version = indices._version(),
               row_version = rows._version();
    I visited = 0;
    detail::visit_yolo_positive_indices(indices, rows, [&](I b, I a, I row) {
      EXPECT_EQ(b, visited % 3);
      EXPECT_EQ(a, visited * 17 % 87);
      EXPECT_EQ(row, b * 87 + a);
      ++visited;
    });
    EXPECT_EQ(visited, count);
    EXPECT_EQ(indices._version(), index_version);
    EXPECT_EQ(rows._version(), row_version);
    EXPECT_TRUE(torch::equal(indices, saved_indices));
    EXPECT_TRUE(torch::equal(rows, saved_rows));
    if (count > detail::yolo_index_chunk_rows) {
      I calls = 0;
      EXPECT_THROW(detail::visit_yolo_positive_indices(
                       indices, rows,
                       [&](I, I, I) {
                         if (++calls == detail::yolo_index_chunk_rows + 1)
                           throw std::runtime_error("visitor failure");
                       }),
                   std::runtime_error);
      EXPECT_EQ(calls, detail::yolo_index_chunk_rows + 1);
      EXPECT_TRUE(torch::equal(indices, saved_indices));
      EXPECT_TRUE(torch::equal(rows, saved_rows));
    }
  }
}

void CheckTargetLabels(const Device& device) {
  for (const auto dtype :
       {torch::kFloat64, torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
    SCOPED_TRACE(c10::toString(dtype));
    for (const I count : {0, 1, 4096, 4097, 8193}) {
      SCOPED_TRACE(count);
      auto storage = torch::zeros({count, 12}, torch::kFloat32);
      const auto sequence = torch::arange(count, torch::kInt64);
      storage.select(1, 0).copy_((sequence % 3).to(torch::kFloat32));
      storage.select(1, 2).copy_((sequence * 13 % 7).to(torch::kFloat32));
      storage = storage.to(device, dtype).requires_grad_(true);
      const auto boxes = storage.slice(1, 0, 12, 2);
      const auto saved = boxes.detach().clone();
      const auto version = boxes._version();
      I visited = 0;
      detail::visit_yolo_target_labels(boxes, [&](I row, I b, I c) {
        EXPECT_EQ(row, visited);
        EXPECT_EQ(b, visited % 3);
        EXPECT_EQ(c, visited * 13 % 7);
        ++visited;
      });
      EXPECT_EQ(visited, count);
      EXPECT_EQ(boxes._version(), version);
      EXPECT_TRUE(torch::equal(boxes, saved));
      EXPECT_FALSE(storage.grad().defined());
    }
  }
}

TEST(VisionRichTaskIndices, CpuPreservesOrderViewsAndVisitorFailure) {
  CheckPositiveIds(Device(torch::kCPU));
  CheckTargetLabels(Device(torch::kCPU));
}

TEST(VisionRichTaskIndices, CudaChunksPreserveOrderViewsAndVisitorFailure) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckPositiveIds(Device(torch::kCUDA, 0));
  CheckTargetLabels(Device(torch::kCUDA, 0));
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
