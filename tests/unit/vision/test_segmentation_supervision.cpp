// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/tasks/segmentation_supervision.hpp"

#include <torch/torch.h>

#include <array>
#include <gtest/gtest.h>
#include <limits>
#include <optional>

namespace jyppx::liuding::vision::tests {
namespace {
using Cache = tasks::detail::MaskRowSupervisionCache;
using Row = tasks::detail::MaskRowSupervision;

TEST(VisionSegmentationSupervision, ReusesRowsOnlyWithinOneLossCall) {
  int calls = 0;
  const auto prepare = [&] {
    ++calls;
    return Row{torch::full({2, 3}, calls), torch::ones({2, 3}, torch::kBool),
               torch::full({}, 6.)};
  };
  std::optional<
      c10::weak_intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>>
      storage;
  {
    Cache cache(2, 2, 3, false);
    auto first = cache.get(1, prepare);
    auto again = cache.get(1, prepare);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(first.target.data_ptr(), again.target.data_ptr());
    EXPECT_EQ(first.inside.data_ptr(), again.inside.data_ptr());
    EXPECT_EQ(first.area.data_ptr(), again.area.data_ptr());
    storage.emplace(first.target.getIntrusivePtr());
    cache.get(0, prepare);
    EXPECT_EQ(calls, 2);
  }
  EXPECT_TRUE(storage->expired());
  Cache next(2, 2, 3, false);
  EXPECT_EQ(next.get(1, prepare).target[0][0].item<int>(), 3);
}

TEST(VisionSegmentationSupervision, CapacityFallsBackWithoutDiscardingRows) {
  int calls = 0;
  const auto prepare = [&] {
    ++calls;
    return Row{torch::ones({1}), torch::ones({1}, torch::kBool),
               torch::ones({})};
  };
  // The declared geometry admits one logical row, regardless of tiny fixtures.
  Cache cache(3, 1024, 1024, false);
  const auto first = cache.get(2, prepare);
  cache.get(0, prepare);
  cache.get(0, prepare);
  EXPECT_EQ(calls, 3);
  EXPECT_EQ(cache.get(2, prepare).target.data_ptr(), first.target.data_ptr());
  EXPECT_EQ(calls, 3);
}

TEST(VisionSegmentationSupervision, InvalidLargeAndGradientTargetsDoNotReuse) {
  const auto maximum = (std::numeric_limits<std::int64_t>::max)();
  for (const auto dimensions : {std::array<std::int64_t, 3>{0, 2, 2},
                                {4097, 2, 2},
                                {1, 0, 2},
                                {1, 2, 0},
                                {1, maximum, maximum},
                                {1, 2048, 2048}}) {
    int calls = 0;
    Cache cache(dimensions[0], dimensions[1], dimensions[2], false);
    const auto prepare = [&] {
      ++calls;
      return Row{torch::ones({1}), {}, {}};
    };
    cache.get(0, prepare);
    cache.get(0, prepare);
    EXPECT_EQ(calls, 2);
  }
  auto mask = torch::ones({2, 3}, torch::requires_grad());
  Cache cache(1, 2, 3, mask.requires_grad());
  int calls = 0;
  const auto prepare = [&] {
    ++calls;
    return Row{mask.square(), {}, {}};
  };
  const auto a = cache.get(0, prepare), b = cache.get(0, prepare);
  EXPECT_EQ(calls, 2);
  EXPECT_NE(a.target.grad_fn(), b.target.grad_fn());
  (a.target.sum() + b.target.sum()).backward();
  EXPECT_TRUE(torch::equal(mask.grad(), torch::full_like(mask, 4.)));
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
