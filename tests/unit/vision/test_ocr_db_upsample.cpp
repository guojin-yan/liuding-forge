// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/models/ocr/db_upsample.hpp"

#include <torch/cuda.h>
#include <torch/torch.h>

#include <ATen/hip/HIPContextLight.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <gtest/gtest.h>
#include <string_view>

namespace jyppx::liuding::models::ocr {
namespace {
TEST(PpOcrMedium, DbUpsample) {
  if (!torch::cuda::is_available() ||
      std::string_view(at::cuda::getDeviceProperties(0)->name) !=
          "AMD Radeon PRO W7900")
    GTEST_SKIP() << "Requires the W7900 ROCm training lane";
  c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool(false, 0));
  torch::manual_seed(42);
  auto options =
      torch::TensorOptions().device(torch::kCUDA, 0).requires_grad(true);
  auto x = torch::randn({2, 64, 320, 320}, options);
  auto w = torch::randn({64, 1, 2, 2}, options);
  auto b = torch::randn({1}, options);
  auto dy = torch::randn({2, 1, 640, 640}, x.options());
  auto compare = [&](const torch::Tensor& gradient, bool create_graph) {
    auto actual = detail::try_db_upsample(x, w, b);
    ASSERT_TRUE(actual.defined());
    auto expected = at::conv_transpose2d(x, w, b, {2, 2});
    EXPECT_TRUE(torch::equal(actual, expected));
    auto gradients = [&](const torch::Tensor& map) {
      return torch::autograd::grad({map}, {x, w, b}, {gradient}, {},
                                   create_graph);
    };
    auto observed = gradients(actual);
    auto reference = gradients(expected);
    for (std::size_t i = 0; i < 3; ++i)
      EXPECT_TRUE(torch::equal(observed[i], reference[i])) << i;
    if (create_graph) {
      auto second = [&](const torch::Tensor& dw) {
        return torch::autograd::grad({dw.sum()}, {x}).at(0);
      };
      EXPECT_TRUE(torch::equal(second(observed[1]), second(reference[1])));
    }
  };
  compare(dy, false);
  compare(dy.transpose(2, 3), false);
  compare(dy, true);

  auto weight_only = detail::try_db_upsample(x.detach(), w, b.detach());
  ASSERT_TRUE(weight_only.defined());
  auto native = at::conv_transpose2d(x.detach(), w, b.detach(), {2, 2});
  EXPECT_TRUE(
      torch::equal(torch::autograd::grad({weight_only}, {w}, {dy}).at(0),
                   torch::autograd::grad({native}, {w}, {dy}).at(0)));

  EXPECT_FALSE(detail::try_db_upsample(x.narrow(0, 0, 1), w, b).defined());
  EXPECT_FALSE(detail::try_db_upsample(x.transpose(2, 3), w, b).defined());
  EXPECT_FALSE(detail::try_db_upsample(x, w.detach(), b).defined());
  auto map = detail::try_db_upsample(x, w, b);
  {
    torch::NoGradGuard no_grad;
    EXPECT_FALSE(detail::try_db_upsample(x, w, b).defined());
    x.add_(1);
  }
  EXPECT_THROW(map.backward(dy), c10::Error);
}
}  // namespace
}  // namespace jyppx::liuding::models::ocr
