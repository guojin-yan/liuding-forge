// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <jyppx/liuding/nn/model_adapter.hpp>
#include <torch/nn/modules/batchnorm.h>
#include <torch/nn/modules/conv.h>

#include <array>

namespace jyppx::liuding::models::ocr::detail {

struct IntraCl {
  // Convolutions are ordered by their offsets in the Paddle deployment graph.
  template <class Bind>
  void bind_convolutions(Bind&& bind) {
    using Options = torch::nn::Conv2dOptions;
    reduce = bind("reduce", 0, Options(64, 32, 1));
    expand = bind("expand", 1, Options(32, 64, 1));
    for (int i = 0; i < 3; ++i) {
      const auto kernel = 7 - 2 * i;
      const auto padding = kernel / 2;
      const auto suffix = std::to_string(kernel);
      vertical[i] = bind("vertical" + suffix, 2 + i,
                         Options(32, 32, {kernel, 1}).padding({padding, 0}));
      horizontal[i] = bind("horizontal" + suffix, 5 + i,
                           Options(32, 32, {1, kernel}).padding({0, padding}));
      square[i] = bind("square" + suffix, 8 + i, Options(32, 32, kernel).padding(padding));
    }
  }

  Tensor forward(const Tensor& input) {
    auto value = reduce(input);
    for (std::size_t i = 0; i < square.size(); ++i)
      value = square[i](value) + vertical[i](value) + horizontal[i](value);
    return input + norm(expand(value)).relu();
  }

  torch::nn::Conv2d reduce{nullptr}, expand{nullptr};
  std::array<torch::nn::Conv2d, 3> vertical{nullptr, nullptr, nullptr};
  std::array<torch::nn::Conv2d, 3> horizontal{nullptr, nullptr, nullptr};
  std::array<torch::nn::Conv2d, 3> square{nullptr, nullptr, nullptr};
  torch::nn::BatchNorm2d norm{nullptr};
};

}  // namespace jyppx::liuding::models::ocr::detail
