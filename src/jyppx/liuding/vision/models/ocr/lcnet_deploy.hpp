// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "paddle_deploy.hpp"

#include <torch/nn/modules/conv.h>

namespace jyppx::liuding::models::ocr::detail {

struct BlockSpec {
  std::int64_t input_channels;
  std::int64_t output_channels;
  std::int64_t height_stride;
  int token;
  int expand;
  int compress;
  int squeeze = -1;
  int excite = -1;
  std::int64_t width_stride = 1;
};

struct Block {
  Block(torch::nn::Module& module, BoundState& state, const BlockSpec& spec)
      : residual(spec.height_stride == 1 && spec.width_stride == 1 &&
                 spec.input_channels == spec.output_channels) {
    const auto input = spec.input_channels;
    const auto conv = [&](int index, torch::nn::Conv2dOptions options) {
      return make_conv<torch::nn::Conv2d>(
          module, state, "conv2d_" + std::to_string(index), std::move(options));
    };
    token = conv(spec.token, torch::nn::Conv2dOptions(input, input, 3)
                                 .stride({spec.height_stride, spec.width_stride})
                                 .padding(1)
                                 .groups(input));
    expand = conv(spec.expand, torch::nn::Conv2dOptions(input, 2 * input, 1));
    compress = conv(spec.compress, torch::nn::Conv2dOptions(
                                       2 * input, spec.output_channels, 1));
    if (spec.squeeze >= 0) {
      squeeze =
          conv(spec.squeeze, torch::nn::Conv2dOptions(input, input / 4, 1));
      excite = conv(spec.excite, torch::nn::Conv2dOptions(input / 4, input, 1));
    }
  }

  Tensor forward(const Tensor& input) {
    auto hidden = token(input);
    if (squeeze) {
      const auto pooled = hidden.mean({2, 3}, true);
      const auto gate = (excite(squeeze(pooled).relu()) * 0.1666667F + 0.5F)
                            .clamp(0.0F, 1.0F);
      hidden = hidden * gate;
    }
    auto output = compress(torch::gelu(expand(hidden)));
    if (residual) output = hidden + output;
    return output;
  }

  bool residual;
  torch::nn::Conv2d token{nullptr}, expand{nullptr}, compress{nullptr};
  torch::nn::Conv2d squeeze{nullptr}, excite{nullptr};
};

}  // namespace jyppx::liuding::models::ocr::detail
