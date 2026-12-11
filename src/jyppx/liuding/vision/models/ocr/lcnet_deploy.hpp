// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include "paddle_deploy.hpp"

#include <torch/nn/modules/conv.h>

#include <array>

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

inline constexpr std::array<BlockSpec, 13> kSmallDetBlocks{{
    {48, 48, 1, 118, 119, 120, 7, 8},
    {48, 48, 1, 122, 123, 124},
    {48, 96, 2, 125, 126, 127, -1, -1, 2},
    {96, 96, 1, 129, 130, 131, 20, 21},
    {96, 96, 1, 133, 134, 135},
    {96, 192, 2, 136, 137, 138, -1, -1, 2},
    {192, 192, 1, 140, 141, 142, 33, 34},
    {192, 192, 1, 144, 145, 146},
    {192, 192, 1, 148, 149, 150, 43, 44},
    {192, 192, 1, 152, 153, 154},
    {192, 384, 2, 155, 156, 157, -1, -1, 2},
    {384, 384, 1, 159, 160, 161, 56, 57},
    {384, 384, 1, 163, 164, 165},
}};

inline constexpr std::array<BlockSpec, 13> kMediumDetBlocks{{
    {128, 128, 1, 177, 178, 179, 7, 8},
    {128, 128, 1, 181, 182, 183},
    {128, 256, 2, 184, 185, 186, -1, -1, 2},
    {256, 256, 1, 188, 189, 190, 20, 21},
    {256, 256, 1, 192, 193, 194},
    {256, 512, 2, 195, 196, 197, -1, -1, 2},
    {512, 512, 1, 199, 200, 201, 33, 34},
    {512, 512, 1, 203, 204, 205},
    {512, 512, 1, 207, 208, 209, 43, 44},
    {512, 512, 1, 211, 212, 213},
    {512, 896, 2, 214, 215, 216, -1, -1, 2},
    {896, 896, 1, 218, 219, 220, 56, 57},
    {896, 896, 1, 222, 223, 224},
}};

struct MediumDetPaddleIds {
  static constexpr int stem = 171;
  static constexpr int head = 241;
  static constexpr std::array lateral{64, 77, 91, 105};
  static constexpr int input_projection(int stage) { return 225 + 2 * stage; }
  static constexpr int output_projection(int stage) { return 233 + 2 * stage; }
  static constexpr int intracl(int stage) { return 119 + 11 * stage; }
  static constexpr int intracl_norm(int stage) { return 102 + stage; }
  static constexpr int downsample(int stage) { return 84 + 14 * stage; }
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
