// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <jyppx/liuding/nn/model_adapter.hpp>
#include <torch/nn/modules/batchnorm.h>
#include <torch/nn/modules/conv.h>

namespace jyppx::liuding::models::ocr::detail {

struct ConvNorm : torch::nn::Module {
  explicit ConvNorm(torch::nn::Conv2dOptions options, double scale = 1.0) {
    conv = register_module("conv", torch::nn::Conv2d(options.bias(false)));
    norm = register_module("norm", torch::nn::BatchNorm2d(options.out_channels()));
    torch::NoGradGuard guard;
    norm->weight.fill_(scale);
  }
  Tensor forward(const Tensor& input) { return norm(conv(input)); }
  torch::nn::Conv2d conv{nullptr};
  torch::nn::BatchNorm2d norm{nullptr};
};

struct BackboneBlock : torch::nn::Module {
  BackboneBlock(std::int64_t in, std::int64_t out, std::int64_t stride, bool se,
                std::int64_t width_stride = 1)
      : residual(stride == 1 && width_stride == 1 && in == out) {
    token = register_module("token", std::make_shared<ConvNorm>(
        torch::nn::Conv2dOptions(in, in, 3).stride({stride, width_stride}).padding(1).groups(in)));
    if (residual) {
      pointwise = register_module("token_pointwise", torch::nn::Conv2d(
          torch::nn::Conv2dOptions(in, in, 1).groups(in).bias(false)));
      outer = register_module("token_norm", torch::nn::BatchNorm2d(in));
    }
    if (se) {
      squeeze = register_module("squeeze", torch::nn::Conv2d(torch::nn::Conv2dOptions(in, in / 4, 1)));
      excite = register_module("excite", torch::nn::Conv2d(torch::nn::Conv2dOptions(in / 4, in, 1)));
    }
    expand = register_module("expand", std::make_shared<ConvNorm>(torch::nn::Conv2dOptions(in, in * 2, 1)));
    compress = register_module("compress", std::make_shared<ConvNorm>(
        torch::nn::Conv2dOptions(in * 2, out, 1), residual ? 0 : 1));
  }

  Tensor forward(const Tensor& input) {
    auto hidden = token->forward(input);
    if (residual) hidden = outer(hidden + pointwise(input) + input);
    if (squeeze) {
      const auto gate = excite(squeeze(hidden.mean({2, 3}, true)).relu());
      hidden = hidden * (gate * 0.1666667F + 0.5F).clamp(0.F, 1.F);
    }
    auto out = compress->forward(torch::gelu(expand->forward(hidden)));
    return residual ? hidden + out : out;
  }

  bool residual;
  std::shared_ptr<ConvNorm> token, expand, compress;
  torch::nn::Conv2d pointwise{nullptr}, squeeze{nullptr}, excite{nullptr};
  torch::nn::BatchNorm2d outer{nullptr};
};

}  // namespace jyppx::liuding::models::ocr::detail
