// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "detector_stem_pool.hpp"
#include "lcnet_deploy.hpp"

#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_det.hpp>

#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>

#include <array>
#include <cmath>
#include <vector>

namespace jyppx::liuding::models::ocr {

Tensor detail::detector_stem_pool(const Tensor& padded) {
  if (!c10::InferenceMode::is_enabled() || !padded.device().is_cpu() || padded.size(0) != 1 ||
      padded.scalar_type() != torch::kFloat32 || !padded.is_contiguous()) {
    return torch::max_pool2d(padded, {2, 2}, {1, 1});
  }

  const auto input_height = padded.size(2);
  const auto input_width = padded.size(3);
  const auto height = input_height - 1;
  const auto width = input_width - 1;
  auto values = torch::empty({1, padded.size(1), height, width}, padded.options());
  const auto* source = padded.const_data_ptr<float>();
  auto* destination = values.data_ptr<float>();
  // Match CPU max pooling's first finite tie and last NaN in window order.
  const auto choose = [](float previous, float next) {
    return next > previous || std::isnan(next) ? next : previous;
  };
  at::parallel_for(0, padded.size(1) * height, 16, [&](std::int64_t begin, std::int64_t end) {
    for (auto row = begin; row < end; ++row) {
      const auto* top = source + ((row / height) * input_height + row % height) * input_width;
      const auto* bottom = top + input_width;
      auto* output = destination + row * width;
      for (std::int64_t col = 0; col < width; ++col) {
        auto value = choose(top[col], top[col + 1]);
        value = choose(value, bottom[col]);
        output[col] = choose(value, bottom[col + 1]);
      }
    }
  });
  return values;
}

namespace {

using detail::Block;
using detail::BlockSpec;
using detail::BoundState;
using detail::make_conv;

constexpr std::string_view kPaddleSha =
    "853f7ed317d4f2f80de646842e5bbc32f9d39c601562cbe466cda42e4bafb1b1";
constexpr std::array<BlockSpec, 13> kBlocks{{
    {32, 32, 1, 114, 115, 116, 7, 8},
    {32, 32, 1, 118, 119, 120},
    {32, 48, 2, 121, 122, 123, -1, -1, 2},
    {48, 48, 1, 125, 126, 127, 20, 21},
    {48, 48, 1, 129, 130, 131},
    {48, 64, 2, 132, 133, 134, -1, -1, 2},
    {64, 64, 1, 136, 137, 138, 33, 34},
    {64, 64, 1, 140, 141, 142},
    {64, 64, 1, 144, 145, 146, 43, 44},
    {64, 64, 1, 148, 149, 150},
    {64, 160, 2, 151, 152, 153, -1, -1, 2},
    {160, 160, 1, 155, 156, 157, 56, 57},
    {160, 160, 1, 159, 160, 161},
}};
constexpr std::array<std::size_t, 4> kStageEnds{2, 5, 10, 13};
constexpr std::array<int, 4> kInputChannels{32, 48, 64, 160};
constexpr std::array<int, 4> kLateralIds{64, 73, 82, 91};
constexpr std::array<int, 4> kDepthwiseIds{162, 163, 164, 165};

Tensor upsample(const Tensor& input, const Tensor& size_source) {
  return torch::upsample_nearest2d(input, {size_source.size(2), size_source.size(3)});
}

struct SqueezeExcite {
  Tensor forward(const Tensor& value) {
    auto gate = expand(reduce(value.mean({2, 3}, true)).relu());
    return value * (gate * 0.2F + 0.5F).clamp(0.F, 1.F);
  }
  torch::nn::Conv2d reduce{nullptr}, expand{nullptr};
};

struct PyramidLevel {
  torch::nn::Conv2d lateral{nullptr}, depthwise{nullptr}, project{nullptr};
  SqueezeExcite lateral_gate, output_gate;
};

}  // namespace

struct PpOcrV6TinyDetImpl::Impl {
  Impl(PpOcrV6TinyDetImpl& module, std::span<const std::byte> weights) {
    BoundState state;
    const auto conv = [&](int id, torch::nn::Conv2dOptions options) {
      return make_conv<torch::nn::Conv2d>(module, state,
          "conv2d_" + std::to_string(id), std::move(options));
    };
    stem_first = conv(108, torch::nn::Conv2dOptions(3, 16, 3).stride(2).padding(1));
    stem_reduce = conv(109, torch::nn::Conv2dOptions(16, 8, 2));
    stem_expand = conv(110, torch::nn::Conv2dOptions(8, 16, 2));
    stem_mix = conv(111, torch::nn::Conv2dOptions(32, 16, 3).stride(2).padding(1));
    stem_output = conv(112, torch::nn::Conv2dOptions(16, 32, 1));
    blocks.reserve(kBlocks.size());
    for (const auto& spec : kBlocks) blocks.emplace_back(module, state, spec);
    for (std::size_t i = 0; i < levels.size(); ++i) {
      auto& level = levels[i];
      const auto lateral_id = kLateralIds[i];
      level.lateral = conv(lateral_id, torch::nn::Conv2dOptions(kInputChannels[i], 64, 1).bias(false));
      level.lateral_gate = {
          conv(lateral_id + 1, torch::nn::Conv2dOptions(64, 16, 1)),
          conv(lateral_id + 2, torch::nn::Conv2dOptions(16, 64, 1))};
      level.depthwise = conv(kDepthwiseIds[i],
                            torch::nn::Conv2dOptions(64, 64, 5).padding(2).groups(64));
      level.project = conv(lateral_id + 6, torch::nn::Conv2dOptions(64, 16, 1).bias(false));
      level.output_gate = {
          conv(lateral_id + 7, torch::nn::Conv2dOptions(16, 4, 1)),
          conv(lateral_id + 8, torch::nn::Conv2dOptions(4, 16, 1))};
    }
    head = conv(166, torch::nn::Conv2dOptions(64, 16, 3).padding(1));
    head_up1 = make_conv<torch::nn::ConvTranspose2d>(module, state,
        "conv2d_transpose_16", torch::nn::ConvTranspose2dOptions(16, 16, 2).stride(2));
    head_up2 = make_conv<torch::nn::ConvTranspose2d>(module, state,
        "conv2d_transpose_1", torch::nn::ConvTranspose2dOptions(16, 1, 2).stride(2));
    detail::load_pinned_state(weights, state, 162);
  }

  Tensor run(const Tensor& images) {
    std::array<Tensor, 4> lateral;
    {
      auto value = stem(images);
      std::size_t next_stage = 0;
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        value = blocks[i].forward(value);
        if (i + 1 == kStageEnds[next_stage]) {
          auto& level = levels[next_stage];
          auto projection = level.lateral(value);
          lateral[next_stage++] = projection + level.lateral_gate.forward(projection);
        }
      }
    }
    for (std::size_t i = lateral.size() - 1; i > 0; --i) {
      lateral[i - 1] = lateral[i - 1] + upsample(lateral[i], lateral[i - 1]);
    }
    std::vector<Tensor> pyramid;
    pyramid.reserve(lateral.size());
    for (std::size_t i = lateral.size(); i-- > 0;) {
      auto& level = levels[i];
      auto projection = level.project(level.depthwise(lateral[i]));
      auto output = projection + level.output_gate.forward(projection);
      pyramid.push_back(i == 0 ? output : upsample(output, lateral[0]));
      lateral[i].reset();
    }
    const auto features = torch::cat(pyramid, 1);
    pyramid.clear();
    return head_up2(head_up1(head(features).relu()).relu()).sigmoid();
  }

  Tensor stem(const Tensor& images) {
    const auto first = stem_first(images).relu();
    const auto pad = [](const Tensor& value) {
      return torch::constant_pad_nd(value, {0, 1, 0, 1}, 0);
    };
    const auto pool = detail::detector_stem_pool(pad(first));
    const auto branch = stem_expand(pad(stem_reduce(pad(first)).relu())).relu();
    return stem_output(stem_mix(torch::cat({pool, branch}, 1)).relu()).relu();
  }

  torch::nn::Conv2d stem_first{nullptr}, stem_reduce{nullptr}, stem_expand{nullptr};
  torch::nn::Conv2d stem_mix{nullptr}, stem_output{nullptr}, head{nullptr};
  torch::nn::ConvTranspose2d head_up1{nullptr}, head_up2{nullptr};
  std::vector<Block> blocks;
  std::array<PyramidLevel, 4> levels;
};

PpOcrV6TinyDetImpl::PpOcrV6TinyDetImpl(std::span<const std::byte> weights) {
  if (weights.size() != 1718055 || sha256_hex(weights) != kPaddleSha) {
    throw CompatibilityError("PP-OCRv6 tiny detector weight identity does not match the pinned Paddle bundle");
  }
  impl_ = std::make_unique<Impl>(*this, weights);
  eval();
}

PpOcrV6TinyDetImpl::~PpOcrV6TinyDetImpl() = default;

Tensor PpOcrV6TinyDetImpl::forward(const Tensor& images) {
  if (!images.defined() || images.dim() != 4 || images.size(0) < 1 ||
      images.size(1) != 3 || images.scalar_type() != torch::kFloat32 ||
      images.layout() != torch::kStrided || images.size(2) < 32 ||
      images.size(3) < 32 || images.size(2) > 4000 || images.size(3) > 4000 ||
      images.size(2) % 32 != 0 || images.size(3) % 32 != 0) {
    throw InvalidArgument("PP-OCRv6 tiny detector expects FP32 [B,3,H,W] with 32-aligned H and W");
  }
  if (is_training()) {
    throw InvalidArgument("PP-OCRv6 tiny detector deployment requires evaluation mode");
  }
  return impl_->run(images);
}

nn::ModelAdapter create_ppocrv6_tiny_det(std::span<const std::byte> weights) {
  nn::InvocationSchema schema;
  TensorSchema image_tensor;
  image_tensor.rank = 4;
  TensorSchema probability_tensor;
  probability_tensor.rank = 4;
  schema.positional = {ValueSchema::tensor(std::move(image_tensor), "images")};
  return nn::adapt_module(
      std::make_shared<PpOcrV6TinyDetImpl>(weights),
      [](PpOcrV6TinyDetImpl& model, const nn::Invocation& input) {
        return c10::IValue(model.forward(input.positional[0].toTensor()));
      },
      std::move(schema),
      ValueSchema::tensor(std::move(probability_tensor), "shrink_probabilities"));
}

}  // namespace jyppx::liuding::models::ocr
