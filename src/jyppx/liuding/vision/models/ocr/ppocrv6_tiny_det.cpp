// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "detector_stem_pool.hpp"
#include "lcnet_deploy.hpp"

#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_medium_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_small_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_det.hpp>

#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <torch/nn/modules/batchnorm.h>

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

constexpr std::array<BlockSpec, 13> kTinyBlocks{{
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
constexpr std::array<BlockSpec, 13> kMediumBlocks{{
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

struct DetectorSpec {
  std::string_view sha;
  std::size_t weight_size;
  int stem_id;
  int stem_channels;
  int pyramid_channels;
  int depthwise_kernel;
  int depthwise_id;
  int lateral_id_step;
  int projection_offset;
  int head_id;
  std::array<BlockSpec, 13> blocks;
};

constexpr DetectorSpec kTiny{
    "853f7ed317d4f2f80de646842e5bbc32f9d39c601562cbe466cda42e4bafb1b1",
    1718055, 108, 16, 64, 5, 162, 9, 6, 166, kTinyBlocks};
constexpr DetectorSpec kSmall{
    ppocrv6_small_det_weights_sha256,
    ppocrv6_small_det_weights_bytes, 112, 24, 96, 7, 166, 10, 7, 170, detail::kSmallDetBlocks};

Tensor upsample(const Tensor& input, const Tensor& size_source) {
  return torch::upsample_nearest2d(input, {size_source.size(2), size_source.size(3)});
}

struct PaddleConvolutions {
  torch::nn::Module& module;
  BoundState& state;

  torch::nn::Conv2d operator()(int id, torch::nn::Conv2dOptions options) const {
    return make_conv<torch::nn::Conv2d>(
        module, state, "conv2d_" + std::to_string(id), std::move(options));
  }
};

struct DetectorStem {
  void bind(const PaddleConvolutions& conv, int id, int channels) {
    first = conv(id, torch::nn::Conv2dOptions(3, channels, 3).stride(2).padding(1));
    reduce = conv(id + 1, torch::nn::Conv2dOptions(channels, channels / 2, 2));
    expand = conv(id + 2, torch::nn::Conv2dOptions(channels / 2, channels, 2));
    mix = conv(id + 3, torch::nn::Conv2dOptions(2 * channels, channels, 3).stride(2).padding(1));
    output = conv(id + 4, torch::nn::Conv2dOptions(channels, 2 * channels, 1));
  }

  Tensor forward(const Tensor& images) {
    const auto value = first(images).relu();
    const auto pad = [](const Tensor& input) {
      return torch::constant_pad_nd(input, {0, 1, 0, 1}, 0);
    };
    const auto pool = detail::detector_stem_pool(pad(value));
    const auto branch = expand(pad(reduce(pad(value)).relu())).relu();
    return output(mix(torch::cat({pool, branch}, 1)).relu()).relu();
  }

  torch::nn::Conv2d first{nullptr}, reduce{nullptr}, expand{nullptr}, mix{nullptr}, output{nullptr};
};

struct DbShrinkHead {
  void bind(const PaddleConvolutions& conv, int id, int channels) {
    const auto hidden = channels / 4;
    first = conv(id, torch::nn::Conv2dOptions(channels, hidden, 3).padding(1));
    up1 = make_conv<torch::nn::ConvTranspose2d>(conv.module, conv.state, "conv2d_transpose_16",
        torch::nn::ConvTranspose2dOptions(hidden, hidden, 2).stride(2));
    up2 = make_conv<torch::nn::ConvTranspose2d>(conv.module, conv.state, "conv2d_transpose_1",
        torch::nn::ConvTranspose2dOptions(hidden, 1, 2).stride(2));
  }

  Tensor forward(const Tensor& features) {
    return up2(up1(first(features).relu()).relu()).sigmoid();
  }

  torch::nn::Conv2d first{nullptr};
  torch::nn::ConvTranspose2d up1{nullptr}, up2{nullptr};
};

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

struct Detector {
  Detector(torch::nn::Module& module, std::span<const std::byte> weights,
           const DetectorSpec& spec) {
    if (weights.size() != spec.weight_size || sha256_hex(weights) != spec.sha) {
      throw CompatibilityError("PP-OCRv6 detector weight identity does not match the pinned Paddle bundle");
    }
    BoundState state;
    const PaddleConvolutions conv{module, state};
    stem.bind(conv, spec.stem_id, spec.stem_channels);
    blocks.reserve(spec.blocks.size());
    for (const auto& block : spec.blocks) blocks.emplace_back(module, state, block);
    const auto channels = spec.pyramid_channels;
    const auto out = channels / 4;
    for (std::size_t i = 0; i < levels.size(); ++i) {
      auto& level = levels[i];
      const auto lateral_id = 64 + static_cast<int>(i) * spec.lateral_id_step;
      const auto projection_id = lateral_id + spec.projection_offset;
      const auto input = spec.blocks[kStageEnds[i] - 1].output_channels;
      level.lateral = conv(lateral_id, torch::nn::Conv2dOptions(input, channels, 1).bias(false));
      level.lateral_gate = {
          conv(lateral_id + 1, torch::nn::Conv2dOptions(channels, out, 1)),
          conv(lateral_id + 2, torch::nn::Conv2dOptions(out, channels, 1))};
      level.depthwise = conv(spec.depthwise_id + static_cast<int>(i),
                            torch::nn::Conv2dOptions(channels, channels, spec.depthwise_kernel)
                                .padding(spec.depthwise_kernel / 2).groups(channels));
      level.project = conv(projection_id, torch::nn::Conv2dOptions(channels, out, 1).bias(false));
      level.output_gate = {
          conv(projection_id + 1, torch::nn::Conv2dOptions(out, out / 4, 1)),
          conv(projection_id + 2, torch::nn::Conv2dOptions(out / 4, out, 1))};
    }
    head.bind(conv, spec.head_id, channels);
    detail::load_pinned_state(weights, state, 162);
  }

  Tensor run(const Tensor& images) {
    std::array<Tensor, 4> lateral;
    {
      auto value = stem.forward(images);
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
    return head.forward(features);
  }

  DetectorStem stem;
  DbShrinkHead head;
  std::vector<Block> blocks;
  std::array<PyramidLevel, 4> levels;
};

struct FusedLargeKernelProjection {
  void bind(const PaddleConvolutions& conv, int id, int input_channels) {
    depthwise = conv(id, torch::nn::Conv2dOptions(input_channels, input_channels, 9)
                            .padding(4).groups(input_channels));
    pointwise = conv(id + 1, torch::nn::Conv2dOptions(input_channels, 64, 1));
  }

  Tensor forward(const Tensor& input) { return pointwise(depthwise(input)); }

  torch::nn::Conv2d depthwise{nullptr}, pointwise{nullptr};
};

struct IntraCl {
  void bind(const PaddleConvolutions& conv, int id, int normalization_id) {
    reduce = conv(id, torch::nn::Conv2dOptions(64, 32, 1));
    expand = conv(id + 1, torch::nn::Conv2dOptions(32, 64, 1));
    for (int index = 0; index < 3; ++index) {
      const auto kernel = 7 - 2 * index;
      const auto pad = kernel / 2;
      vertical[index] = conv(id + 2 + index,
          torch::nn::Conv2dOptions(32, 32, {kernel, 1}).padding({pad, 0}));
      horizontal[index] = conv(id + 5 + index,
          torch::nn::Conv2dOptions(32, 32, {1, kernel}).padding({0, pad}));
      square[index] = conv(id + 8 + index,
          torch::nn::Conv2dOptions(32, 32, kernel).padding(pad));
    }
    const auto name = "batch_norm2d_" + std::to_string(normalization_id);
    norm = conv.module.register_module(name, torch::nn::BatchNorm2d(64));
    conv.state.emplace(name + ".w_0", norm->weight);
    conv.state.emplace(name + ".b_0", norm->bias);
    conv.state.emplace(name + ".w_1", norm->running_mean);
    conv.state.emplace(name + ".w_2", norm->running_var);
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

struct MediumDetector {
  MediumDetector(torch::nn::Module& module, std::span<const std::byte> weights) {
    if (weights.size() != ppocrv6_medium_det_weights_bytes ||
        sha256_hex(weights) != ppocrv6_medium_det_weights_sha256) {
      throw CompatibilityError("PP-OCRv6 medium detector weight identity does not match the pinned Paddle bundle");
    }
    BoundState state;
    const PaddleConvolutions conv{module, state};
    stem.bind(conv, 171, 64);
    blocks.reserve(kMediumBlocks.size());
    for (const auto& block : kMediumBlocks) blocks.emplace_back(module, state, block);
    constexpr std::array lateral_ids{64, 77, 91, 105};
    for (std::size_t i = 0; i < levels.size(); ++i) {
      const auto index = static_cast<int>(i);
      auto& level = levels[i];
      const auto channels = kMediumBlocks[kStageEnds[i] - 1].output_channels;
      level.lateral = conv(lateral_ids[i],
          torch::nn::Conv2dOptions(channels, 256, 1).bias(false));
      level.top_down.bind(conv, 225 + 2 * index, 256);
      level.bottom_up.bind(conv, 233 + 2 * index, 64);
      level.intracl.bind(conv, 119 + 11 * index, 102 + index);
    }
    for (std::size_t i = 0; i < downsample.size(); ++i) {
      downsample[i] = conv(84 + 14 * static_cast<int>(i),
          torch::nn::Conv2dOptions(64, 64, 3).stride(2).padding(1).bias(false));
    }
    head.bind(conv, 241, 256);
    detail::load_pinned_state(weights, state, 257);
  }

  Tensor run(const Tensor& images) {
    std::array<Tensor, 4> pyramid;
    {
      auto value = stem.forward(images);
      std::size_t stage = 0;
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        value = blocks[i].forward(value);
        if (i + 1 == kStageEnds[stage]) {
          pyramid[stage] = levels[stage].lateral(value);
          ++stage;
        }
      }
    }
    for (std::size_t i = pyramid.size() - 1; i > 0; --i) {
      pyramid[i - 1] = pyramid[i - 1] + upsample(pyramid[i], pyramid[i - 1]);
      pyramid[i] = levels[i].top_down.forward(pyramid[i]);
    }
    pyramid[0] = levels[0].top_down.forward(pyramid[0]);
    for (std::size_t i = 0; i < downsample.size(); ++i)
      pyramid[i + 1] = pyramid[i + 1] + downsample[i](pyramid[i]);
    for (std::size_t i = 0; i < pyramid.size(); ++i) {
      auto& level = levels[i];
      pyramid[i] = level.intracl.forward(level.bottom_up.forward(pyramid[i]));
      if (i != 0) pyramid[i] = upsample(pyramid[i], pyramid[0]);
    }
    auto features = torch::cat({pyramid[3], pyramid[2], pyramid[1], pyramid[0]}, 1);
    pyramid = {};
    return head.forward(features);
  }

  struct Level {
    torch::nn::Conv2d lateral{nullptr};
    FusedLargeKernelProjection top_down, bottom_up;
    IntraCl intracl;
  };
  DetectorStem stem;
  DbShrinkHead head;
  std::vector<Block> blocks;
  std::array<Level, 4> levels;
  std::array<torch::nn::Conv2d, 3> downsample{nullptr, nullptr, nullptr};
};

void validate_input(const Tensor& images, bool training) {
  if (!images.defined() || images.dim() != 4 || images.size(0) < 1 ||
      images.size(1) != 3 || images.scalar_type() != torch::kFloat32 ||
      images.layout() != torch::kStrided || images.size(2) < 32 ||
      images.size(3) < 32 || images.size(2) > 4000 || images.size(3) > 4000 ||
      images.size(2) % 32 != 0 || images.size(3) % 32 != 0) {
    throw InvalidArgument("PP-OCRv6 detector expects FP32 [B,3,H,W] with 32-aligned H and W");
  }
  if (training) {
    throw InvalidArgument("PP-OCRv6 detector deployment requires evaluation mode");
  }
}

template<class Model>
nn::ModelAdapter adapt_detector(std::span<const std::byte> weights) {
  nn::InvocationSchema schema;
  TensorSchema image_tensor;
  image_tensor.rank = 4;
  TensorSchema probability_tensor;
  probability_tensor.rank = 4;
  schema.positional = {ValueSchema::tensor(std::move(image_tensor), "images")};
  return nn::adapt_module(
      std::make_shared<Model>(weights),
      [](Model& model, const nn::Invocation& input) {
        return c10::IValue(model.forward(input.positional[0].toTensor()));
      },
      std::move(schema),
      ValueSchema::tensor(std::move(probability_tensor), "shrink_probabilities"));
}

}  // namespace

struct PpOcrV6TinyDetImpl::Impl : Detector {
  using Detector::Detector;
};

struct PpOcrV6SmallDetImpl::Impl : Detector {
  using Detector::Detector;
};

struct PpOcrV6MediumDetImpl::Impl : MediumDetector {
  using MediumDetector::MediumDetector;
};

PpOcrV6TinyDetImpl::PpOcrV6TinyDetImpl(std::span<const std::byte> weights)
    : impl_(std::make_unique<Impl>(*this, weights, kTiny)) { eval(); }
PpOcrV6TinyDetImpl::~PpOcrV6TinyDetImpl() = default;
Tensor PpOcrV6TinyDetImpl::forward(const Tensor& images) {
  validate_input(images, is_training());
  return impl_->run(images);
}
nn::ModelAdapter create_ppocrv6_tiny_det(std::span<const std::byte> weights) {
  return adapt_detector<PpOcrV6TinyDetImpl>(weights);
}

PpOcrV6SmallDetImpl::PpOcrV6SmallDetImpl(std::span<const std::byte> weights)
    : impl_(std::make_unique<Impl>(*this, weights, kSmall)) { eval(); }
PpOcrV6SmallDetImpl::~PpOcrV6SmallDetImpl() = default;
Tensor PpOcrV6SmallDetImpl::forward(const Tensor& images) {
  validate_input(images, is_training());
  return impl_->run(images);
}
nn::ModelAdapter create_ppocrv6_small_det(std::span<const std::byte> weights) {
  return adapt_detector<PpOcrV6SmallDetImpl>(weights);
}

PpOcrV6MediumDetImpl::PpOcrV6MediumDetImpl(std::span<const std::byte> weights)
    : impl_(std::make_unique<Impl>(*this, weights)) { eval(); }
PpOcrV6MediumDetImpl::~PpOcrV6MediumDetImpl() = default;
Tensor PpOcrV6MediumDetImpl::forward(const Tensor& images) {
  validate_input(images, is_training());
  return impl_->run(images);
}
nn::ModelAdapter create_ppocrv6_medium_det(std::span<const std::byte> weights) {
  return adapt_detector<PpOcrV6MediumDetImpl>(weights);
}

}  // namespace jyppx::liuding::models::ocr
