// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "lcnet_training.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/models/ocr/det_training.hpp>

namespace jyppx::liuding::models::ocr {
namespace {

using detail::BackboneBlock;
using detail::ConvNorm;
using ConvOptions = torch::nn::Conv2dOptions;
using TransposeOptions = torch::nn::ConvTranspose2dOptions;

struct PyramidProjection : torch::nn::Module {
  PyramidProjection(ConvOptions options, std::int64_t channels)
      : project(register_module("project", torch::nn::Conv2d(options.bias(false)))),
        reduce(register_module("reduce", torch::nn::Conv2d(ConvOptions(channels, channels / 4, 1)))),
        expand(register_module("expand", torch::nn::Conv2d(ConvOptions(channels / 4, channels, 1)))) {}

  Tensor forward(const Tensor& input) {
    const auto x = project(input);
    const auto gate = expand(reduce(x.mean({2, 3}, true)).relu());
    return x + x * (gate * 0.2F + 0.5F).clamp(0.F, 1.F);
  }

  torch::nn::Conv2d project, reduce, expand;
};

struct PyramidBlock : torch::nn::Module {
  explicit PyramidBlock(std::int64_t channels) {
    lateral = register_module("lateral", std::make_shared<PyramidProjection>(
        ConvOptions(channels, 64, 1), 64));
    origin = branch("origin", 5, 1);
    local = branch("local", 3, 1);
    dilated = branch("dilated", 3, 2);
    output = register_module("output", std::make_shared<PyramidProjection>(
        ConvOptions(64, 16, 1), 16));
  }

  std::shared_ptr<ConvNorm> branch(const char* name, int kernel, int dilation) {
    return register_module(name, std::make_shared<ConvNorm>(
        ConvOptions(64, 64, kernel).groups(64).dilation(dilation)
            .padding(dilation * (kernel - 1) / 2)));
  }

  Tensor forward(const Tensor& input) {
    return output->forward(origin->forward(input) + local->forward(input) +
                           dilated->forward(input));
  }
  std::shared_ptr<PyramidProjection> lateral, output;
  std::shared_ptr<ConvNorm> origin, local, dilated;
};

struct DbMap : torch::nn::Module {
  DbMap() {
    first = register_module("first", std::make_shared<ConvNorm>(ConvOptions(64, 16, 3).padding(1)));
    up1 = register_module("up1", torch::nn::ConvTranspose2d(TransposeOptions(16, 16, 2).stride(2)));
    norm = register_module("norm", torch::nn::BatchNorm2d(16));
    up2 = register_module("up2", torch::nn::ConvTranspose2d(TransposeOptions(16, 1, 2).stride(2)));
    torch::NoGradGuard guard;
    first->norm->bias.fill_(1e-4);
    norm->bias.fill_(1e-4);
  }
  Tensor activate(const Tensor& input) const {
    auto value = input.relu();
    return is_training() ? torch::where(value.isnan(), torch::zeros_like(value), value) : value;
  }
  Tensor forward(const Tensor& input) {
    return up2(activate(norm(up1(activate(first->forward(input)))))).sigmoid();
  }
  std::shared_ptr<ConvNorm> first;
  torch::nn::ConvTranspose2d up1{nullptr}, up2{nullptr};
  torch::nn::BatchNorm2d norm{nullptr};
};

struct DbHead : torch::nn::Module {
  DbHead()
      : shrink(register_module("shrink", std::make_shared<DbMap>())),
        threshold(register_module("threshold", std::make_shared<DbMap>())) {}
  Tensor forward(const Tensor& input) {
    const auto s = shrink->forward(input);
    if (!is_training()) return s;
    const auto t = threshold->forward(input);
    return torch::cat({s, t, (50 * (s - t)).sigmoid()}, 1);
  }
  std::shared_ptr<DbMap> shrink, threshold;
};

void verify_input(const Tensor& image) {
  if (!image.defined() || image.dim() != 4 || image.size(0) < 1 ||
      image.size(1) != 3 || image.scalar_type() != torch::kFloat32 ||
      image.layout() != torch::kStrided || image.size(2) < 32 || image.size(3) < 32 ||
      image.size(2) % 32 || image.size(3) % 32 ||
      image.size(2) > 4000 || image.size(3) > 4000) {
    throw InvalidArgument("DB training expects FP32 [B,3,H,W] with dimensions aligned to 32");
  }
}

Tensor dice_focal(const Tensor& predicted, const Tensor& target, const Tensor& mask) {
  constexpr auto eps = 1e-6;
  const auto dice = 1 - 2 * (predicted * target * mask).sum() /
      ((predicted * mask).sum() + (target * mask).sum() + eps);
  const auto probability = predicted.clamp(eps, 1 - eps);
  const auto logits = (probability / (1 - probability)).log();
  const auto prob = logits.sigmoid();
  const auto pt = target * prob + (1 - target) * (1 - prob);
  const auto alpha = target * 0.25 + (1 - target) * 0.75;
  const auto bce = torch::binary_cross_entropy_with_logits(
      logits, target, {}, {}, at::Reduction::None);
  // The pinned Paddle CPU kernel uses asymmetric branches at logit zero.
  // The zero-valued term reproduces its chosen derivative at that point.
  const auto focal_bce = bce - torch::where(logits == 0, logits, 0);
  return dice + (focal_bce * (1 - pt).pow(2.5) * alpha * mask).sum() / (mask.sum() + eps);
}

Tensor map_loss(const Tensor& maps, const DetectionTargets& targets) {
  if (!maps.defined() || maps.dim() != 4 || maps.size(1) != 3 ||
      maps.scalar_type() != torch::kFloat32) {
    throw InvalidArgument("Invalid DB training probability maps");
  }
  const auto shrink = maps.select(1, 0);
  for (const auto* target : {&targets.shrink, &targets.shrink_mask, &targets.threshold,
                             &targets.threshold_mask}) {
    if (!target->defined() || target->sizes() != shrink.sizes() ||
        target->scalar_type() != torch::kFloat32 || target->device() != maps.device()) {
      throw InvalidArgument("DB supervision must match the prediction extent and device");
    }
  }
  const auto threshold = ((maps.select(1, 1) - targets.threshold).abs() * targets.threshold_mask)
      .sum() / (targets.threshold_mask.sum() + 1e-6);
  return 5 * dice_focal(shrink, targets.shrink, targets.shrink_mask) +
         10 * threshold + dice_focal(maps.select(1, 2), targets.shrink, targets.shrink_mask);
}

}  // namespace

struct PpOcrV6TinyDetTrainingImpl::Impl {
  explicit Impl(PpOcrV6TinyDetTrainingImpl& module) {
    const auto stem = [&module](const char* name, ConvOptions options) {
      return module.register_module(name, std::make_shared<ConvNorm>(options));
    };
    first = stem("stem_first", ConvOptions(3, 16, 3).stride(2).padding(1));
    reduce = stem("stem_reduce", ConvOptions(16, 8, 2));
    expand = stem("stem_expand", ConvOptions(8, 16, 2));
    mix = stem("stem_mix", ConvOptions(32, 16, 3).stride(2).padding(1));
    output = stem("stem_output", ConvOptions(16, 32, 1));
    constexpr std::array<std::array<std::int64_t, 4>, 13> spec{{
        {32,32,1,1},{32,32,1,0},{32,48,2,0},{48,48,1,1},{48,48,1,0},
        {48,64,2,0},{64,64,1,1},{64,64,1,0},{64,64,1,1},{64,64,1,0},
        {64,160,2,0},{160,160,1,1},{160,160,1,0}}};
    for (std::size_t i = 0; i < spec.size(); ++i) {
      const auto& row = spec[i];
      backbone[i] = module.register_module("block" + std::to_string(i),
          std::make_shared<BackboneBlock>(row[0], row[1], row[2], row[3] != 0, row[2]));
    }
    constexpr std::array<int, 4> channels{32, 48, 64, 160};
    for (std::size_t i = 0; i < levels.size(); ++i) {
      levels[i] = module.register_module("pyramid" + std::to_string(i),
                                         std::make_shared<PyramidBlock>(channels[i]));
    }
    main = module.register_module("main", std::make_shared<DbHead>());
    for (std::size_t i = 0; i < aux.size(); ++i) {
      aux[i] = module.register_module("aux_p" + std::to_string(4 - i), std::make_shared<DbHead>());
    }
  }

  DetectionTrainingOutput run(const Tensor& images, bool training) {
    const auto initial = first->forward(images).relu();
    const auto pad = [](const Tensor& x) { return torch::constant_pad_nd(x, {0, 1, 0, 1}); };
    const auto pool = torch::max_pool2d(pad(initial), {2, 2}, {1, 1});
    const auto sub = expand->forward(pad(reduce->forward(pad(initial)).relu())).relu();
    auto x = output->forward(mix->forward(torch::cat({pool, sub}, 1)).relu()).relu();
    std::array<Tensor, 4> lateral;
    constexpr std::array<std::size_t, 4> ends{2, 5, 10, 13};
    std::size_t stage = 0;
    for (std::size_t i = 0; i < backbone.size(); ++i) {
      x = backbone[i]->forward(x);
      if (i + 1 == ends[stage]) {
        lateral[stage] = levels[stage]->lateral->forward(x);
        ++stage;
      }
    }
    const auto size = [](const Tensor& x) { return std::array<std::int64_t, 2>{x.size(2), x.size(3)}; };
    for (std::size_t i = lateral.size() - 1; i > 0; --i) {
      lateral[i - 1] = lateral[i - 1] + torch::upsample_nearest2d(lateral[i], size(lateral[i - 1]));
    }
    std::vector<Tensor> pyramid;
    for (std::size_t i = levels.size(); i-- > 0;) {
      const auto projected = levels[i]->forward(lateral[i]);
      pyramid.push_back(i == 0 ? projected : torch::upsample_nearest2d(projected, size(lateral[0])));
    }
    DetectionTrainingOutput result{main->forward(torch::cat(pyramid, 1)), {}};
    if (training) {
      for (std::size_t i = 0; i < aux.size(); ++i) {
        const auto stage = 2 - i;
        const auto feature = stage == 0 ? lateral[0] :
            torch::upsample_bilinear2d(lateral[stage], size(lateral[0]), false);
        result.auxiliary[i] = aux[i]->forward(feature);
      }
    }
    return result;
  }
  std::shared_ptr<ConvNorm> first, reduce, expand, mix, output;
  std::array<std::shared_ptr<BackboneBlock>, 13> backbone;
  std::array<std::shared_ptr<PyramidBlock>, 4> levels;
  std::shared_ptr<DbHead> main;
  std::array<std::shared_ptr<DbHead>, 3> aux;
};

PpOcrV6TinyDetTrainingImpl::PpOcrV6TinyDetTrainingImpl() : impl_(std::make_unique<Impl>(*this)) {}
PpOcrV6TinyDetTrainingImpl::~PpOcrV6TinyDetTrainingImpl() = default;

DetectionTrainingOutput PpOcrV6TinyDetTrainingImpl::forward(const Tensor& images) {
  if (!is_training()) throw InvalidArgument("DB training requires train mode");
  verify_input(images);
  if (images.size(0) * (images.size(2) / 32) * (images.size(3) / 32) < 2) {
    throw InvalidArgument("DB training needs two values per channel at the coarsest feature");
  }
  return impl_->run(images, true);
}

Tensor PpOcrV6TinyDetTrainingImpl::detect(const Tensor& images) {
  if (is_training()) throw InvalidArgument("DB prediction requires eval mode");
  verify_input(images);
  return impl_->run(images, false).maps;
}

DetectionLoss ppocrv6_tiny_det_loss(const DetectionTrainingOutput& output,
                                     const DetectionTargets& targets) {
  const auto main = map_loss(output.maps, targets);
  std::array<Tensor, 3> terms;
  for (std::size_t i = 0; i < terms.size(); ++i) terms[i] = map_loss(output.auxiliary[i], targets);
  return {main + 0.2 * terms[0] + 0.3 * terms[1] + 0.4 * terms[2], main, terms};
}

}  // namespace jyppx::liuding::models::ocr
