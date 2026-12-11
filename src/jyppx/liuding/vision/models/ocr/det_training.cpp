// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "lcnet_deploy.hpp"
#include "lcnet_training.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/models/ocr/det_training.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_small_det.hpp>

#include <set>

namespace jyppx::liuding::models::ocr {
namespace {

using detail::BackboneBlock;
using detail::ConvNorm;
using ConvOptions = torch::nn::Conv2dOptions;
using TransposeOptions = torch::nn::ConvTranspose2dOptions;

void initialize_small_detector_from_deployment(
    torch::nn::Module& training, std::span<const std::byte> weights) {
  torch::NoGradGuard guard;
  const PpOcrV6SmallDet deployment(weights);
  const auto source = deployment->named_parameters();
  const auto parameters = training.named_parameters();
  const auto buffers = training.named_buffers();
  std::set<std::string> consumed, initialized;

  const auto state = [&](const std::string& name) -> const Tensor& {
    const auto* field = parameters.find(name);
    if (!field) field = buffers.find(name);
    if (!field || !initialized.insert(name).second)
      throw InternalError("Invalid PP-OCRv6 small detector destination: " + name);
    return *field;
  };
  const auto copy = [](const Tensor& destination, const Tensor& value) {
    if (destination.sizes() != value.sizes() || destination.scalar_type() != value.scalar_type())
      throw InternalError("PP-OCRv6 small detector transfer tensor extent mismatch");
    destination.copy_(value);
  };
  const auto transfer = [&](const std::string& to, const std::string& from) {
    const auto* value = source.find(from);
    if (!value || !consumed.insert(from).second)
      throw InternalError("Invalid PP-OCRv6 small detector source: " + from);
    copy(state(to), *value);
  };
  const auto initialize_norm = [&](const std::string& name) {
    // The new BN has an eval scale of one with LibTorch's default epsilon.
    state(name + ".weight").fill_(1.F);
    state(name + ".running_mean").zero_();
    state(name + ".running_var").fill_(1.F - 1e-5F);
    state(name + ".num_batches_tracked").zero_();
  };
  const auto layer = [](int id) { return "conv2d_" + std::to_string(id); };
  const auto fused = [&](const std::string& name, int id) {
    transfer(name + ".conv.weight", layer(id) + ".weight");
    transfer(name + ".norm.bias", layer(id) + ".bias");
    initialize_norm(name + ".norm");
  };
  const auto quiet_branch = [&](const std::string& name) {
    state(name + ".conv.weight").zero_();
    state(name + ".norm.bias").zero_();
    initialize_norm(name + ".norm");
  };
  const auto biased = [&](const std::string& to, const std::string& from) {
    transfer(to + ".weight", from + ".weight");
    transfer(to + ".bias", from + ".bias");
  };

  constexpr std::array stem{"stem_first", "stem_reduce", "stem_expand", "stem_mix", "stem_output"};
  for (std::size_t i = 0; i < stem.size(); ++i) fused(stem[i], 112 + static_cast<int>(i));
  for (std::size_t i = 0; i < detail::kSmallDetBlocks.size(); ++i) {
    const auto& block = detail::kSmallDetBlocks[i];
    const auto name = "block" + std::to_string(i);
    fused(name + ".token", block.token);
    fused(name + ".expand", block.expand);
    fused(name + ".compress", block.compress);
    if (block.squeeze >= 0) {
      biased(name + ".squeeze", layer(block.squeeze));
      biased(name + ".excite", layer(block.excite));
    }
    if (block.height_stride == 1) {
      // The exported depthwise kernel already includes the residual identity.
      state(name + ".token_pointwise.weight").fill_(-1.F);
      state(name + ".token_norm.bias").zero_();
      initialize_norm(name + ".token_norm");
    }
  }
  for (int i = 0; i < 4; ++i) {
    const auto name = "pyramid" + std::to_string(i);
    const auto lateral = 64 + 10 * i;
    const auto output = lateral + 7;
    transfer(name + ".lateral.project.weight", layer(lateral) + ".weight");
    biased(name + ".lateral.reduce", layer(lateral + 1));
    biased(name + ".lateral.expand", layer(lateral + 2));
    fused(name + ".origin", 166 + i);
    for (const auto* branch : {".local", ".dilated", ".dilated_wide"})
      quiet_branch(name + branch);
    transfer(name + ".output.project.weight", layer(output) + ".weight");
    biased(name + ".output.reduce", layer(output + 1));
    biased(name + ".output.expand", layer(output + 2));
  }
  fused("main.shrink.first", 170);
  biased("main.shrink.up1", "conv2d_transpose_16");
  state("main.shrink.norm.bias").zero_();
  initialize_norm("main.shrink.norm");
  biased("main.shrink.up2", "conv2d_transpose_1");

  // Initialize the seven training-only maps from the main shrink head.
  constexpr std::string_view shrink = "main.shrink.";
  for (const auto& fields : {&parameters, &buffers}) {
    for (const auto& field : *fields) {
      if (!field.key().starts_with(shrink)) continue;
      const auto suffix = field.key().substr(shrink.size());
      for (const auto* name : {"main.threshold.", "aux_p4.shrink.", "aux_p4.threshold.",
                               "aux_p3.shrink.", "aux_p3.threshold.",
                               "aux_p2.shrink.", "aux_p2.threshold."})
        copy(state(name + suffix), field.value());
    }
  }
  if (consumed.size() != source.size() || initialized.size() != parameters.size() + buffers.size())
    throw InternalError("Incomplete PP-OCRv6 small detector transfer");
}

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
  PyramidBlock(std::int64_t channels, std::int64_t width, bool small_capacity) {
    lateral = register_module("lateral", std::make_shared<PyramidProjection>(
        ConvOptions(channels, width, 1), width));
    origin = branch("origin", width, small_capacity ? 7 : 5, 1);
    local = branch("local", width, small_capacity ? 5 : 3, 1);
    dilated = branch("dilated", width, 3, 2);
    if (small_capacity) wide = branch("dilated_wide", width, 3, 3);
    output = register_module("output", std::make_shared<PyramidProjection>(
        ConvOptions(width, width / 4, 1), width / 4));
  }

  std::shared_ptr<ConvNorm> branch(const char* name, std::int64_t width, int kernel, int dilation) {
    return register_module(name, std::make_shared<ConvNorm>(
        ConvOptions(width, width, kernel).groups(width).dilation(dilation)
            .padding(dilation * (kernel - 1) / 2)));
  }

  Tensor forward(const Tensor& input) {
    auto features = origin->forward(input) + local->forward(input) + dilated->forward(input);
    if (wide) features = features + wide->forward(input);
    return output->forward(features);
  }
  std::shared_ptr<PyramidProjection> lateral, output;
  std::shared_ptr<ConvNorm> origin, local, dilated, wide;
};

struct DbMap : torch::nn::Module {
  explicit DbMap(std::int64_t channels) {
    const auto inner = channels / 4;
    first = register_module("first", std::make_shared<ConvNorm>(ConvOptions(channels, inner, 3).padding(1)));
    up1 = register_module("up1", torch::nn::ConvTranspose2d(TransposeOptions(inner, inner, 2).stride(2)));
    norm = register_module("norm", torch::nn::BatchNorm2d(inner));
    up2 = register_module("up2", torch::nn::ConvTranspose2d(TransposeOptions(inner, 1, 2).stride(2)));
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
  explicit DbHead(std::int64_t channels)
      : shrink(register_module("shrink", std::make_shared<DbMap>(channels))),
        threshold(register_module("threshold", std::make_shared<DbMap>(channels))) {}
  Tensor forward(const Tensor& input) {
    const auto s = shrink->forward(input);
    if (!is_training()) return s;
    const auto t = threshold->forward(input);
    // Match Paddle DB's derivative near saturation in FP32.
    const auto binary = (1 + (-50 * (s - t)).exp()).reciprocal();
    return torch::cat({s, t, binary}, 1);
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

struct TrainingDetector {
  TrainingDetector(torch::nn::Module& module, bool small_capacity) {
    const std::int64_t stem_width = small_capacity ? 24 : 16;
    const std::int64_t pyramid_width = small_capacity ? 96 : 64;
    const std::array<std::int64_t, 4> stage_widths = small_capacity
        ? std::array<std::int64_t, 4>{48, 96, 192, 384}
        : std::array<std::int64_t, 4>{32, 48, 64, 160};
    const auto stem = [&module](const char* name, ConvOptions options) {
      return module.register_module(name, std::make_shared<ConvNorm>(options));
    };
    first = stem("stem_first", ConvOptions(3, stem_width, 3).stride(2).padding(1));
    reduce = stem("stem_reduce", ConvOptions(stem_width, stem_width / 2, 2));
    expand = stem("stem_expand", ConvOptions(stem_width / 2, stem_width, 2));
    mix = stem("stem_mix", ConvOptions(2 * stem_width, stem_width, 3).stride(2).padding(1));
    output = stem("stem_output", ConvOptions(stem_width, stage_widths.front(), 1));
    constexpr std::array<std::size_t, 13> stages{0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3};
    constexpr std::array<bool, 13> use_se{true, false, false, true, false, false,
                                          true, false, true, false, false, true, false};
    auto input_width = stage_widths.front();
    for (std::size_t i = 0; i < backbone.size(); ++i) {
      const auto width = stage_widths[stages[i]];
      const int stride = input_width == width ? 1 : 2;
      backbone[i] = module.register_module("block" + std::to_string(i),
          std::make_shared<BackboneBlock>(input_width, width, stride, use_se[i], stride));
      input_width = width;
    }
    for (std::size_t i = 0; i < levels.size(); ++i) {
      levels[i] = module.register_module("pyramid" + std::to_string(i),
                                         std::make_shared<PyramidBlock>(stage_widths[i], pyramid_width, small_capacity));
    }
    main = module.register_module("main", std::make_shared<DbHead>(pyramid_width));
    for (std::size_t i = 0; i < aux.size(); ++i) {
      aux[i] = module.register_module("aux_p" + std::to_string(4 - i), std::make_shared<DbHead>(pyramid_width));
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

DetectionTrainingOutput train_detector(TrainingDetector& detector, const Tensor& images,
                                        bool training) {
  if (!training) throw InvalidArgument("DB training requires train mode");
  verify_input(images);
  if (images.size(0) * (images.size(2) / 32) * (images.size(3) / 32) < 2) {
    throw InvalidArgument("DB training needs two values per channel at the coarsest feature");
  }
  return detector.run(images, true);
}

Tensor evaluate_detector(TrainingDetector& detector, const Tensor& images, bool training) {
  if (training) throw InvalidArgument("DB prediction requires eval mode");
  verify_input(images);
  return detector.run(images, false).maps;
}

}  // namespace

struct PpOcrV6TinyDetTrainingImpl::Impl : TrainingDetector {
  using TrainingDetector::TrainingDetector;
};
struct PpOcrV6SmallDetTrainingImpl::Impl : TrainingDetector {
  using TrainingDetector::TrainingDetector;
};

PpOcrV6TinyDetTrainingImpl::PpOcrV6TinyDetTrainingImpl() : impl_(std::make_unique<Impl>(*this, false)) {}
PpOcrV6TinyDetTrainingImpl::~PpOcrV6TinyDetTrainingImpl() = default;
DetectionTrainingOutput PpOcrV6TinyDetTrainingImpl::forward(const Tensor& images) {
  return train_detector(*impl_, images, is_training());
}
Tensor PpOcrV6TinyDetTrainingImpl::detect(const Tensor& images) {
  return evaluate_detector(*impl_, images, is_training());
}

PpOcrV6SmallDetTrainingImpl::PpOcrV6SmallDetTrainingImpl() : impl_(std::make_unique<Impl>(*this, true)) {}
PpOcrV6SmallDetTrainingImpl::PpOcrV6SmallDetTrainingImpl(
    std::span<const std::byte> deployment_weights)
    : PpOcrV6SmallDetTrainingImpl() {
  initialize_small_detector_from_deployment(*this, deployment_weights);
}
PpOcrV6SmallDetTrainingImpl::~PpOcrV6SmallDetTrainingImpl() = default;
DetectionTrainingOutput PpOcrV6SmallDetTrainingImpl::forward(const Tensor& images) {
  return train_detector(*impl_, images, is_training());
}
Tensor PpOcrV6SmallDetTrainingImpl::detect(const Tensor& images) {
  return evaluate_detector(*impl_, images, is_training());
}

DetectionLoss ppocrv6_det_loss(const DetectionTrainingOutput& output,
                                     const DetectionTargets& targets) {
  const auto main = map_loss(output.maps, targets);
  std::array<Tensor, 3> terms;
  for (std::size_t i = 0; i < terms.size(); ++i) terms[i] = map_loss(output.auxiliary[i], targets);
  return {main + 0.2 * terms[0] + 0.3 * terms[1] + 0.4 * terms[2], main, terms};
}

DetectionLoss ppocrv6_tiny_det_loss(const DetectionTrainingOutput& output,
                                    const DetectionTargets& targets) {
  return ppocrv6_det_loss(output, targets);
}

}  // namespace jyppx::liuding::models::ocr
