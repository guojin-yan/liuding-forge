// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "detector_intracl.hpp"
#include "lcnet_deploy.hpp"
#include "lcnet_training.hpp"
#ifdef JYPPX_OCR_DB_HIP
#include "db_upsample.hpp"
#endif

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/models/ocr/det_training.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_medium_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_small_det.hpp>

#include <set>

namespace jyppx::liuding::models::ocr {
namespace {

using detail::BackboneBlock;
using detail::ConvNorm;
using ConvOptions = torch::nn::Conv2dOptions;
using TransposeOptions = torch::nn::ConvTranspose2dOptions;
using detail::MediumDetPaddleIds;

struct DetectorTransfer {
  DetectorTransfer(torch::nn::Module& training, const torch::nn::Module& deployment)
      : source_parameters(deployment.named_parameters()), source_buffers(deployment.named_buffers()),
        parameters(training.named_parameters()), buffers(training.named_buffers()) {}

  torch::NoGradGuard guard;
  torch::OrderedDict<std::string, Tensor> source_parameters, source_buffers, parameters, buffers;
  std::set<std::string> consumed, initialized;

  const Tensor& state(const std::string& name) {
    const auto* field = parameters.find(name);
    if (!field) field = buffers.find(name);
    if (!field || !initialized.insert(name).second)
      throw InternalError("Invalid PP-OCRv6 detector destination: " + name);
    return *field;
  }

  static void copy(const Tensor& destination, const Tensor& value) {
    if (destination.sizes() != value.sizes() || destination.scalar_type() != value.scalar_type())
      throw InternalError("PP-OCRv6 detector transfer tensor extent mismatch");
    destination.copy_(value);
  }

  void transfer(const std::string& to, const std::string& from) {
    const auto* value = source_parameters.find(from);
    if (!value) value = source_buffers.find(from);
    if (!value || !consumed.insert(from).second)
      throw InternalError("Invalid PP-OCRv6 detector source: " + from);
    copy(state(to), *value);
  }

  void initialize_norm(const std::string& name) {
    // The new BN has an eval scale of one with LibTorch's default epsilon.
    state(name + ".weight").fill_(1.F);
    state(name + ".running_mean").zero_();
    state(name + ".running_var").fill_(1.F - 1e-5F);
    state(name + ".num_batches_tracked").zero_();
  }

  static std::string layer(int id) { return "conv2d_" + std::to_string(id); }

  void fused(const std::string& name, int id) {
    transfer(name + ".conv.weight", layer(id) + ".weight");
    transfer(name + ".norm.bias", layer(id) + ".bias");
    initialize_norm(name + ".norm");
  }

  void quiet_branch(const std::string& name) {
    state(name + ".conv.weight").zero_();
    state(name + ".norm.bias").zero_();
    initialize_norm(name + ".norm");
  }

  void biased(const std::string& to, const std::string& from) {
    transfer(to + ".weight", from + ".weight");
    transfer(to + ".bias", from + ".bias");
  }

  void backbone(int stem_id, const std::array<detail::BlockSpec, 13>& blocks) {
    constexpr std::array stem{"stem_first", "stem_reduce", "stem_expand", "stem_mix", "stem_output"};
    for (std::size_t i = 0; i < stem.size(); ++i) fused(stem[i], stem_id + static_cast<int>(i));
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      const auto& block = blocks[i];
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
  }

  void heads(int id) {
    fused("main.shrink.first", id);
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
  }

  void require_complete() const {
    if (consumed.size() != source_parameters.size() + source_buffers.size() ||
        initialized.size() != parameters.size() + buffers.size())
      throw InternalError("Incomplete PP-OCRv6 detector transfer");
  }
};

void initialize_small_detector_from_deployment(
    torch::nn::Module& training, std::span<const std::byte> weights) {
  const PpOcrV6SmallDet deployment(weights);
  DetectorTransfer transfer(training, *deployment);
  transfer.backbone(112, detail::kSmallDetBlocks);
  for (int i = 0; i < 4; ++i) {
    const auto name = "pyramid" + std::to_string(i);
    const auto lateral = 64 + 10 * i;
    const auto output = lateral + 7;
    transfer.transfer(name + ".lateral.project.weight", transfer.layer(lateral) + ".weight");
    transfer.biased(name + ".lateral.reduce", transfer.layer(lateral + 1));
    transfer.biased(name + ".lateral.expand", transfer.layer(lateral + 2));
    transfer.fused(name + ".origin", 166 + i);
    for (const auto* branch : {".local", ".dilated", ".dilated_wide"})
      transfer.quiet_branch(name + branch);
    transfer.transfer(name + ".output.project.weight", transfer.layer(output) + ".weight");
    transfer.biased(name + ".output.reduce", transfer.layer(output + 1));
    transfer.biased(name + ".output.expand", transfer.layer(output + 2));
  }
  transfer.heads(170);
  transfer.require_complete();
}

constexpr std::array<std::array<int, 2>, 4> kMediumDilatedBranches{{
    {5, 1}, {5, 2}, {3, 3}, {3, 4},
}};

std::string branch_name(int kernel, int dilation) {
  return "dilated_" + std::to_string(kernel) + "_" + std::to_string(dilation);
}

void initialize_medium_detector_from_deployment(
    torch::nn::Module& training, std::span<const std::byte> weights) {
  const PpOcrV6MediumDet deployment(weights);
  DetectorTransfer transfer(training, *deployment);
  transfer.backbone(MediumDetPaddleIds::stem, detail::kMediumDetBlocks);
  const auto projection = [&](const std::string& name, int id) {
    transfer.fused(name + ".origin", id);
    transfer.fused(name + ".pointwise", id + 1);
    for (const auto& [kernel, dilation] : kMediumDilatedBranches)
      transfer.quiet_branch(name + "." + branch_name(kernel, dilation));
  };
  for (int i = 0; i < 4; ++i) {
    const auto name = "pyramid" + std::to_string(i);
    transfer.transfer(name + ".lateral.weight",
                      transfer.layer(MediumDetPaddleIds::lateral[i]) + ".weight");
    projection(name + ".input_projection", MediumDetPaddleIds::input_projection(i));
    projection(name + ".output_projection", MediumDetPaddleIds::output_projection(i));
    // Reuse the deployed convolution names and ordering for the unfused IntraCL state.
    const auto intracl = "intracl" + std::to_string(i);
    for (int offset = 0; offset < 11; ++offset) {
      const auto from = transfer.layer(MediumDetPaddleIds::intracl(i) + offset);
      transfer.biased(intracl + "." + from, from);
    }
    const auto norm = "batch_norm2d_" + std::to_string(MediumDetPaddleIds::intracl_norm(i));
    for (const auto* key : {".weight", ".bias", ".running_mean", ".running_var", ".num_batches_tracked"})
      transfer.transfer(intracl + ".norm" + key, norm + key);
    if (i != 0)
      transfer.transfer(name + ".downsample.weight",
                        transfer.layer(MediumDetPaddleIds::downsample(i - 1)) + ".weight");
  }
  transfer.heads(MediumDetPaddleIds::head);
  transfer.require_complete();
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
    const auto features = activate(norm(up1(activate(first->forward(input)))));
#ifdef JYPPX_OCR_DB_HIP
    if (is_training()) {
      auto map = detail::try_db_upsample(features, up2->weight, up2->bias);
      if (map.defined()) return map.sigmoid();
    }
#endif
    return up2(features).sigmoid();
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

struct DbSupervision {
  Tensor inverse_shrink;
  Tensor alpha;
  Tensor masked_foreground;
  Tensor shrink_denominator;
  Tensor threshold_denominator;
};

Tensor dice_focal(const Tensor& predicted, const Tensor& target, const Tensor& mask,
                  const DbSupervision* shared) {
  constexpr auto eps = 1e-6;
  const auto dice = 1 - 2 * (predicted * target * mask).sum() /
      ((predicted * mask).sum() +
       (shared ? shared->masked_foreground : (target * mask).sum()) + eps);
  const auto probability = predicted.clamp(eps, 1 - eps);
  const auto logits = (probability / (1 - probability)).log();
  const auto prob = logits.sigmoid();
  const auto pt = target * prob +
      (shared ? shared->inverse_shrink : 1 - target) * (1 - prob);
  const auto alpha = shared ? shared->alpha : target * 0.25 + (1 - target) * 0.75;
  const auto bce = torch::binary_cross_entropy_with_logits(
      logits, target, {}, {}, at::Reduction::None);
  // The pinned Paddle CPU kernel uses asymmetric branches at logit zero.
  // The zero-valued term reproduces its chosen derivative at that point.
  const auto focal_bce = bce - torch::where(logits == 0, logits, 0);
  return dice + (focal_bce * (1 - pt).pow(2.5) * alpha * mask).sum() /
      (shared ? shared->shrink_denominator : mask.sum() + eps);
}

Tensor map_loss(const Tensor& maps, const DetectionTargets& targets,
                DbSupervision* shared) {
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
  // Populate only after validating the first head. All heads still validate
  // their own shape, dtype and device before using these tensors.
  if (shared && !shared->inverse_shrink.defined()) {
    shared->inverse_shrink = 1 - targets.shrink;
    shared->alpha = targets.shrink * 0.25 + shared->inverse_shrink * 0.75;
    shared->masked_foreground = (targets.shrink * targets.shrink_mask).sum();
    shared->shrink_denominator = targets.shrink_mask.sum() + 1e-6;
    shared->threshold_denominator = targets.threshold_mask.sum() + 1e-6;
  }
  const auto threshold = ((maps.select(1, 1) - targets.threshold).abs() * targets.threshold_mask)
      .sum() / (shared ? shared->threshold_denominator : targets.threshold_mask.sum() + 1e-6);
  return 5 * dice_focal(shrink, targets.shrink, targets.shrink_mask, shared) +
         10 * threshold + dice_focal(maps.select(1, 2), targets.shrink, targets.shrink_mask, shared);
}

using StageWidths = std::array<std::int64_t, 4>;

std::array<std::int64_t, 2> spatial_size(const Tensor& value) {
  return {value.size(2), value.size(3)};
}

struct DetectorBackbone {
  DetectorBackbone(torch::nn::Module& module, std::int64_t stem_width,
                   const StageWidths& stage_widths) {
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
  }

  template <class Project>
  std::array<Tensor, 4> forward(const Tensor& images, Project project) {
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
        lateral[stage] = project(stage, x);
        ++stage;
      }
    }
    return lateral;
  }
  std::shared_ptr<ConvNorm> first, reduce, expand, mix, output;
  std::array<std::shared_ptr<BackboneBlock>, 13> backbone;
};

struct DetectionHeads {
  void bind(torch::nn::Module& module, std::int64_t width) {
    main = module.register_module("main", std::make_shared<DbHead>(width));
    for (std::size_t i = 0; i < aux.size(); ++i)
      aux[i] = module.register_module("aux_p" + std::to_string(4 - i), std::make_shared<DbHead>(width));
  }

  DetectionTrainingOutput forward(const Tensor& features, const std::array<Tensor, 4>& lateral,
                                  bool training) {
    DetectionTrainingOutput result{main->forward(features), {}};
    if (training) {
      for (std::size_t i = 0; i < aux.size(); ++i) {
        const auto stage = 2 - i;
        const auto feature = stage == 0 ? lateral[0] :
            torch::upsample_bilinear2d(lateral[stage], spatial_size(lateral[0]), false);
        result.auxiliary[i] = aux[i]->forward(feature);
      }
    }
    return result;
  }
  std::shared_ptr<DbHead> main;
  std::array<std::shared_ptr<DbHead>, 3> aux;
};

struct TrainingDetector {
  TrainingDetector(torch::nn::Module& module, bool small_capacity)
      : TrainingDetector(module, small_capacity,
                         small_capacity ? StageWidths{48, 96, 192, 384}
                                        : StageWidths{32, 48, 64, 160}) {}

  TrainingDetector(torch::nn::Module& module, bool small_capacity, const StageWidths& widths)
      : backbone(module, small_capacity ? 24 : 16, widths) {
    const auto pyramid_width = small_capacity ? 96 : 64;
    for (std::size_t i = 0; i < levels.size(); ++i) {
      levels[i] = module.register_module("pyramid" + std::to_string(i),
          std::make_shared<PyramidBlock>(widths[i], pyramid_width, small_capacity));
    }
    heads.bind(module, pyramid_width);
  }

  DetectionTrainingOutput run(const Tensor& images, bool training) {
    auto lateral = backbone.forward(images, [&](std::size_t stage, const Tensor& value) {
      return levels[stage]->lateral->forward(value);
    });
    for (std::size_t i = lateral.size() - 1; i > 0; --i) {
      lateral[i - 1] = lateral[i - 1] + torch::upsample_nearest2d(lateral[i], spatial_size(lateral[i - 1]));
    }
    std::vector<Tensor> pyramid;
    for (std::size_t i = levels.size(); i-- > 0;) {
      const auto projected = levels[i]->forward(lateral[i]);
      pyramid.push_back(i == 0 ? projected : torch::upsample_nearest2d(projected, spatial_size(lateral[0])));
    }
    return heads.forward(torch::cat(pyramid, 1), lateral, training);
  }
  DetectorBackbone backbone;
  std::array<std::shared_ptr<PyramidBlock>, 4> levels;
  DetectionHeads heads;
};

struct LargeKernelTrainingProjection : torch::nn::Module {
  explicit LargeKernelTrainingProjection(std::int64_t channels) {
    const auto bind = [&](const std::string& name, int kernel, int dilation) {
      return register_module(name, std::make_shared<ConvNorm>(
          ConvOptions(channels, channels, kernel).groups(channels).dilation(dilation)
              .padding(dilation * (kernel - 1) / 2)));
    };
    origin = bind("origin", 9, 1);
    for (std::size_t i = 0; i < dilated.size(); ++i) {
      const auto [kernel, dilation] = kMediumDilatedBranches[i];
      dilated[i] = bind(branch_name(kernel, dilation), kernel, dilation);
    }
    pointwise = register_module("pointwise", std::make_shared<ConvNorm>(ConvOptions(channels, 64, 1)));
  }

  Tensor forward(const Tensor& input) {
    auto result = origin->forward(input);
    for (auto& branch : dilated) result = result + branch->forward(input);
    return pointwise->forward(result);
  }

  std::shared_ptr<ConvNorm> origin, pointwise;
  std::array<std::shared_ptr<ConvNorm>, kMediumDilatedBranches.size()> dilated;
};

struct MediumPyramidLevel : torch::nn::Module {
  MediumPyramidLevel(std::int64_t channels, bool has_finer_level)
      : lateral(register_module("lateral", torch::nn::Conv2d(ConvOptions(channels, 256, 1).bias(false)))),
        input_projection(register_module("input_projection", std::make_shared<LargeKernelTrainingProjection>(256))),
        output_projection(register_module("output_projection", std::make_shared<LargeKernelTrainingProjection>(64))) {
    if (has_finer_level)
      downsample = register_module("downsample", torch::nn::Conv2d(ConvOptions(64, 64, 3).stride(2).padding(1).bias(false)));
  }

  torch::nn::Conv2d lateral, downsample{nullptr};
  std::shared_ptr<LargeKernelTrainingProjection> input_projection, output_projection;
};

struct TrainingIntraCl : torch::nn::Module, detail::IntraCl {
  explicit TrainingIntraCl(int first_convolution) {
    bind_convolutions([&](const std::string&, int offset, ConvOptions options) {
      return register_module(DetectorTransfer::layer(first_convolution + offset), torch::nn::Conv2d(options));
    });
    norm = register_module("norm", torch::nn::BatchNorm2d(64));
  }
};

struct MediumTrainingDetector {
  static constexpr StageWidths widths{128, 256, 512, 896};
  explicit MediumTrainingDetector(torch::nn::Module& module) : backbone(module, 64, widths) {
    for (std::size_t i = 0; i < levels.size(); ++i) {
      const auto stage = std::to_string(i);
      levels[i] = module.register_module("pyramid" + stage,
          std::make_shared<MediumPyramidLevel>(widths[i], i != 0));
      context[i] = module.register_module("intracl" + stage,
          std::make_shared<TrainingIntraCl>(MediumDetPaddleIds::intracl(static_cast<int>(i))));
    }
    heads.bind(module, 256);
  }

  DetectionTrainingOutput run(const Tensor& images, bool training) {
    auto lateral = backbone.forward(images, [&](std::size_t stage, const Tensor& value) {
      return levels[stage]->lateral(value);
    });
    std::array<Tensor, 4> pyramid;
    for (std::size_t i = lateral.size() - 1; i > 0; --i) {
      lateral[i - 1] = lateral[i - 1] + torch::upsample_nearest2d(lateral[i], spatial_size(lateral[i - 1]));
      pyramid[i] = levels[i]->input_projection->forward(lateral[i]);
    }
    pyramid[0] = levels[0]->input_projection->forward(lateral[0]);
    for (std::size_t i = 1; i < pyramid.size(); ++i)
      pyramid[i] = pyramid[i] + levels[i]->downsample(pyramid[i - 1]);
    for (std::size_t i = 0; i < pyramid.size(); ++i) {
      pyramid[i] = context[i]->forward(levels[i]->output_projection->forward(pyramid[i]));
      if (i != 0) pyramid[i] = torch::upsample_nearest2d(pyramid[i], spatial_size(pyramid[0]));
    }
    return heads.forward(torch::cat({pyramid[3], pyramid[2], pyramid[1], pyramid[0]}, 1),
                         lateral, training);
  }

  DetectorBackbone backbone;
  std::array<std::shared_ptr<MediumPyramidLevel>, 4> levels;
  std::array<std::shared_ptr<TrainingIntraCl>, 4> context;
  DetectionHeads heads;
};

template <class Detector>
DetectionTrainingOutput train_detector(Detector& detector, const Tensor& images,
                                        bool training) {
  if (!training) throw InvalidArgument("DB training requires train mode");
  verify_input(images);
  if (images.size(0) * (images.size(2) / 32) * (images.size(3) / 32) < 2) {
    throw InvalidArgument("DB training needs two values per channel at the coarsest feature");
  }
  return detector.run(images, true);
}

template <class Detector>
Tensor evaluate_detector(Detector& detector, const Tensor& images, bool training) {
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
struct PpOcrV6MediumDetTrainingImpl::Impl : MediumTrainingDetector {
  using MediumTrainingDetector::MediumTrainingDetector;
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

PpOcrV6MediumDetTrainingImpl::PpOcrV6MediumDetTrainingImpl() : impl_(std::make_unique<Impl>(*this)) {}
PpOcrV6MediumDetTrainingImpl::PpOcrV6MediumDetTrainingImpl(std::span<const std::byte> deployment_weights)
    : PpOcrV6MediumDetTrainingImpl() {
  initialize_medium_detector_from_deployment(*this, deployment_weights);
}
PpOcrV6MediumDetTrainingImpl::~PpOcrV6MediumDetTrainingImpl() = default;
DetectionTrainingOutput PpOcrV6MediumDetTrainingImpl::forward(const Tensor& images) {
  return train_detector(*impl_, images, is_training());
}
Tensor PpOcrV6MediumDetTrainingImpl::detect(const Tensor& images) {
  return evaluate_detector(*impl_, images, is_training());
}

DetectionLoss ppocrv6_det_loss(const DetectionTrainingOutput& output,
                                     const DetectionTargets& targets) {
  const auto reusable = [](const Tensor& tensor) {
    return tensor.defined() && tensor.layout() == torch::kStrided &&
           tensor.is_contiguous() && !tensor.requires_grad();
  };
  DbSupervision supervision;
  auto* shared = reusable(targets.shrink) && reusable(targets.shrink_mask) &&
                         reusable(targets.threshold) && reusable(targets.threshold_mask)
                     ? &supervision : nullptr;
  const auto main = map_loss(output.maps, targets, shared);
  std::array<Tensor, 3> terms;
  for (std::size_t i = 0; i < terms.size(); ++i)
    terms[i] = map_loss(output.auxiliary[i], targets, shared);
  return {main + 0.2 * terms[0] + 0.3 * terms[1] + 0.4 * terms[2], main, terms};
}

DetectionLoss ppocrv6_tiny_det_loss(const DetectionTrainingOutput& output,
                                    const DetectionTargets& targets) {
  return ppocrv6_det_loss(output, targets);
}

}  // namespace jyppx::liuding::models::ocr
