// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "lcnet_training.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/vision/models/ocr/rec_training.hpp>

#include <torch/nn/modules/batchnorm.h>
#include <torch/nn/modules/conv.h>
#include <torch/nn/modules/embedding.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/normalization.h>
#include <torch/nn/init.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

namespace jyppx::liuding::models::ocr {
namespace {

constexpr std::int64_t kDim = 384;
constexpr std::int64_t kHeads = 12;
constexpr std::int64_t kMediumDim = 512;
constexpr std::int64_t kMediumHeads = 16;
constexpr std::int64_t kSteps = 40;
constexpr double kDropout = 0.1;

using detail::BackboneBlock;
using detail::ConvNorm;

enum class Layout { identity, transpose, position_slice };
struct TrainingWeight {
  const char* name;
  std::size_t offset;
  std::size_t bytes;
  Layout layout;
};
constexpr std::array<TrainingWeight, 290> kTrainingWeights{{
#include "rec_training_weights.inc"
}};
constexpr std::array<TrainingWeight, 422> kSmallTrainingWeights{{
#include "rec_small_training_weights.inc"
}};
constexpr std::array<TrainingWeight, 441> kMediumTrainingWeights{{
#include "rec_medium_training_weights.inc"
}};

void load_training_weights(torch::nn::Module& model,
                           std::span<const std::byte> weights,
                           std::size_t expected_bytes, std::string_view digest,
                           std::span<const TrainingWeight> fields,
                           std::size_t batch_counters, std::string_view capacity) {
  static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
  if (weights.size() != expected_bytes || sha256_hex(weights) != digest) {
    throw CompatibilityError("PP-OCRv6 " + std::string(capacity) +
                             " recognition training weight identity mismatch");
  }
  torch::NoGradGuard guard;
  const auto parameters = model.named_parameters();
  const auto buffers = model.named_buffers();
  if (parameters.size() + buffers.size() != fields.size() + batch_counters)
    throw InternalError("Incomplete PP-OCRv6 recognition training state inventory");
  for (const auto& field : fields) {
    const auto* destination = parameters.find(field.name);
    if (!destination) destination = buffers.find(field.name);
    if (!destination || field.offset > weights.size() ||
        field.bytes > weights.size() - field.offset) {
      throw InternalError("Invalid PP-OCRv6 recognition training weight mapping");
    }
    const auto source = weights.subspan(field.offset, field.bytes);
    if (field.layout == Layout::position_slice) {
      // Paddle's [positions,1,dim] has the same initial rows as [1,26,dim].
      if (source.size() < destination->nbytes())
        throw InternalError("Invalid PP-OCRv6 recognition position mapping");
    } else if (source.size() != destination->nbytes()) {
      throw InternalError("Invalid PP-OCRv6 recognition training tensor extent");
    }
    if (field.layout == Layout::transpose) {
      auto transposed = torch::empty({destination->size(1), destination->size(0)},
                                     destination->options());
      std::memcpy(transposed.data_ptr<float>(), source.data(), source.size());
      destination->copy_(transposed.t());
    } else {
      std::memcpy(destination->data_ptr<float>(), source.data(), destination->nbytes());
    }
  }
}

struct NrtrBlock : torch::nn::Module {
  NrtrBlock(std::int64_t dim, std::int64_t heads)
      : dim(dim), heads(heads), head_dim(dim / heads) {
    qkv = linear("self_qkv", dim, 3 * dim);
    self_output = linear("self_output", dim, dim);
    query = linear("cross_query", dim, dim);
    kv = linear("cross_kv", dim, 2 * dim);
    cross_output = linear("cross_output", dim, dim);
    fc1 = linear("fc1", dim, 4 * dim);
    fc2 = linear("fc2", 4 * dim, dim);
    norm1 = norm("norm1");
    norm2 = norm("norm2");
    norm3 = norm("norm3");
  }

  Tensor forward(const Tensor& tokens, const Tensor& memory, const Tensor& causal) {
    const auto b = tokens.size(0);
    const auto t = tokens.size(1);
    auto self = qkv(tokens).view({b, t, 3, heads, head_dim}).permute({2, 0, 3, 1, 4});
    auto hidden = norm1(tokens + dropout(self_output(attend(self[0], self[1], self[2], causal))));
    auto q = query(hidden).view({b, t, heads, head_dim}).transpose(1, 2);
    auto cross = kv(memory).view({b, memory.size(1), 2, heads, head_dim}).permute({2, 0, 3, 1, 4});
    hidden = norm2(hidden + dropout(cross_output(attend(q, cross[0], cross[1], {}))));
    return norm3(hidden + dropout(dropout(fc2(dropout(fc1(hidden).relu())))));
  }

  Tensor dropout(const Tensor& input) const { return torch::dropout(input, kDropout, is_training()); }

  static Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& causal) {
    auto score = q.matmul(k.transpose(2, 3)) * (1.0 / std::sqrt(static_cast<double>(q.size(3))));
    if (causal.defined()) score = score + causal;
    return score.softmax(-1).matmul(v).transpose(1, 2).reshape({q.size(0), q.size(2), q.size(1) * q.size(3)});
  }

  torch::nn::Linear linear(const char* name, std::int64_t in, std::int64_t out) {
    auto layer = register_module(name, torch::nn::Linear(in, out));
    torch::nn::init::xavier_normal_(layer->weight);
    torch::nn::init::zeros_(layer->bias);
    return layer;
  }

  torch::nn::LayerNorm norm(const char* name) {
    return register_module(name, torch::nn::LayerNorm(torch::nn::LayerNormOptions({dim})));
  }

  std::int64_t dim;
  std::int64_t heads;
  std::int64_t head_dim;
  torch::nn::Linear qkv{nullptr}, self_output{nullptr}, query{nullptr}, kv{nullptr};
  torch::nn::Linear cross_output{nullptr}, fc1{nullptr}, fc2{nullptr};
  torch::nn::LayerNorm norm1{nullptr}, norm2{nullptr}, norm3{nullptr};
};

struct NrtrHead {
  NrtrHead(torch::nn::Module& owner, std::int64_t channels, std::int64_t dim,
           std::int64_t heads, std::int64_t classes, bool paddle_layout)
      : paddle_layout(paddle_layout), dim(dim) {
    memory = owner.register_module("nrtr_memory", torch::nn::Linear(
        torch::nn::LinearOptions(channels, dim).bias(!paddle_layout)));
    embedding = owner.register_module("nrtr_embedding", torch::nn::Embedding(
        torch::nn::EmbeddingOptions(classes, dim).padding_idx(0)));
    torch::nn::init::normal_(embedding->weight, 0, 1.0 / std::sqrt(static_cast<double>(dim)));
    for (int layer = 0; layer < 4; ++layer) {
      decoder.push_back(owner.register_module("nrtr_layer" + std::to_string(layer),
                                               std::make_shared<NrtrBlock>(dim, heads)));
    }
    word = owner.register_module("nrtr_word", torch::nn::Linear(
        torch::nn::LinearOptions(dim, classes).bias(false)));
    torch::nn::init::xavier_normal_(word->weight);
    const auto positions = torch::arange(ppocrv6_tiny_max_label_tokens + 1, torch::kFloat32).unsqueeze(1);
    const auto exponent = torch::arange(0, dim, 2, torch::kFloat32) * (-std::log(10000.0) / dim);
    const auto omega = positions * exponent.exp();
    position = owner.register_buffer("nrtr_position",
        torch::stack({omega.sin(), omega.cos()}, -1).flatten(1).unsqueeze(0));
  }

  Tensor forward(const Tensor& pooled, const Tensor& token_ids) {
    const auto encoded = memory(pooled.transpose(1, 2));
    const auto t = token_ids.size(1);
    auto target = embedding(token_ids);
    if (paddle_layout) target.masked_fill_(token_ids.eq(0).unsqueeze(-1), 0);
    target = target * std::sqrt(static_cast<double>(dim));
    target = torch::dropout(target + position.narrow(1, 0, t), kDropout, true);
    const auto causal = torch::full({t, t}, -std::numeric_limits<float>::infinity(), pooled.options()).triu(1);
    for (auto& layer : decoder) target = layer->forward(target, encoded, causal);
    return word(target);
  }

  bool paddle_layout;
  std::int64_t dim;
  torch::nn::Linear memory{nullptr}, word{nullptr};
  torch::nn::Embedding embedding{nullptr};
  Tensor position;
  std::vector<std::shared_ptr<NrtrBlock>> decoder;
};

struct LightSvtrBlock : torch::nn::Module {
  static constexpr std::int64_t heads = 8;

  LightSvtrBlock(std::int64_t channels, std::int64_t expansion)
      : head_dim(channels / heads),
        norm1(register_module("norm1", torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({channels})))),
        norm2(register_module("norm2", torch::nn::LayerNorm(
            torch::nn::LayerNormOptions({channels})))),
        qkv(linear("qkv", channels, 3 * channels)),
        projection(linear("projection", channels, channels)),
        fc1(linear("fc1", channels, expansion * channels)),
        fc2(linear("fc2", expansion * channels, channels)) {}

  Tensor forward(const Tensor& tokens) {
    const auto packed = qkv(norm1(tokens)).reshape(
        {tokens.size(0), tokens.size(1), 3, heads, head_dim}).permute({2, 0, 3, 1, 4});
    const auto query = packed[0] * (1.0 / std::sqrt(static_cast<double>(head_dim)));
    const auto attention = dropout(query.matmul(packed[1].transpose(-2, -1)).softmax(-1));
    const auto mixed = attention.matmul(packed[2]).transpose(1, 2).reshape_as(tokens);
    const auto hidden = tokens + dropout(projection(mixed));
    return hidden + dropout(fc2(dropout(torch::silu(fc1(norm2(hidden))))));
  }

  Tensor dropout(const Tensor& input) const { return torch::dropout(input, kDropout, is_training()); }

  torch::nn::Linear linear(const char* name, std::int64_t input, std::int64_t output) {
    return register_module(name, torch::nn::Linear(input, output));
  }

  std::int64_t head_dim;
  torch::nn::LayerNorm norm1, norm2;
  torch::nn::Linear qkv, projection, fc1, fc2;
};

std::int64_t verify_targets(const RecognitionTargets& targets, std::int64_t batch,
                            std::int64_t classes) {
  const auto valid = [](const Tensor& value, int rank) {
    return value.defined() && value.dim() == rank && value.device().is_cpu() &&
           value.scalar_type() == torch::kInt64 && value.layout() == torch::kStrided;
  };
  if (batch < 1 || !valid(targets.ctc, 2) || !valid(targets.nrtr, 2) ||
      !valid(targets.lengths, 1) || targets.ctc.size(0) != batch ||
      targets.nrtr.size(0) != batch || targets.lengths.size(0) != batch ||
      targets.ctc.size(1) < 1 || targets.ctc.size(1) > ppocrv6_tiny_max_label_tokens ||
      targets.nrtr.size(1) != targets.ctc.size(1) + 2) {
    throw InvalidArgument("Invalid PP-OCRv6 recognition target tensors");
  }
  const auto lengths = targets.lengths.accessor<std::int64_t, 1>();
  const auto labels = targets.ctc.accessor<std::int64_t, 2>();
  const auto nrtr = targets.nrtr.accessor<std::int64_t, 2>();
  std::int64_t longest = 0;
  for (std::int64_t i = 0; i < batch; ++i) {
    const auto length = lengths[i];
    if (length < 1 || length > targets.ctc.size(1) || nrtr[i][0] != 2 || nrtr[i][length + 1] != 3) {
      throw InvalidArgument("Invalid PP-OCRv6 recognition target length or markers");
    }
    std::int64_t required_steps = length;
    for (std::int64_t j = 0; j < targets.ctc.size(1); ++j) {
      const auto label = labels[i][j];
      if (j < length) {
        if (label < 1 || label >= classes || nrtr[i][j + 1] != label + 3) {
          throw InvalidArgument("Invalid or inconsistent PP-OCRv6 character ID");
        }
        if (j > 0 && labels[i][j - 1] == label) ++required_steps;
      } else if (label != 0 || (j > length && nrtr[i][j + 1] != 0)) {
        throw InvalidArgument("Nonzero PP-OCRv6 target padding");
      }
    }
    if (length + 2 < targets.nrtr.size(1) && nrtr[i][targets.nrtr.size(1) - 1] != 0) {
      throw InvalidArgument("Nonzero PP-OCRv6 trailing target padding");
    }
    if (required_steps > kSteps) throw InvalidArgument("PP-OCRv6 target cannot align in 40 CTC steps");
    longest = std::max(longest, length);
  }
  return longest;
}

void verify_image(const Tensor& image, bool training) {
  if (!image.defined() || image.dim() != 4 || image.size(0) < 1 || image.size(1) != 3 ||
      image.layout() != torch::kStrided || image.scalar_type() != torch::kFloat32 ||
      image.size(3) < 5 || image.size(3) > 3200 ||
      (image.size(2) != 48 && (!training || (image.size(2) != 32 && image.size(2) != 64)))) {
    throw InvalidArgument("Invalid PP-OCRv6 recognition image tensor");
  }
}

}  // namespace

struct PpOcrV6TinyRecTrainingImpl::Impl {
  Impl(PpOcrV6TinyRecTrainingImpl& owner, PpOcrV6TinyNrtrMode nrtr_mode) {
    const auto classes = nrtr_mode == PpOcrV6TinyNrtrMode::paddle_3_7
        ? ppocrv6_tiny_paddle_3_7_nrtr_classes : ppocrv6_tiny_nrtr_classes;
    stem1 = owner.register_module("stem1", std::make_shared<ConvNorm>(
        torch::nn::Conv2dOptions(3, 24, 3).stride(2).padding(1)));
    stem2 = owner.register_module("stem2", std::make_shared<ConvNorm>(
        torch::nn::Conv2dOptions(24, 48, 3).stride(2).padding(1)));
    constexpr std::array<std::array<std::int64_t, 4>, 9> specs{{
        {48,48,1,1},{48,48,1,0},{48,96,2,0},{96,96,1,1},{96,96,1,0},
        {96,160,2,0},{160,160,1,1},{160,160,1,0},{160,160,1,0}}};
    for (const auto& spec : specs) {
      blocks.push_back(owner.register_module("block" + std::to_string(blocks.size()),
          std::make_shared<BackboneBlock>(spec[0], spec[1], spec[2], spec[3] != 0)));
    }
    guide1 = owner.register_module("guide1", torch::nn::Conv1d(
        torch::nn::Conv1dOptions(160, 160, 5).groups(160).padding(2).bias(false)));
    guide2 = owner.register_module("guide2", torch::nn::Conv1d(
        torch::nn::Conv1dOptions(160, 160, 1).bias(false)));
    norm1 = owner.register_module("guide_norm1", torch::nn::BatchNorm1d(160));
    norm2 = owner.register_module("guide_norm2", torch::nn::BatchNorm1d(160));
    ctc1 = owner.register_module("ctc1", torch::nn::Linear(160, 80));
    ctc2 = owner.register_module("ctc2", torch::nn::Linear(80, ppocrv6_tiny_rec_classes));
    nrtr.emplace(owner, 160, kDim, kHeads, classes, nrtr_mode != PpOcrV6TinyNrtrMode::legacy);
  }

  Tensor features(const Tensor& images) {
    auto hidden = stem2->forward(torch::gelu(stem1->forward(images)));
    for (auto& block : blocks) hidden = block->forward(hidden);
    return hidden;
  }

  Tensor ctc(const Tensor& pooled) {
    auto hidden = torch::hardswish(norm1(guide1(pooled)));
    hidden = torch::hardswish(norm2(guide2(hidden)));
    return ctc2(ctc1(hidden.transpose(1, 2)));
  }

  std::shared_ptr<ConvNorm> stem1, stem2;
  std::vector<std::shared_ptr<BackboneBlock>> blocks;
  torch::nn::Conv1d guide1{nullptr}, guide2{nullptr};
  torch::nn::BatchNorm1d norm1{nullptr}, norm2{nullptr};
  torch::nn::Linear ctc1{nullptr}, ctc2{nullptr};
  std::optional<NrtrHead> nrtr;
};

namespace {

enum class LightSvtrCapacity { small_capacity, medium_capacity };

struct LightSvtrRecognizer {
  LightSvtrRecognizer(torch::nn::Module& owner, LightSvtrCapacity capacity) {
    using Conv = torch::nn::Conv2dOptions;
    const auto register_conv = [&](const char* name, Conv options) {
      return owner.register_module(name, std::make_shared<ConvNorm>(options));
    };
    const bool medium = capacity == LightSvtrCapacity::medium_capacity;
    const auto stem_width = medium ? 64 : 48;
    stem1 = register_conv("stem1", Conv(3, stem_width, 3).stride(2).padding(1));
    stem2a = register_conv("stem2a", Conv(stem_width, stem_width / 2, 2));
    stem2b = register_conv("stem2b", Conv(stem_width / 2, stem_width, 2));
    stem3 = register_conv("stem3", Conv(2 * stem_width, stem_width, 3).stride(2).padding(1));
    stem4 = register_conv("stem4", Conv(stem_width, 2 * stem_width, 1));
    using BlockSpec = std::array<std::int64_t, 4>;
    constexpr std::array<BlockSpec, 13> small_blocks{{
        {96,96,1,1},{96,96,1,0},{96,96,1,0},{96,192,2,0},{192,192,1,1},
        {192,192,1,0},{192,192,1,1},{192,192,1,0},{192,192,1,1},{192,192,1,0},
        {192,384,2,0},{384,384,1,1},{384,384,1,0}}};
    constexpr std::array<BlockSpec, 14> medium_blocks{{
        {128,128,1,1},{128,256,1,0},{256,256,1,0},{256,256,1,1},
        {256,512,2,0},{512,512,1,1},{512,512,1,0},{512,512,1,1},
        {512,512,1,0},{512,512,1,1},{512,512,1,0},
        {512,768,2,0},{768,768,1,1},{768,768,1,0}}};
    const auto specs = medium ? std::span<const BlockSpec>(medium_blocks)
                              : std::span<const BlockSpec>(small_blocks);
    for (const auto& spec : specs) {
      blocks.push_back(owner.register_module("block" + std::to_string(blocks.size()),
          std::make_shared<BackboneBlock>(spec[0], spec[1], spec[2], spec[3] != 0)));
    }
    const auto width = specs.back()[1];
    const auto channels = medium ? 192 : 120;
    reduce = register_conv("ctc_reduce", Conv(width, channels, 1));
    local = register_conv("ctc_local", Conv(channels, channels, {1, 7}).groups(channels).padding({0, 3}));
    skip = register_conv("ctc_skip", Conv(width, channels, 1));
    for (std::size_t block = 0; block < svtr.size(); ++block) {
      svtr[block] = owner.register_module("ctc_block" + std::to_string(block),
                                          std::make_shared<LightSvtrBlock>(channels, medium ? 4 : 2));
    }
    norm = owner.register_module("ctc_norm",
        torch::nn::LayerNorm(torch::nn::LayerNormOptions({channels}).eps(1e-6)));
    projection = owner.register_module("ctc2", torch::nn::Linear(channels, ppocrv6_small_rec_classes));
    nrtr.emplace(owner, width, medium ? kMediumDim : kDim, medium ? kMediumHeads : kHeads,
                 ppocrv6_small_nrtr_classes, true);
  }

  Tensor features(const Tensor& images) {
    const auto pad = [](const Tensor& input) { return torch::constant_pad_nd(input, {0, 1, 0, 1}); };
    const auto first = stem1->forward(images).relu();
    const auto pooled = torch::max_pool2d(pad(first), {2, 2}, {1, 1});
    const auto branch = stem2b->forward(pad(stem2a->forward(pad(first)).relu())).relu();
    auto hidden = stem4->forward(stem3->forward(torch::cat({pooled, branch}, 1)).relu()).relu();
    for (auto& block : blocks) hidden = block->forward(hidden);
    return hidden;
  }

  Tensor ctc(const Tensor& pooled) {
    const auto reduced = torch::silu(reduce->forward(pooled));
    auto tokens = (reduced + torch::silu(local->forward(reduced))).squeeze(2).transpose(1, 2);
    for (auto& block : svtr) tokens = block->forward(tokens);
    const auto residual = torch::silu(skip->forward(pooled)).squeeze(2).transpose(1, 2);
    return projection(norm(tokens) + residual);
  }

  RecognitionTrainingOutput forward(const Tensor& images, const RecognitionTargets& targets) {
    verify_image(images, true);
    const auto steps = verify_targets(targets, images.size(0), ppocrv6_small_rec_classes) + 1;
    const auto pooled = torch::adaptive_avg_pool2d(features(images), {1, kSteps});
    const auto ids = targets.nrtr.narrow(1, 0, steps).to(images.device());
    return {ctc(pooled), nrtr->forward(pooled.squeeze(2), ids)};
  }

  Tensor recognize(const Tensor& images) {
    verify_image(images, false);
    return ctc(torch::avg_pool2d(features(images), {3, 2})).softmax(2, torch::kFloat32);
  }

  std::shared_ptr<ConvNorm> stem1, stem2a, stem2b, stem3, stem4, reduce, local, skip;
  std::vector<std::shared_ptr<BackboneBlock>> blocks;
  std::array<std::shared_ptr<LightSvtrBlock>, 2> svtr;
  torch::nn::LayerNorm norm{nullptr};
  torch::nn::Linear projection{nullptr};
  std::optional<NrtrHead> nrtr;
};

}  // namespace

struct PpOcrV6SmallRecTrainingImpl::Impl : LightSvtrRecognizer {
  explicit Impl(torch::nn::Module& owner)
      : LightSvtrRecognizer(owner, LightSvtrCapacity::small_capacity) {}
};

struct PpOcrV6MediumRecTrainingImpl::Impl : LightSvtrRecognizer {
  explicit Impl(torch::nn::Module& owner)
      : LightSvtrRecognizer(owner, LightSvtrCapacity::medium_capacity) {}
};

namespace {

template <class Dictionary>
RecognitionTargets encode_targets(const Dictionary& dictionary, std::span<const std::string> texts,
                                  std::int64_t classes) {
  const auto batch = static_cast<std::int64_t>(texts.size());
  if (batch < 1 || batch > 512) throw InvalidArgument("Invalid PP-OCRv6 target batch size");
  constexpr auto width = ppocrv6_tiny_max_label_tokens;
  RecognitionTargets result{torch::zeros({batch, width}, torch::kInt64),
                            torch::zeros({batch, width + 2}, torch::kInt64),
                            torch::zeros({batch}, torch::kInt64)};
  auto ctc = result.ctc.accessor<std::int64_t, 2>();
  auto nrtr = result.nrtr.accessor<std::int64_t, 2>();
  auto lengths = result.lengths.accessor<std::int64_t, 1>();
  for (std::int64_t i = 0; i < batch; ++i) {
    if (texts[i].size() > 4 * width) throw InvalidArgument("PP-OCRv6 text exceeds the byte budget");
    const auto ids = dictionary.encode(texts[i]);
    if (ids.empty() || ids.size() > width) throw InvalidArgument("Invalid PP-OCRv6 text length");
    lengths[i] = static_cast<std::int64_t>(ids.size());
    nrtr[i][0] = 2;
    nrtr[i][lengths[i] + 1] = 3;
    for (std::int64_t j = 0; j < lengths[i]; ++j) {
      ctc[i][j] = ids[j];
      nrtr[i][j + 1] = ids[j] + 3;
    }
  }
  verify_targets(result, batch, classes);
  return result;
}

}  // namespace

RecognitionTargets encode_recognition_targets(const PpOcrV6TinyDictionary& dictionary,
                                               std::span<const std::string> texts) {
  return encode_targets(dictionary, texts, ppocrv6_tiny_rec_classes);
}

RecognitionTargets encode_recognition_targets(const PpOcrV6SmallDictionary& dictionary,
                                               std::span<const std::string> texts) {
  return encode_targets(dictionary, texts, ppocrv6_small_rec_classes);
}

PpOcrV6TinyRecTrainingImpl::PpOcrV6TinyRecTrainingImpl()
    : PpOcrV6TinyRecTrainingImpl(PpOcrV6TinyNrtrMode::legacy) {}

PpOcrV6TinyRecTrainingImpl::PpOcrV6TinyRecTrainingImpl(PpOcrV6TinyNrtrMode nrtr_mode)
    : impl_(std::make_unique<Impl>(*this, nrtr_mode)) {}

PpOcrV6TinyRecTrainingImpl::PpOcrV6TinyRecTrainingImpl(std::span<const std::byte> paddle_weights)
    : PpOcrV6TinyRecTrainingImpl(PpOcrV6TinyNrtrMode::paddle_3_7) {
  load_training_weights(*this, paddle_weights, ppocrv6_tiny_rec_training_weights_bytes,
                        ppocrv6_tiny_rec_training_weights_sha256, kTrainingWeights, 38, "tiny");
}

PpOcrV6TinyRecTrainingImpl::~PpOcrV6TinyRecTrainingImpl() = default;

RecognitionTrainingOutput PpOcrV6TinyRecTrainingImpl::forward(
    const Tensor& images, const RecognitionTargets& targets) {
  if (!is_training()) throw InvalidArgument("PP-OCRv6 recognition training requires train mode");
  verify_image(images, true);
  const auto steps = verify_targets(targets, images.size(0), ppocrv6_tiny_rec_classes) + 1;
  const auto pooled = torch::adaptive_avg_pool2d(impl_->features(images), {1, kSteps}).squeeze(2);
  const auto ids = targets.nrtr.narrow(1, 0, steps).to(images.device());
  return {impl_->ctc(pooled), impl_->nrtr->forward(pooled, ids)};
}

Tensor PpOcrV6TinyRecTrainingImpl::recognize(const Tensor& images) {
  if (is_training()) throw InvalidArgument("PP-OCRv6 recognition inference requires eval mode");
  verify_image(images, false);
  return impl_->ctc(torch::avg_pool2d(impl_->features(images), {3, 2}).squeeze(2)).softmax(2, torch::kFloat32);
}

PpOcrV6SmallRecTrainingImpl::PpOcrV6SmallRecTrainingImpl()
    : impl_(std::make_unique<Impl>(*this)) {}

PpOcrV6SmallRecTrainingImpl::PpOcrV6SmallRecTrainingImpl(std::span<const std::byte> paddle_weights)
    : PpOcrV6SmallRecTrainingImpl() {
  load_training_weights(*this, paddle_weights, ppocrv6_small_rec_training_weights_bytes,
                        ppocrv6_small_rec_training_weights_sha256, kSmallTrainingWeights, 58, "small");
}

PpOcrV6SmallRecTrainingImpl::~PpOcrV6SmallRecTrainingImpl() = default;

RecognitionTrainingOutput PpOcrV6SmallRecTrainingImpl::forward(
    const Tensor& images, const RecognitionTargets& targets) {
  if (!is_training()) throw InvalidArgument("PP-OCRv6 recognition training requires train mode");
  return impl_->forward(images, targets);
}

Tensor PpOcrV6SmallRecTrainingImpl::recognize(const Tensor& images) {
  if (is_training()) throw InvalidArgument("PP-OCRv6 recognition inference requires eval mode");
  return impl_->recognize(images);
}

PpOcrV6MediumRecTrainingImpl::PpOcrV6MediumRecTrainingImpl()
    : impl_(std::make_unique<Impl>(*this)) {}

PpOcrV6MediumRecTrainingImpl::PpOcrV6MediumRecTrainingImpl(std::span<const std::byte> paddle_weights)
    : PpOcrV6MediumRecTrainingImpl() {
  load_training_weights(*this, paddle_weights, ppocrv6_medium_rec_training_weights_bytes,
                        ppocrv6_medium_rec_training_weights_sha256, kMediumTrainingWeights, 61, "medium");
}

PpOcrV6MediumRecTrainingImpl::~PpOcrV6MediumRecTrainingImpl() = default;

RecognitionTrainingOutput PpOcrV6MediumRecTrainingImpl::forward(
    const Tensor& images, const RecognitionTargets& targets) {
  if (!is_training()) throw InvalidArgument("PP-OCRv6 recognition training requires train mode");
  return impl_->forward(images, targets);
}

Tensor PpOcrV6MediumRecTrainingImpl::recognize(const Tensor& images) {
  if (is_training()) throw InvalidArgument("PP-OCRv6 recognition inference requires eval mode");
  return impl_->recognize(images);
}

namespace {

RecognitionLoss recognition_loss(const RecognitionTrainingOutput& output,
                                 const RecognitionTargets& targets, std::int64_t ctc_classes,
                                 std::int64_t nrtr_classes, std::int64_t alternate_nrtr_classes) {
  const auto& ctc = output.ctc_logits;
  const auto& nrtr = output.nrtr_logits;
  if (!ctc.defined() || ctc.dim() != 3 || ctc.size(1) != kSteps ||
      ctc.size(2) != ctc_classes || ctc.scalar_type() != torch::kFloat32 ||
      !nrtr.defined() || nrtr.dim() != 3 || nrtr.size(0) != ctc.size(0) ||
      (nrtr.size(2) != nrtr_classes && nrtr.size(2) != alternate_nrtr_classes) ||
      nrtr.scalar_type() != torch::kFloat32 ||
      nrtr.device() != ctc.device()) {
    throw InvalidArgument("Invalid PP-OCRv6 recognition logits");
  }
  const auto steps = verify_targets(targets, ctc.size(0), ctc_classes) + 1;
  if (nrtr.size(1) != steps) throw InvalidArgument("PP-OCRv6 NRTR length mismatch");
  const auto input_lengths = torch::full({ctc.size(0)}, kSteps, torch::kInt64);
  const auto ctc_loss = torch::ctc_loss(
      ctc.log_softmax(2).transpose(0, 1), targets.ctc.to(ctc.device()),
      input_lengths, targets.lengths, 0, at::Reduction::None, false).mean();
  const auto labels = targets.nrtr.narrow(1, 1, steps).to(nrtr.device());
  const auto log_prob = nrtr.log_softmax(2);
  const auto chosen = log_prob.gather(2, labels.unsqueeze(2)).squeeze(2);
  const auto other = log_prob.sum(2) - chosen;
  const auto nrtr_loss = (-0.9 * chosen - (0.1 / (nrtr.size(2) - 1)) * other)
                             .masked_select(labels != 0).mean();
  return {ctc_loss + nrtr_loss, ctc_loss, nrtr_loss};
}

}  // namespace

RecognitionLoss ppocrv6_tiny_rec_loss(const RecognitionTrainingOutput& output,
                                     const RecognitionTargets& targets) {
  return recognition_loss(output, targets, ppocrv6_tiny_rec_classes, ppocrv6_tiny_nrtr_classes,
                          ppocrv6_tiny_paddle_3_7_nrtr_classes);
}

RecognitionLoss ppocrv6_small_rec_loss(const RecognitionTrainingOutput& output,
                                      const RecognitionTargets& targets) {
  return recognition_loss(output, targets, ppocrv6_small_rec_classes, ppocrv6_small_nrtr_classes,
                          ppocrv6_small_nrtr_classes);
}

RecognitionLoss ppocrv6_medium_rec_loss(const RecognitionTrainingOutput& output,
                                       const RecognitionTargets& targets) {
  return recognition_loss(output, targets, ppocrv6_medium_rec_classes, ppocrv6_medium_nrtr_classes,
                          ppocrv6_medium_nrtr_classes);
}

}  // namespace jyppx::liuding::models::ocr
