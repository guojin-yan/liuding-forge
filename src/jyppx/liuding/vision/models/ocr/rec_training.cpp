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
#include <vector>

namespace jyppx::liuding::models::ocr {
namespace {

constexpr std::int64_t kDim = 384;
constexpr std::int64_t kHeads = 12;
constexpr std::int64_t kHeadDim = kDim / kHeads;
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

void load_training_weights(torch::nn::Module& model,
                           std::span<const std::byte> weights) {
  static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
  if (weights.size() != ppocrv6_tiny_rec_training_weights_bytes ||
      sha256_hex(weights) != ppocrv6_tiny_rec_training_weights_sha256) {
    throw CompatibilityError("PP-OCRv6 tiny recognition training weight identity mismatch");
  }
  torch::NoGradGuard guard;
  const auto parameters = model.named_parameters();
  const auto buffers = model.named_buffers();
  if (parameters.size() + buffers.size() != kTrainingWeights.size() + 38)
    throw InternalError("Incomplete PP-OCRv6 recognition training state inventory");
  for (const auto& field : kTrainingWeights) {
    const auto* destination = parameters.find(field.name);
    if (!destination) destination = buffers.find(field.name);
    if (!destination || field.offset > weights.size() ||
        field.bytes > weights.size() - field.offset) {
      throw InternalError("Invalid PP-OCRv6 recognition training weight mapping");
    }
    const auto source = weights.subspan(field.offset, field.bytes);
    if (field.layout == Layout::position_slice) {
      // Paddle stores [positions,1,384], so the first 26 rows have the same
      // contiguous representation as the native [1,26,384] buffer.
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
  NrtrBlock() {
    qkv = linear("self_qkv", kDim, 3 * kDim);
    self_output = linear("self_output", kDim, kDim);
    query = linear("cross_query", kDim, kDim);
    kv = linear("cross_kv", kDim, 2 * kDim);
    cross_output = linear("cross_output", kDim, kDim);
    fc1 = linear("fc1", kDim, 4 * kDim);
    fc2 = linear("fc2", 4 * kDim, kDim);
    norm1 = norm("norm1");
    norm2 = norm("norm2");
    norm3 = norm("norm3");
  }

  Tensor forward(const Tensor& tokens, const Tensor& memory, const Tensor& causal) {
    const auto b = tokens.size(0);
    const auto t = tokens.size(1);
    auto self = qkv(tokens).view({b, t, 3, kHeads, kHeadDim}).permute({2, 0, 3, 1, 4});
    auto hidden = norm1(tokens + dropout(self_output(attend(self[0], self[1], self[2], causal))));
    auto q = query(hidden).view({b, t, kHeads, kHeadDim}).transpose(1, 2);
    auto cross = kv(memory).view({b, memory.size(1), 2, kHeads, kHeadDim}).permute({2, 0, 3, 1, 4});
    hidden = norm2(hidden + dropout(cross_output(attend(q, cross[0], cross[1], {}))));
    return norm3(hidden + dropout(dropout(fc2(dropout(fc1(hidden).relu())))));
  }

  Tensor dropout(const Tensor& input) const { return torch::dropout(input, kDropout, is_training()); }

  static Tensor attend(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& causal) {
    auto score = q.matmul(k.transpose(2, 3)) * (1.0 / std::sqrt(static_cast<double>(kHeadDim)));
    if (causal.defined()) score = score + causal;
    return score.softmax(-1).matmul(v).transpose(1, 2).reshape({q.size(0), q.size(2), kDim});
  }

  torch::nn::Linear linear(const char* name, std::int64_t in, std::int64_t out) {
    auto layer = register_module(name, torch::nn::Linear(in, out));
    torch::nn::init::xavier_normal_(layer->weight);
    torch::nn::init::zeros_(layer->bias);
    return layer;
  }

  torch::nn::LayerNorm norm(const char* name) {
    return register_module(name, torch::nn::LayerNorm(torch::nn::LayerNormOptions({kDim})));
  }

  torch::nn::Linear qkv{nullptr}, self_output{nullptr}, query{nullptr}, kv{nullptr};
  torch::nn::Linear cross_output{nullptr}, fc1{nullptr}, fc2{nullptr};
  torch::nn::LayerNorm norm1{nullptr}, norm2{nullptr}, norm3{nullptr};
};

std::int64_t verify_targets(const RecognitionTargets& targets, std::int64_t batch) {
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
        if (label < 1 || label >= ppocrv6_tiny_rec_classes || nrtr[i][j + 1] != label + 3) {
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
  Impl(PpOcrV6TinyRecTrainingImpl& owner, PpOcrV6TinyNrtrMode nrtr_mode)
      : paddle_nrtr(nrtr_mode != PpOcrV6TinyNrtrMode::legacy) {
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
    memory = owner.register_module("nrtr_memory", torch::nn::Linear(
        torch::nn::LinearOptions(160, kDim).bias(!paddle_nrtr)));
    embedding = owner.register_module("nrtr_embedding", torch::nn::Embedding(
        torch::nn::EmbeddingOptions(classes, kDim).padding_idx(0)));
    torch::nn::init::normal_(embedding->weight, 0, 1.0 / std::sqrt(static_cast<double>(kDim)));
    for (int layer = 0; layer < 4; ++layer) {
      decoder.push_back(owner.register_module("nrtr_layer" + std::to_string(layer),
                                               std::make_shared<NrtrBlock>()));
    }
    word = owner.register_module("nrtr_word", torch::nn::Linear(
        torch::nn::LinearOptions(kDim, classes).bias(false)));
    torch::nn::init::xavier_normal_(word->weight);
    const auto positions = torch::arange(ppocrv6_tiny_max_label_tokens + 1, torch::kFloat32).unsqueeze(1);
    const auto exponent = torch::arange(0, kDim, 2, torch::kFloat32) * (-std::log(10000.0) / kDim);
    const auto omega = positions * exponent.exp();
    position = owner.register_buffer("nrtr_position",
        torch::stack({omega.sin(), omega.cos()}, -1).flatten(1).unsqueeze(0));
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

  Tensor nrtr(const Tensor& pooled, const Tensor& token_ids) {
    const auto encoded = memory(pooled.transpose(1, 2));
    const auto t = token_ids.size(1);
    auto target = embedding(token_ids);
    if (paddle_nrtr) target.masked_fill_(token_ids.eq(0).unsqueeze(-1), 0);
    target = target * std::sqrt(static_cast<double>(kDim));
    target = torch::dropout(target + position.narrow(1, 0, t), kDropout, true);
    const auto causal = torch::full({t, t}, -std::numeric_limits<float>::infinity(), pooled.options()).triu(1);
    for (auto& layer : decoder) target = layer->forward(target, encoded, causal);
    return word(target);
  }

  const bool paddle_nrtr;
  std::shared_ptr<ConvNorm> stem1, stem2;
  std::vector<std::shared_ptr<BackboneBlock>> blocks;
  torch::nn::Conv1d guide1{nullptr}, guide2{nullptr};
  torch::nn::BatchNorm1d norm1{nullptr}, norm2{nullptr};
  torch::nn::Linear ctc1{nullptr}, ctc2{nullptr}, memory{nullptr}, word{nullptr};
  torch::nn::Embedding embedding{nullptr};
  Tensor position;
  std::vector<std::shared_ptr<NrtrBlock>> decoder;
};

RecognitionTargets encode_recognition_targets(const PpOcrV6TinyDictionary& dictionary,
                                              std::span<const std::string> texts) {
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
  verify_targets(result, batch);
  return result;
}

PpOcrV6TinyRecTrainingImpl::PpOcrV6TinyRecTrainingImpl()
    : PpOcrV6TinyRecTrainingImpl(PpOcrV6TinyNrtrMode::legacy) {}

PpOcrV6TinyRecTrainingImpl::PpOcrV6TinyRecTrainingImpl(PpOcrV6TinyNrtrMode nrtr_mode)
    : impl_(std::make_unique<Impl>(*this, nrtr_mode)) {}

PpOcrV6TinyRecTrainingImpl::PpOcrV6TinyRecTrainingImpl(std::span<const std::byte> paddle_weights)
    : PpOcrV6TinyRecTrainingImpl(PpOcrV6TinyNrtrMode::paddle_3_7) {
  load_training_weights(*this, paddle_weights);
}

PpOcrV6TinyRecTrainingImpl::~PpOcrV6TinyRecTrainingImpl() = default;

RecognitionTrainingOutput PpOcrV6TinyRecTrainingImpl::forward(
    const Tensor& images, const RecognitionTargets& targets) {
  if (!is_training()) throw InvalidArgument("PP-OCRv6 recognition training requires train mode");
  verify_image(images, true);
  const auto steps = verify_targets(targets, images.size(0)) + 1;
  const auto pooled = torch::adaptive_avg_pool2d(impl_->features(images), {1, kSteps}).squeeze(2);
  const auto ids = targets.nrtr.narrow(1, 0, steps).to(images.device());
  return {impl_->ctc(pooled), impl_->nrtr(pooled, ids)};
}

Tensor PpOcrV6TinyRecTrainingImpl::recognize(const Tensor& images) {
  if (is_training()) throw InvalidArgument("PP-OCRv6 recognition inference requires eval mode");
  verify_image(images, false);
  return impl_->ctc(torch::avg_pool2d(impl_->features(images), {3, 2}).squeeze(2)).softmax(2, torch::kFloat32);
}

RecognitionLoss ppocrv6_tiny_rec_loss(const RecognitionTrainingOutput& output,
                                     const RecognitionTargets& targets) {
  const auto& ctc = output.ctc_logits;
  const auto& nrtr = output.nrtr_logits;
  if (!ctc.defined() || ctc.dim() != 3 || ctc.size(1) != kSteps ||
      ctc.size(2) != ppocrv6_tiny_rec_classes || ctc.scalar_type() != torch::kFloat32 ||
      !nrtr.defined() || nrtr.dim() != 3 || nrtr.size(0) != ctc.size(0) ||
      (nrtr.size(2) != ppocrv6_tiny_nrtr_classes &&
       nrtr.size(2) != ppocrv6_tiny_paddle_3_7_nrtr_classes) ||
      nrtr.scalar_type() != torch::kFloat32 ||
      nrtr.device() != ctc.device()) {
    throw InvalidArgument("Invalid PP-OCRv6 recognition logits");
  }
  const auto steps = verify_targets(targets, ctc.size(0)) + 1;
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

}  // namespace jyppx::liuding::models::ocr
