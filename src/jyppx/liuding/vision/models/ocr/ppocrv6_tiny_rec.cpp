// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "lcnet_deploy.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_rec.hpp>
#include <jyppx/liuding/vision/models/ocr/rec_training.hpp>

#include <torch/nn/modules/conv.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace jyppx::liuding::models::ocr {
namespace {

constexpr std::string_view kPaddleSha =
    "bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57";
constexpr std::string_view kDictionarySha =
    "c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd";
constexpr std::size_t kPaddleSize = 4420410;
constexpr std::size_t kPaddleTensors = 90;
using detail::BoundState;
using detail::make_conv;

void verify_images(const Tensor& images) {
  if (!images.defined() || images.dim() != 4 || images.size(0) < 1 ||
      images.size(1) != 3 || images.size(2) != 48 || images.size(3) < 5 ||
      images.size(3) > 3200 || images.scalar_type() != torch::kFloat32 ||
      images.layout() != torch::kStrided) {
    throw InvalidArgument(
        "PP-OCRv6 tiny requires FP32 [B,3,48,W], W in [5,3200]");
  }
}



struct InferenceNorm final : torch::nn::Module {
  explicit InferenceNorm(std::int64_t channels) {
    const auto options = torch::TensorOptions().dtype(torch::kFloat32);
    weight = register_parameter("weight", torch::empty({channels}, options));
    bias = register_parameter("bias", torch::empty({channels}, options));
    mean = register_buffer("running_mean", torch::empty({channels}, options));
    variance =
        register_buffer("running_var", torch::empty({channels}, options));
  }

  Tensor forward(const Tensor& input) const {
    return torch::batch_norm(input, weight, bias, mean, variance, false, 0.1,
                             1e-5, false);
  }

  Tensor weight, bias, mean, variance;
};

std::shared_ptr<InferenceNorm> make_norm(torch::nn::Module& module,
                                         BoundState& state, std::string name,
                                         std::int64_t channels) {
  auto norm =
      module.register_module(name, std::make_shared<InferenceNorm>(channels));
  state.emplace(name + ".b_0", norm->bias);
  state.emplace(name + ".w_0", norm->weight);
  state.emplace(name + ".w_1", norm->mean);
  state.emplace(name + ".w_2", norm->variance);
  return norm;
}

struct Projection final : torch::nn::Module {
  Projection(std::int64_t inputs, std::int64_t outputs) {
    const auto options = torch::TensorOptions().dtype(torch::kFloat32);
    weight =
        register_parameter("weight", torch::empty({inputs, outputs}, options));
    bias = register_parameter("bias", torch::empty({outputs}, options));
  }

  Tensor forward(const Tensor& input) const {
    return input.matmul(weight) + bias;
  }

  Tensor weight, bias;
};

using detail::Block;
using detail::BlockSpec;

constexpr std::array<BlockSpec, 9> kBlocks{{
    {48, 48, 1, 43, 44, 45, 4, 5},
    {48, 48, 1, 47, 48, 49},
    {48, 96, 2, 50, 51, 52},
    {96, 96, 1, 54, 55, 56, 17, 18},
    {96, 96, 1, 58, 59, 60},
    {96, 160, 2, 61, 62, 63},
    {160, 160, 1, 65, 66, 67, 30, 31},
    {160, 160, 1, 69, 70, 71},
    {160, 160, 1, 73, 74, 75},
}};
constexpr std::array<std::size_t, 4> kStageEnds{1, 2, 5, 9};


}  // namespace

struct PpOcrV6TinyRecImpl::Impl {
  Impl(PpOcrV6TinyRecImpl& module, std::span<const std::byte> weights) {
    BoundState state;
    stem1 = make_conv<torch::nn::Conv2d>(
        module, state, "conv2d_0",
        torch::nn::Conv2dOptions(3, 24, 3).stride(2).padding(1).bias(false));
    stem_norm1 = make_norm(module, state, "batch_norm2d_0", 24);
    stem2 = make_conv<torch::nn::Conv2d>(
        module, state, "conv2d_1",
        torch::nn::Conv2dOptions(24, 48, 3).stride(2).padding(1).bias(false));
    stem_norm2 = make_norm(module, state, "batch_norm2d_1", 48);
    blocks.reserve(kBlocks.size());
    for (const auto& block : kBlocks) blocks.emplace_back(module, state, block);

    guide1 = make_conv<torch::nn::Conv1d>(module, state, "conv1d_0",
                                          torch::nn::Conv1dOptions(160, 160, 5)
                                              .padding(2)
                                              .groups(160)
                                              .bias(false));
    guide_norm1 = make_norm(module, state, "batch_norm1d_0", 160);
    guide2 = make_conv<torch::nn::Conv1d>(
        module, state, "conv1d_1",
        torch::nn::Conv1dOptions(160, 160, 1).bias(false));
    guide_norm2 = make_norm(module, state, "batch_norm1d_1", 160);
    fc1 = module.register_module("linear_0",
                                 std::make_shared<Projection>(160, 80));
    fc2 = module.register_module(
        "linear_1", std::make_shared<Projection>(80, ppocrv6_tiny_rec_classes));
    state.emplace("linear_0.w_0", fc1->weight);
    state.emplace("linear_0.b_0", fc1->bias);
    state.emplace("linear_1.w_0", fc2->weight);
    state.emplace("linear_1.b_0", fc2->bias);
    detail::load_pinned_state(weights, state, kPaddleTensors);
  }

  Tensor backbone(const Tensor& input, std::vector<Tensor>* features) {
    auto hidden = stem_norm2->forward(
        stem2(torch::gelu(stem_norm1->forward(stem1(input)))));
    if (features) features->push_back(hidden);
    for (std::size_t i = 0; i < blocks.size(); ++i) {
      hidden = blocks[i].forward(hidden);
      if (features &&
          std::ranges::find(kStageEnds, i + 1) != kStageEnds.end()) {
        features->push_back(hidden);
      }
    }
    return hidden;
  }

  torch::nn::Conv2d stem1{nullptr}, stem2{nullptr};
  torch::nn::Conv1d guide1{nullptr}, guide2{nullptr};
  std::shared_ptr<InferenceNorm> stem_norm1, stem_norm2, guide_norm1,
      guide_norm2;
  std::shared_ptr<Projection> fc1, fc2;
  std::vector<Block> blocks;
};

PpOcrV6TinyRecImpl::PpOcrV6TinyRecImpl(
    std::span<const std::byte> paddle_weights) {
  if (paddle_weights.size() != kPaddleSize ||
      sha256_hex(paddle_weights) != kPaddleSha) {
    throw CompatibilityError(
        "PP-OCRv6 tiny weight identity does not match the pinned Paddle "
        "bundle");
  }
  impl_ = std::make_unique<Impl>(*this, paddle_weights);
  eval();
}

PpOcrV6TinyRecImpl::~PpOcrV6TinyRecImpl() = default;

Tensor PpOcrV6TinyRecImpl::forward(const Tensor& images) {
  verify_images(images);
  if (is_training())
    throw InvalidArgument("PP-OCRv6 tiny deployment requires evaluation mode");
  auto hidden =
      torch::avg_pool2d(impl_->backbone(images, nullptr), {3, 2}).squeeze(2);
  hidden = torch::hardswish(impl_->guide_norm1->forward(impl_->guide1(hidden)));
  hidden = torch::hardswish(impl_->guide_norm2->forward(impl_->guide2(hidden)));
  return impl_->fc2->forward(impl_->fc1->forward(hidden.transpose(1, 2)))
      .softmax(2, torch::kFloat32);
}

std::vector<Tensor> PpOcrV6TinyRecImpl::forward_features(const Tensor& images) {
  verify_images(images);
  if (is_training())
    throw InvalidArgument("PP-OCRv6 tiny deployment requires evaluation mode");
  std::vector<Tensor> features;
  features.reserve(1 + kStageEnds.size());
  impl_->backbone(images, &features);
  return features;
}

nn::ModelAdapter create_ppocrv6_tiny_rec(
    std::span<const std::byte> paddle_weights) {
  auto model = std::make_shared<PpOcrV6TinyRecImpl>(paddle_weights);
  TensorSchema image_tensor;
  image_tensor.rank = 4;
  TensorSchema probability_tensor;
  probability_tensor.rank = 3;
  nn::InvocationSchema schema;
  schema.positional = {ValueSchema::tensor(std::move(image_tensor), "images")};
  return nn::adapt_module(
      model,
      [](PpOcrV6TinyRecImpl& concrete, const nn::Invocation& input) {
        return c10::IValue(concrete.forward(input.positional[0].toTensor()));
      },
      std::move(schema),
      ValueSchema::tensor(std::move(probability_tensor), "ctc_probabilities"));
}

namespace {

std::vector<std::string> load_dictionary(std::span<const std::byte> dictionary,
                                         std::size_t byte_limit, std::string_view digest,
                                         std::int64_t classes, std::string_view capacity) {
  if (dictionary.size() > byte_limit || sha256_hex(dictionary) != digest) {
    throw CompatibilityError("PP-OCRv6 " + std::string(capacity) +
        " dictionary identity does not match the pinned v3.7.0 dictionary");
  }
  std::vector<std::string> tokens;
  std::string_view lines(reinterpret_cast<const char*>(dictionary.data()),
                         dictionary.size());
  tokens.reserve(classes);
  tokens.emplace_back();
  while (!lines.empty()) {
    const auto newline = lines.find('\n');
    auto token = lines.substr(0, newline);
    if (token.ends_with('\r')) token.remove_suffix(1);
    tokens.emplace_back(token);
    if (newline == std::string_view::npos) break;
    lines.remove_prefix(newline + 1);
  }
  tokens.emplace_back(" ");
  if (tokens.size() != static_cast<std::size_t>(classes)) {
    throw InternalError("Incorrect PP-OCRv6 " + std::string(capacity) + " dictionary cardinality");
  }
  return tokens;
}

std::vector<std::int64_t> encode_tokens(const std::vector<std::string>& tokens,
                                         std::string_view text, std::string_view capacity) {
  std::vector<std::int64_t> result;
  while (!text.empty()) {
    const auto initial = static_cast<unsigned char>(text.front());
    const std::size_t length = initial < 0x80 ? 1 : initial < 0xe0 ? 2 :
                               initial < 0xf0 ? 3 : 4;
    if (text.size() < length) throw InvalidArgument("Incomplete UTF-8 OCR token");
    const auto token = std::find(tokens.begin() + 1, tokens.end(), text.substr(0, length));
    if (token == tokens.end()) {
      throw InvalidArgument("Text contains a token outside the PP-OCRv6 " +
                            std::string(capacity) + " dictionary");
    }
    result.push_back(std::distance(tokens.begin(), token));
    text.remove_prefix(length);
  }
  return result;
}

std::vector<RecognizedText> decode_tokens(const std::vector<std::string>& tokens,
                                         const Tensor& probabilities, std::string_view capacity) {
  const auto classes = static_cast<std::int64_t>(tokens.size());
  if (!probabilities.defined() || probabilities.dim() != 3 ||
      probabilities.size(2) != classes ||
      !probabilities.is_floating_point() ||
      probabilities.layout() != torch::kStrided) {
    throw InvalidArgument("PP-OCRv6 " + std::string(capacity) +
        " CTC expects floating [B,T," + std::to_string(classes) + "] probabilities");
  }
  auto [scores, indices] = probabilities.detach().max(2);
  const auto score_rows = scores.to(torch::kCPU, torch::kFloat64).contiguous();
  const auto index_rows = indices.to(torch::kCPU).contiguous();
  const auto score = score_rows.accessor<double, 2>();
  const auto index = index_rows.accessor<std::int64_t, 2>();
  std::vector<RecognizedText> results;
  results.reserve(static_cast<std::size_t>(probabilities.size(0)));
  for (std::int64_t row = 0; row < probabilities.size(0); ++row) {
    RecognizedText result;
    std::int64_t previous = 0;
    std::int64_t retained = 0;
    for (std::int64_t step = 0; step < probabilities.size(1); ++step) {
      const auto token = index[row][step];
      const auto confidence = score[row][step];
      if (!std::isfinite(confidence) || confidence < 0.0 || confidence > 1.0) {
        throw InvalidArgument("PP-OCRv6 " + std::string(capacity) +
                              " CTC received an invalid step confidence");
      }
      if (token != 0 && token != previous) {
        result.text += tokens[static_cast<std::size_t>(token)];
        result.confidence += confidence;
        ++retained;
      }
      previous = token;
    }
    if (retained != 0) result.confidence /= static_cast<double>(retained);
    results.push_back(std::move(result));
  }
  return results;
}

}  // namespace

PpOcrV6TinyDictionary::PpOcrV6TinyDictionary(std::span<const std::byte> dictionary)
    : tokens_(load_dictionary(dictionary, 64 * 1024, kDictionarySha,
                              ppocrv6_tiny_rec_classes, "tiny")) {}

std::vector<std::int64_t> PpOcrV6TinyDictionary::encode(std::string_view text) const {
  return encode_tokens(tokens_, text, "tiny");
}

std::vector<RecognizedText> PpOcrV6TinyDictionary::decode(const Tensor& probabilities) const {
  return decode_tokens(tokens_, probabilities, "tiny");
}

PpOcrV6SmallDictionary::PpOcrV6SmallDictionary(std::span<const std::byte> dictionary)
    : tokens_(load_dictionary(dictionary, 74947,
                              "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d",
                              ppocrv6_small_rec_classes, "small")) {}

std::vector<std::int64_t> PpOcrV6SmallDictionary::encode(std::string_view text) const {
  return encode_tokens(tokens_, text, "small");
}

std::vector<RecognizedText> PpOcrV6SmallDictionary::decode(const Tensor& probabilities) const {
  return decode_tokens(tokens_, probabilities, "small");
}

}  // namespace jyppx::liuding::models::ocr
