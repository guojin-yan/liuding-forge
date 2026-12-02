// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_rec.hpp>

#include <torch/nn/modules/conv.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <utility>

namespace jyppx::liuding::models::ocr {
namespace {

constexpr std::string_view kPaddleSha =
    "bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57";
constexpr std::string_view kDictionarySha =
    "c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd";
constexpr std::size_t kPaddleSize = 4420410;
constexpr std::size_t kPaddleTensors = 90;
using BoundState = std::map<std::string, Tensor>;

void verify_images(const Tensor& images) {
  if (!images.defined() || images.dim() != 4 || images.size(0) < 1 ||
      images.size(1) != 3 || images.size(2) != 48 || images.size(3) < 5 ||
      images.size(3) > 3200 || images.scalar_type() != torch::kFloat32 ||
      images.layout() != torch::kStrided) {
    throw InvalidArgument(
        "PP-OCRv6 tiny requires FP32 [B,3,48,W], W in [5,3200]");
  }
}

// The pinned Paddle save_combine file stores DenseTensors in name order.
// Every tensor has empty LoD and a protobuf descriptor with FP32 and
// dimensions.
class PaddleStateReader {
 public:
  explicit PaddleStateReader(std::span<const std::byte> bytes)
      : bytes_(bytes) {}

  void read_tensor(const Tensor& destination) {
    if (read_integer(8) != 0 || read_integer(8) != 0) {
      throw SerializationError("Invalid PP-OCRv6 tiny tensor version or LoD");
    }
    const auto descriptor = take(static_cast<std::size_t>(read_integer(4)));
    PaddleStateReader fields(descriptor);
    if (fields.read_integer(2) != 0x0508) {
      throw SerializationError("Invalid PP-OCRv6 tiny tensor dtype");
    }
    for (const auto dimension : destination.sizes()) {
      if (fields.read_integer(1) != 0x10 ||
          fields.read_varint() != static_cast<std::uint64_t>(dimension)) {
        throw SerializationError("Invalid PP-OCRv6 tiny tensor shape");
      }
    }
    fields.require_end();
    const auto payload = take(destination.nbytes());
    std::memcpy(destination.data_ptr<float>(), payload.data(), payload.size());
  }

  void require_end() const {
    if (!bytes_.empty()) {
      throw SerializationError("Unexpected trailing PP-OCRv6 tiny weight data");
    }
  }

 private:
  std::span<const std::byte> take(std::size_t size) {
    if (size > bytes_.size()) {
      throw SerializationError("Truncated PP-OCRv6 tiny weight data");
    }
    const auto result = bytes_.first(size);
    bytes_ = bytes_.subspan(size);
    return result;
  }

  std::uint64_t read_integer(std::size_t size) {
    const auto input = take(size);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
      value |= std::to_integer<std::uint64_t>(input[i]) << (i * 8);
    }
    return value;
  }

  std::uint64_t read_varint() {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 7) {
      const auto byte = read_integer(1);
      value |= (byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) return value;
    }
    throw SerializationError("Invalid PP-OCRv6 tiny descriptor varint");
  }

  std::span<const std::byte> bytes_;
};

void load_pinned_state(std::span<const std::byte> bytes,
                       const BoundState& state) {
  static_assert(std::endian::native == std::endian::little &&
                sizeof(float) == 4);
  if (state.size() != kPaddleTensors) {
    throw InternalError("Incomplete PP-OCRv6 tiny deployment state inventory");
  }
  PaddleStateReader reader(bytes);
  for (const auto& entry : state) reader.read_tensor(entry.second);
  reader.require_end();
}

template <typename Conv, typename Options>
Conv make_conv(torch::nn::Module& module, BoundState& state, std::string name,
               Options options) {
  auto conv = module.register_module(name, Conv(options));
  state.emplace(name + ".w_0", conv->weight);
  if (options.bias()) state.emplace(name + ".b_0", conv->bias);
  return conv;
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

// Indices are the parameter names in the pinned Paddle PIR deployment graph.
// The token mixer and both channel convolutions already include fused state.
struct BlockSpec {
  std::int64_t input_channels;
  std::int64_t output_channels;
  std::int64_t height_stride;
  int token;
  int expand;
  int compress;
  int squeeze = -1;
  int excite = -1;
};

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

struct Block {
  Block(torch::nn::Module& module, BoundState& state, const BlockSpec& spec)
      : residual(spec.height_stride == 1 &&
                 spec.input_channels == spec.output_channels) {
    const auto input = spec.input_channels;
    const auto conv = [&](int index, torch::nn::Conv2dOptions options) {
      return make_conv<torch::nn::Conv2d>(
          module, state, "conv2d_" + std::to_string(index), std::move(options));
    };
    token = conv(spec.token, torch::nn::Conv2dOptions(input, input, 3)
                                 .stride({spec.height_stride, 1})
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
    load_pinned_state(weights, state);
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

PpOcrV6TinyDictionary::PpOcrV6TinyDictionary(
    std::span<const std::byte> dictionary) {
  if (dictionary.size() > 64 * 1024 ||
      sha256_hex(dictionary) != kDictionarySha) {
    throw CompatibilityError(
        "PP-OCRv6 tiny dictionary identity does not match the pinned v3.7.0 "
        "dictionary");
  }
  std::string_view lines(reinterpret_cast<const char*>(dictionary.data()),
                         dictionary.size());
  tokens_.reserve(ppocrv6_tiny_rec_classes);
  tokens_.emplace_back();
  while (!lines.empty()) {
    const auto newline = lines.find('\n');
    auto token = lines.substr(0, newline);
    if (token.ends_with('\r')) token.remove_suffix(1);
    tokens_.emplace_back(token);
    if (newline == std::string_view::npos) break;
    lines.remove_prefix(newline + 1);
  }
  tokens_.emplace_back(" ");
  if (tokens_.size() != ppocrv6_tiny_rec_classes) {
    throw InternalError("Incorrect PP-OCRv6 tiny dictionary cardinality");
  }
}

std::vector<RecognizedText> PpOcrV6TinyDictionary::decode(
    const Tensor& probabilities) const {
  if (!probabilities.defined() || probabilities.dim() != 3 ||
      probabilities.size(2) != ppocrv6_tiny_rec_classes ||
      !probabilities.is_floating_point() ||
      probabilities.layout() != torch::kStrided) {
    throw InvalidArgument(
        "PP-OCRv6 tiny CTC expects floating [B,T,6906] probabilities");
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
        throw InvalidArgument(
            "PP-OCRv6 tiny CTC received an invalid step confidence");
      }
      if (token != 0 && token != previous) {
        result.text += tokens_[static_cast<std::size_t>(token)];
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

}  // namespace jyppx::liuding::models::ocr
