// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_TINY_REC_HPP
#define JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_TINY_REC_HPP

/** @file ppocrv6_tiny_rec.hpp @brief Native PP-OCRv6 tiny text-line inference.
 */
#include <jyppx/liuding/nn/model_adapter.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace jyppx::liuding::models::ocr {

inline constexpr std::string_view ppocrv6_tiny_rec_name = "ppocrv6_tiny_rec";
inline constexpr std::int64_t ppocrv6_tiny_rec_classes = 6906;

/** @brief PP-OCRv6 tiny inference using the fixed official Paddle deployment.
 */
class PpOcrV6TinyRecImpl final : public torch::nn::Module {
 public:
  /** @brief Loads the pinned native Paddle inference.pdiparams on CPU. */
  explicit PpOcrV6TinyRecImpl(std::span<const std::byte> paddle_weights);
  ~PpOcrV6TinyRecImpl() override;

  /** @brief Returns [B,T,6906] FP32 probabilities from normalized BGR input. */
  Tensor forward(const Tensor& images);
  /** @brief Returns the stem and four stage features before pooling. */
  std::vector<Tensor> forward_features(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6TinyRec);

/** @brief Retains the model state and exposes a single rank-four input. */
nn::ModelAdapter create_ppocrv6_tiny_rec(
    std::span<const std::byte> paddle_weights);

struct RecognizedText {
  std::string text;
  double confidence = 0.0;  ///< Mean over retained CTC steps, zero when empty.
};

class PpOcrV6TinyDictionary final {
 public:
  /** @brief Verifies and loads the pinned PaddleOCR v3.7.0 tiny dictionary. */
  explicit PpOcrV6TinyDictionary(std::span<const std::byte> dictionary);
  /** @brief Greedy CTC decode of [B,T,6906] probabilities in batch order. */
  std::vector<RecognizedText> decode(const Tensor& probabilities) const;
  /** @brief Encodes exact UTF-8 tokens using CTC class IDs. */
  std::vector<std::int64_t> encode(std::string_view text) const;

 private:
  std::vector<std::string> tokens_;
};

}  // namespace jyppx::liuding::models::ocr
#endif  // JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_TINY_REC_HPP
