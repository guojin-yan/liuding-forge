// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_MEDIUM_DET_HPP
#define JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_MEDIUM_DET_HPP

#include <jyppx/liuding/nn/model_adapter.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

namespace jyppx::liuding::models::ocr {

inline constexpr std::string_view ppocrv6_medium_det_name = "ppocrv6_medium_det";
inline constexpr std::size_t ppocrv6_medium_det_weights_bytes = 61960476;
inline constexpr std::string_view ppocrv6_medium_det_weights_sha256 =
    "85218d2e3d98f5a21c58b4220627be923a97aee5db3cc71f39536ab31ac53960";

/** @brief PP-OCRv6 medium with the pinned Paddle deployment graph and weights. */
class PpOcrV6MediumDetImpl final : public torch::nn::Module {
 public:
  explicit PpOcrV6MediumDetImpl(std::span<const std::byte> paddle_weights);
  ~PpOcrV6MediumDetImpl() override;

  /** @brief Maps normalized BGR FP32 [B,3,H,W] to shrink probabilities [B,1,H,W].
   * Spatial dimensions must be multiples of 32 in [32,4000].
   */
  Tensor forward(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6MediumDet);

nn::ModelAdapter create_ppocrv6_medium_det(std::span<const std::byte> weights);

}  // namespace jyppx::liuding::models::ocr
#endif  // JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_MEDIUM_DET_HPP
