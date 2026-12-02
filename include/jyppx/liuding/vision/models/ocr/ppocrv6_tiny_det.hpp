// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_TINY_DET_HPP
#define JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_TINY_DET_HPP

#include <jyppx/liuding/nn/model_adapter.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>

namespace jyppx::liuding::models::ocr {

inline constexpr std::string_view ppocrv6_tiny_det_name = "ppocrv6_tiny_det";

/** @brief PP-OCRv6 tiny detector using the pinned Paddle inference weights. */
class PpOcrV6TinyDetImpl final : public torch::nn::Module {
 public:
  explicit PpOcrV6TinyDetImpl(std::span<const std::byte> paddle_weights);
  ~PpOcrV6TinyDetImpl() override;

  /** @brief Maps normalized BGR FP32 [B,3,H,W] to shrink probabilities
   * [B,1,H,W]. Spatial dimensions must be multiples of 32 in [32,4000].
   */
  Tensor forward(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6TinyDet);

nn::ModelAdapter create_ppocrv6_tiny_det(
    std::span<const std::byte> paddle_weights);

}  // namespace jyppx::liuding::models::ocr
#endif  // JYPPX_LIUDING_VISION_MODELS_OCR_PPOCRV6_TINY_DET_HPP
