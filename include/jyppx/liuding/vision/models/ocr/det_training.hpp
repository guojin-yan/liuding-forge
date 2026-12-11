// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_OCR_DET_TRAINING_HPP
#define JYPPX_LIUDING_VISION_MODELS_OCR_DET_TRAINING_HPP

#include <jyppx/liuding/nn/model_adapter.hpp>

#include <array>
#include <cstddef>
#include <memory>
#include <span>

namespace jyppx::liuding::models::ocr {

struct DetectionTrainingOutput {
  Tensor maps;  ///< [B,3,H,W], shrink, threshold and differentiable binary maps.
  std::array<Tensor, 3> auxiliary;  ///< P4, P3 and P2 in main-map coordinates.
};

struct DetectionTargets {
  Tensor shrink;
  Tensor shrink_mask;
  Tensor threshold;
  Tensor threshold_mask;
};

struct DetectionLoss {
  Tensor total;
  Tensor main;
  std::array<Tensor, 3> auxiliary;
};

/** @brief Randomly initialized PP-OCRv6 tiny DB detector with auxiliary heads. */
class PpOcrV6TinyDetTrainingImpl final : public torch::nn::Module {
 public:
  PpOcrV6TinyDetTrainingImpl();
  ~PpOcrV6TinyDetTrainingImpl() override;
  DetectionTrainingOutput forward(const Tensor& images);
  Tensor detect(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6TinyDetTraining);

/** @brief PP-OCRv6 small DB training graph with auxiliary heads. */
class PpOcrV6SmallDetTrainingImpl final : public torch::nn::Module {
 public:
  PpOcrV6SmallDetTrainingImpl();
  /** @brief Initializes from the pinned small deployment detector for fine tuning.
   * The deployment artifact does not contain the DB threshold or auxiliary heads.
   */
  explicit PpOcrV6SmallDetTrainingImpl(std::span<const std::byte> deployment_weights);
  ~PpOcrV6SmallDetTrainingImpl() override;
  DetectionTrainingOutput forward(const Tensor& images);
  Tensor detect(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6SmallDetTraining);

/** @brief PP-OCRv6 medium DB training graph with RepLKPAN and auxiliary heads. */
class PpOcrV6MediumDetTrainingImpl final : public torch::nn::Module {
 public:
  PpOcrV6MediumDetTrainingImpl();
  /** @brief Initializes the expanded training graph from pinned deployment weights. */
  explicit PpOcrV6MediumDetTrainingImpl(std::span<const std::byte> deployment_weights);
  ~PpOcrV6MediumDetTrainingImpl() override;
  DetectionTrainingOutput forward(const Tensor& images);
  Tensor detect(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6MediumDetTraining);

/** @brief DB objective with DiceFocal, masked L1 and all auxiliary terms.
 * Target tensors are FP32 [B,H,W], on the same device as the maps.
 */
DetectionLoss ppocrv6_det_loss(const DetectionTrainingOutput& output,
                               const DetectionTargets& targets);
DetectionLoss ppocrv6_tiny_det_loss(const DetectionTrainingOutput& output,
                                     const DetectionTargets& targets);

}  // namespace jyppx::liuding::models::ocr
#endif  // JYPPX_LIUDING_VISION_MODELS_OCR_DET_TRAINING_HPP
