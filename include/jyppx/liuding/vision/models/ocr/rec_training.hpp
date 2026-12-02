// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_OCR_REC_TRAINING_HPP
#define JYPPX_LIUDING_VISION_MODELS_OCR_REC_TRAINING_HPP

#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_rec.hpp>

namespace jyppx::liuding::models::ocr {

inline constexpr auto ppocrv6_tiny_nrtr_classes = ppocrv6_tiny_rec_classes + 3;
inline constexpr auto ppocrv6_tiny_paddle_3_7_nrtr_classes = ppocrv6_tiny_rec_classes + 4;
inline constexpr std::size_t ppocrv6_tiny_rec_training_weights_bytes = 71528759;
inline constexpr std::string_view ppocrv6_tiny_rec_training_weights_sha256 =
    "960cb4aa5276e3ac235b7f671fb8c9a7c1c1423617da0f96da66a33d0ed53f84";
inline constexpr std::int64_t ppocrv6_tiny_max_label_tokens = 25;

struct RecognitionTargets {
  Tensor ctc;      ///< CPU int64 [B,L], blank zero is reserved for padding.
  Tensor nrtr;     ///< CPU int64 [B,L+2], BOS=2, EOS=3, padding=0.
  Tensor lengths;  ///< CPU int64 [B], labels before BOS/EOS.
};

/** @brief Encodes a batch of text lines using the fixed OCR dictionary. */
RecognitionTargets encode_recognition_targets(
    const PpOcrV6TinyDictionary& dictionary, std::span<const std::string> texts);

struct RecognitionTrainingOutput {
  Tensor ctc_logits;   ///< [B,40,6906] during training.
  Tensor nrtr_logits;  ///< [B,1+max(lengths),6909 or 6910] during training.
};

struct RecognitionLoss {
  Tensor total;
  Tensor ctc;
  Tensor nrtr;
};

/** @brief NRTR graph and checkpoint layout for recognition training. */
enum class PpOcrV6TinyNrtrMode {
  legacy,  ///< Original projection bias and embedding lookup.
  paddle,  ///< Bias-free projection and zero output for padding lookups.
  paddle_3_7,  ///< Paddle training layout with 6910 logits.
};

/** @brief PP-OCRv6 tiny recognition training graph. */
class PpOcrV6TinyRecTrainingImpl final : public torch::nn::Module {
 public:
  PpOcrV6TinyRecTrainingImpl();
  explicit PpOcrV6TinyRecTrainingImpl(PpOcrV6TinyNrtrMode nrtr_mode);
  /** @brief Initializes the Paddle 3.7 graph on CPU from the pinned training asset.
   *
   * Copies all mapped parameters and buffers and leaves batch counters at zero.
   * The caller owns the input bytes and may release them after construction.
   * Throws CompatibilityError if the asset identity differs.
   */
  explicit PpOcrV6TinyRecTrainingImpl(std::span<const std::byte> paddle_weights);
  ~PpOcrV6TinyRecTrainingImpl() override;
  RecognitionTrainingOutput forward(const Tensor& images,
                                    const RecognitionTargets& targets);
  /** @brief CTC probabilities in evaluation mode, for 48-pixel-high lines. */
  Tensor recognize(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6TinyRecTraining);

/** @brief Unnormalized-per-label CTC batch mean plus smoothed NRTR token mean. */
RecognitionLoss ppocrv6_tiny_rec_loss(const RecognitionTrainingOutput& output,
                                     const RecognitionTargets& targets);

}  // namespace jyppx::liuding::models::ocr
#endif  // JYPPX_LIUDING_VISION_MODELS_OCR_REC_TRAINING_HPP
