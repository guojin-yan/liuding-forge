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
inline constexpr std::string_view ppocrv6_small_rec_name = "ppocrv6_small_rec";
inline constexpr std::int64_t ppocrv6_small_rec_classes = 18710;
inline constexpr std::int64_t ppocrv6_small_nrtr_classes = 18714;
inline constexpr std::size_t ppocrv6_small_rec_training_weights_bytes = 124912348;
inline constexpr std::string_view ppocrv6_small_rec_training_weights_sha256 =
    "25c9bd54b0e5900916e8bb6ada938abeffb1eac1baedac0ca54a45b1c9310825";

inline constexpr std::string_view ppocrv6_medium_rec_name = "ppocrv6_medium_rec";
inline constexpr std::int64_t ppocrv6_medium_rec_classes = 18710;
inline constexpr std::int64_t ppocrv6_medium_nrtr_classes = 18714;
inline constexpr std::size_t ppocrv6_medium_rec_training_weights_bytes = 232651336;
inline constexpr std::string_view ppocrv6_medium_rec_training_weights_sha256 =
    "c4a110423c23739f157ff870e27f41649d8c89e4c8df5230c2cd2e9fd90a7e92";

/** @brief Pinned PaddleOCR v3.7.0 small recognition dictionary. */
class PpOcrV6SmallDictionary final {
 public:
  explicit PpOcrV6SmallDictionary(std::span<const std::byte> dictionary);
  std::vector<RecognizedText> decode(const Tensor& probabilities) const;
  std::vector<std::int64_t> encode(std::string_view text) const;

 private:
  std::vector<std::string> tokens_;
};

struct RecognitionTargets {
  Tensor ctc;      ///< CPU int64 [B,L], blank zero is reserved for padding.
  Tensor nrtr;     ///< CPU int64 [B,L+2], BOS=2, EOS=3, padding=0.
  Tensor lengths;  ///< CPU int64 [B], labels before BOS/EOS.
};

/** @brief Encodes a batch of text lines using the fixed OCR dictionary. */
RecognitionTargets encode_recognition_targets(
    const PpOcrV6TinyDictionary& dictionary, std::span<const std::string> texts);
RecognitionTargets encode_recognition_targets(
    const PpOcrV6SmallDictionary& dictionary, std::span<const std::string> texts);

struct RecognitionTrainingOutput {
  Tensor ctc_logits;   ///< [B,40,CTC classes] during training.
  Tensor nrtr_logits;  ///< [B,1+max(lengths),NRTR classes] during training.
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

/** @brief PP-OCRv6 small PPLCNetV4, LightSVTR CTC, and NRTR training graph. */
class PpOcrV6SmallRecTrainingImpl final : public torch::nn::Module {
 public:
  PpOcrV6SmallRecTrainingImpl();
  /** @brief Copies parameters and buffers from the pinned Paddle training asset. */
  explicit PpOcrV6SmallRecTrainingImpl(std::span<const std::byte> paddle_weights);
  ~PpOcrV6SmallRecTrainingImpl() override;
  RecognitionTrainingOutput forward(const Tensor& images,
                                    const RecognitionTargets& targets);
  /** @brief CTC probabilities in evaluation mode, for 48-pixel-high lines. */
  Tensor recognize(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6SmallRecTraining);

/** @brief PP-OCRv6 medium PPLCNetV4, LightSVTR CTC, and NRTR training graph. */
class PpOcrV6MediumRecTrainingImpl final : public torch::nn::Module {
 public:
  PpOcrV6MediumRecTrainingImpl();
  /** @brief Copies parameters and buffers from the pinned Paddle training asset. */
  explicit PpOcrV6MediumRecTrainingImpl(std::span<const std::byte> paddle_weights);
  ~PpOcrV6MediumRecTrainingImpl() override;
  RecognitionTrainingOutput forward(const Tensor& images,
                                    const RecognitionTargets& targets);
  /** @brief CTC probabilities in evaluation mode, for 48-pixel-high lines. */
  Tensor recognize(const Tensor& images);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
TORCH_MODULE(PpOcrV6MediumRecTraining);

/** @brief Unnormalized-per-label CTC batch mean plus smoothed NRTR token mean. */
RecognitionLoss ppocrv6_tiny_rec_loss(const RecognitionTrainingOutput& output,
                                     const RecognitionTargets& targets);
RecognitionLoss ppocrv6_small_rec_loss(const RecognitionTrainingOutput& output,
                                      const RecognitionTargets& targets);
RecognitionLoss ppocrv6_medium_rec_loss(const RecognitionTrainingOutput& output,
                                       const RecognitionTargets& targets);

}  // namespace jyppx::liuding::models::ocr
#endif  // JYPPX_LIUDING_VISION_MODELS_OCR_REC_TRAINING_HPP
