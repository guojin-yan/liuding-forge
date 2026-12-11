// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_OCR_PIPELINE_HPP
#define JYPPX_LIUDING_VISION_MODELS_OCR_PIPELINE_HPP

#include <jyppx/liuding/vision/models/ocr/ppocrv6_medium_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_small_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_det.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_rec.hpp>
#include <jyppx/liuding/vision/models/ocr/det_training.hpp>
#include <jyppx/liuding/vision/models/ocr/rec_training.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <variant>
#include <vector>

namespace jyppx::liuding::models::ocr {

struct OcrPoint {
  float x;
  float y;
};

struct TextRegion {
  std::array<OcrPoint, 4> vertices;  ///< Top-left, top-right, bottom-right, bottom-left.
  double detection_score;
};

struct OcrLine {
  TextRegion region;
  RecognizedText recognition;
};

struct TextAnnotation {
  std::array<OcrPoint, 4> vertices;  ///< Ordered convex quadrilateral in canvas pixels.
  bool ignore = false;
};

/** @brief Builds one image's DB maps [H,W] for convex quadrilateral labels. */
DetectionTargets make_db_targets(std::int64_t height, std::int64_t width,
                                 std::span<const TextAnnotation> annotations,
                                 double epoch_fraction = 0.0);

/** @brief Resizes a CPU RGB uint8 line and returns padded normalized BGR CHW. */
Tensor prepare_ocr_line(const Tensor& rgb_line, int canvas_width = 320,
                        int height = 48);

/** @brief Resizes a CPU RGB uint8 image to the requested DB canvas and normalizes BGR CHW. */
Tensor prepare_ocr_detection(const Tensor& rgb_image, int height, int width);

enum class OcrOutputGranularity { line, word };
enum class OcrDetectionResize { long_side_limit, paddle_short_side };

struct OcrOptions {
  int detection_long_side = 960;
  double pixel_threshold = 0.2;
  double box_threshold = 0.4;
  double unclip_ratio = 1.4;
  std::size_t max_candidates = 3000;
  std::size_t recognition_batch_size = 8;
  double minimum_recognition_score = 0.0;
  OcrOutputGranularity granularity = OcrOutputGranularity::line;
  OcrDetectionResize detection_resize = OcrDetectionResize::long_side_limit;
};

/** @brief Runs DB postprocessing in the original image coordinate system. */
std::vector<TextRegion> decode_ocr_regions(const Tensor& shrink_map, int original_height,
                                          int original_width, const OcrOptions& options = {});

/** @brief Intersection area of two ordered convex OCR quadrilaterals. */
double ocr_intersection_area(const std::array<OcrPoint, 4>& a,
                             const std::array<OcrPoint, 4>& b);

using OcrDetector = std::variant<PpOcrV6TinyDet, PpOcrV6TinyDetTraining>;
using OcrRecognizer = std::variant<PpOcrV6TinyRec, PpOcrV6TinyRecTraining>;

/** @brief Whole-image OCR for one CPU RGB uint8 [H,W,3] image at a time.
 * Requires JYPPX_LIUDING_OCR_OPENCV. Both networks run on the selected device.
 */
class PpOcrV6TinyPipeline final {
 public:
  using DetectorModel = std::variant<PpOcrV6TinyDet, PpOcrV6TinyDetTraining,
                                     PpOcrV6SmallDet, PpOcrV6SmallDetTraining>;

  PpOcrV6TinyPipeline(std::span<const std::byte> detector_weights,
                       std::span<const std::byte> recognizer_weights,
                       std::span<const std::byte> dictionary,
                       const Device& device = Device(torch::kCPU),
                       const OcrOptions& options = {});

  /** @brief Moves both supplied network instances to device and sets eval mode. */
  PpOcrV6TinyPipeline(OcrDetector detector, OcrRecognizer recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});

  /** @brief Runs the small deployment detector with a tiny recognizer. */
  PpOcrV6TinyPipeline(PpOcrV6SmallDet detector, OcrRecognizer recognizer,
                     std::span<const std::byte> dictionary, const Device& device,
                     const OcrOptions& options);
  PpOcrV6TinyPipeline(PpOcrV6SmallDetTraining detector, OcrRecognizer recognizer,
                     std::span<const std::byte> dictionary, const Device& device,
                     const OcrOptions& options);
  PpOcrV6TinyPipeline(PpOcrV6MediumDet detector, OcrRecognizer recognizer,
                     std::span<const std::byte> dictionary, const Device& device,
                     const OcrOptions& options);

  /** @brief Runs the small training recognizer in CTC evaluation mode. */
  PpOcrV6TinyPipeline(DetectorModel detector, PpOcrV6SmallRecTraining recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});
  /** @brief Runs the medium training recognizer in CTC evaluation mode. */
  PpOcrV6TinyPipeline(DetectorModel detector, PpOcrV6MediumRecTraining recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});
  PpOcrV6TinyPipeline(PpOcrV6MediumDet detector, PpOcrV6SmallRecTraining recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});
  PpOcrV6TinyPipeline(PpOcrV6MediumDet detector, PpOcrV6MediumRecTraining recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});

  /** @brief Runs a native medium detector checkpoint in evaluation mode. */
  PpOcrV6TinyPipeline(PpOcrV6MediumDetTraining detector, OcrRecognizer recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});
  PpOcrV6TinyPipeline(PpOcrV6MediumDetTraining detector, PpOcrV6SmallRecTraining recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});
  PpOcrV6TinyPipeline(PpOcrV6MediumDetTraining detector, PpOcrV6MediumRecTraining recognizer,
                     std::span<const std::byte> dictionary,
                     const Device& device = Device(torch::kCPU),
                     const OcrOptions& options = {});

  /** @brief Returns text in reading order, optionally split at recognized word boundaries. */
  std::vector<OcrLine> recognize(const Tensor& rgb_image);

 private:
  using PageDetector = std::variant<PpOcrV6TinyDet, PpOcrV6TinyDetTraining, PpOcrV6SmallDet,
                                    PpOcrV6SmallDetTraining, PpOcrV6MediumDet,
                                    PpOcrV6MediumDetTraining>;
  using RecognizerModel = std::variant<PpOcrV6TinyRec, PpOcrV6TinyRecTraining,
                                       PpOcrV6SmallRecTraining, PpOcrV6MediumRecTraining>;
  using Dictionary = std::variant<PpOcrV6TinyDictionary, PpOcrV6SmallDictionary>;
  static PageDetector page_detector(DetectorModel detector);
  PpOcrV6TinyPipeline(const Device& device, const OcrOptions& options,
                     PageDetector detector, OcrRecognizer recognizer,
                     std::span<const std::byte> dictionary);
  PpOcrV6TinyPipeline(const Device& device, const OcrOptions& options,
                     PageDetector detector, RecognizerModel recognizer,
                     std::span<const std::byte> dictionary);

  OcrOptions options_;
  Device device_;
  PageDetector detector_;
  RecognizerModel recognizer_;
  Dictionary dictionary_;
};

}  // namespace jyppx::liuding::models::ocr
#endif  // JYPPX_LIUDING_VISION_MODELS_OCR_PIPELINE_HPP
