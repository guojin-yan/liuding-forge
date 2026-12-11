// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/models/ocr/pipeline.hpp>

#include <c10/core/InferenceMode.h>
#include <opencv2/geometry/2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <tuple>
#include <type_traits>
#include <utility>

namespace jyppx::liuding::models::ocr {
namespace {

using Quad = std::array<cv::Point2f, 4>;
constexpr std::int64_t kMaxImagePixels = 64000000;
constexpr int kMaxTextWidth = 3200;
constexpr int kTextHeight = 48;

OcrOptions verify_options(const OcrOptions& options) {
  const auto probability = [](double value) { return value >= 0 && value <= 1; };
  if (options.detection_long_side < 32 || options.detection_long_side > 4000 ||
      !probability(options.pixel_threshold) || !probability(options.box_threshold) ||
      !probability(options.minimum_recognition_score) ||
      !(options.unclip_ratio > 0 && options.unclip_ratio <= 10) ||
      options.max_candidates == 0 || options.max_candidates > 3000 ||
      options.recognition_batch_size == 0 || options.recognition_batch_size > 64 ||
      (options.detection_resize != OcrDetectionResize::long_side_limit &&
       options.detection_resize != OcrDetectionResize::paddle_short_side) ||
      (options.granularity != OcrOutputGranularity::line &&
       options.granularity != OcrOutputGranularity::word)) {
    throw InvalidArgument("Invalid PP-OCRv6 pipeline options");
  }
  return options;
}

cv::Mat rgb_view(const Tensor& image) {
  return cv::Mat(static_cast<int>(image.size(0)), static_cast<int>(image.size(1)),
                 CV_8UC3, image.data_ptr<std::uint8_t>());
}

void validate_rgb(const Tensor& image) {
  if (!image.defined() || !image.device().is_cpu() || image.dim() != 3 ||
      image.layout() != torch::kStrided || image.scalar_type() != torch::kUInt8 ||
      image.size(2) != 3 || image.size(0) < 1 || image.size(1) < 1 ||
      image.size(0) > 16384 || image.size(1) > 16384 ||
      image.size(0) * image.size(1) > kMaxImagePixels) {
    throw InvalidArgument("OCR expects a nonempty CPU uint8 RGB [H,W,3] image within the pixel budget");
  }
}

void split_rgb_into_bgr_planes(const cv::Mat& rgb, float* start, std::size_t plane_size,
                               std::size_t row_width) {
  const auto step = row_width * sizeof(float);
  cv::Mat planes[]{cv::Mat(rgb.rows, rgb.cols, CV_32FC1, start + 2 * plane_size, step),
                   cv::Mat(rgb.rows, rgb.cols, CV_32FC1, start + plane_size, step),
                   cv::Mat(rgb.rows, rgb.cols, CV_32FC1, start, step)};
  cv::split(rgb, planes);
}

Tensor prepare_detection(const cv::Mat& rgb, cv::Size canvas) {
  cv::Mat resized;
  cv::resize(rgb, resized, canvas);
  auto normalized = torch::empty({3, canvas.height, canvas.width}, torch::kFloat32);
  auto* pixels = normalized.data_ptr<float>();
  const auto plane_size = static_cast<std::size_t>(canvas.height) * canvas.width;
  constexpr int rows_per_chunk = 64;
  cv::Mat interleaved;
  for (int first = 0; first < canvas.height; first += rows_per_chunk) {
    const int end = std::min(first + rows_per_chunk, canvas.height);
    resized.rowRange(first, end).convertTo(interleaved, CV_32FC3, 1.0 / 255.0);
    split_rgb_into_bgr_planes(interleaved, pixels + static_cast<std::size_t>(first) * canvas.width,
                              plane_size, canvas.width);
  }
  const auto mean = torch::tensor({0.485F, 0.456F, 0.406F}).view({3, 1, 1});
  const auto stddev = torch::tensor({0.229F, 0.224F, 0.225F}).view({3, 1, 1});
  normalized.sub_(mean).div_(stddev);
  return normalized;
}

cv::Size detection_canvas(const cv::Mat& image, const OcrOptions& options) {
  if (options.detection_resize == OcrDetectionResize::paddle_short_side) {
    constexpr int max_side = 4000;
    const auto scale = std::max(1.0, 736.0 / std::min(image.rows, image.cols));
    auto height = static_cast<int>(image.rows * scale);
    auto width = static_cast<int>(image.cols * scale);
    const auto longest = std::max(height, width);
    if (longest > max_side) {
      const auto cap = static_cast<double>(max_side) / longest;
      height = static_cast<int>(height * cap);
      width = static_cast<int>(width * cap);
    }
    const auto align = [](int extent) {
      // Paddle's Python round rounds ties to even.
      const auto blocks = extent / 32;
      const auto remainder = extent % 32;
      return 32 * std::max(1, blocks + (remainder > 16 ||
                                       (remainder == 16 && blocks % 2 != 0)));
    };
    return {align(width), align(height)};
  }
  const auto ratio = std::min(1.0, static_cast<double>(options.detection_long_side) /
                                      std::max(image.rows, image.cols));
  const auto align = [ratio](int extent) {
    return std::clamp(static_cast<int>(std::nearbyint(extent * ratio / 32.0)) * 32,
                      32, 4000);
  };
  return {align(image.cols), align(image.rows)};
}

Quad ordered_quad(const cv::RotatedRect& rect) {
  Quad points;
  rect.points(points.data());
  std::sort(points.begin(), points.end(), [](const auto& a, const auto& b) {
    return std::tie(a.x, a.y) < std::tie(b.x, b.y);
  });
  if (points[0].y > points[1].y) std::swap(points[0], points[1]);
  if (points[2].y > points[3].y) std::swap(points[2], points[3]);
  return {points[0], points[2], points[3], points[1]};
}

double box_score(const cv::Mat& probabilities, const Quad& quad) {
  const auto bounds = cv::boundingRect(std::vector<cv::Point2f>(quad.begin(), quad.end())) &
                      cv::Rect(0, 0, probabilities.cols, probabilities.rows);
  if (bounds.empty()) return 0;
  std::vector<cv::Point> points;
  points.reserve(quad.size());
  for (const auto& point : quad) {
    points.emplace_back(static_cast<int>(point.x - static_cast<float>(bounds.x)),
                        static_cast<int>(point.y - static_cast<float>(bounds.y)));
  }
  cv::Mat mask = cv::Mat::zeros(bounds.size(), CV_8UC1);
  cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{points}, cv::Scalar(1));
  return cv::mean(probabilities(bounds), mask)[0];
}

std::vector<TextRegion> regions(const Tensor& shrink_map, const cv::Size& original,
                                const OcrOptions& options) {
  const auto cpu = shrink_map.to(torch::kCPU).contiguous();
  cv::Mat probabilities(static_cast<int>(cpu.size(2)), static_cast<int>(cpu.size(3)),
                        CV_32FC1, cpu.data_ptr<float>());
  cv::Mat bitmap;
  cv::compare(probabilities, options.pixel_threshold, bitmap, cv::CMP_GT);
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(bitmap, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
  const auto count = std::min(contours.size(), options.max_candidates);
  std::vector<TextRegion> output;
  for (std::size_t i = 0; i < count; ++i) {
    auto rect = cv::minAreaRect(contours[i]);
    if (std::min(rect.size.width, rect.size.height) < 3) continue;
    const auto score = box_score(probabilities, ordered_quad(rect));
    if (score < options.box_threshold) continue;
    // The input to unclip is a rectangle. Its round offset has the
    // same long and short extents as this expanded rectangle.
    const auto distance = static_cast<float>(options.unclip_ratio) * rect.size.area() /
                          (2 * (rect.size.width + rect.size.height));
    rect.size.width += 2 * distance;
    rect.size.height += 2 * distance;
    if (std::min(rect.size.width, rect.size.height) < 5) continue;
    TextRegion region{{}, score};
    auto points = ordered_quad(rect);
    for (std::size_t j = 0; j < points.size(); ++j) {
      const auto x = std::nearbyint(points[j].x * static_cast<float>(original.width) /
                                    static_cast<float>(probabilities.cols));
      const auto y = std::nearbyint(points[j].y * static_cast<float>(original.height) /
                                    static_cast<float>(probabilities.rows));
      region.vertices[j] = {std::clamp(x, 0.F, static_cast<float>(original.width - 1)),
                            std::clamp(y, 0.F, static_cast<float>(original.height - 1))};
    }
    output.push_back(region);
  }
  std::stable_sort(output.begin(), output.end(), [](const auto& a, const auto& b) {
    return std::tie(a.vertices[0].y, a.vertices[0].x) <
           std::tie(b.vertices[0].y, b.vertices[0].x);
  });
  for (std::size_t i = 1; i < output.size(); ++i) {
    for (std::size_t j = i; j > 0; --j) {
      const auto& a = output[j - 1].vertices[0];
      const auto& b = output[j].vertices[0];
      if (std::abs(a.y - b.y) >= 10 || b.x >= a.x) break;
      std::swap(output[j - 1], output[j]);
    }
  }
  return output;
}

cv::Mat crop_line(const cv::Mat& image, const TextRegion& region, bool* rotated = nullptr) {
  Quad points;
  for (std::size_t i = 0; i < points.size(); ++i) {
    points[i] = {region.vertices[i].x, region.vertices[i].y};
  }
  const auto width = static_cast<int>(std::max(cv::norm(points[1] - points[0]),
                                               cv::norm(points[2] - points[3])));
  const auto height = static_cast<int>(std::max(cv::norm(points[3] - points[0]),
                                                cv::norm(points[2] - points[1])));
  if (width < 2 || height < 2) return {};
  const auto w = static_cast<float>(width);
  const auto h = static_cast<float>(height);
  if (std::abs(cv::contourArea(std::vector<cv::Point2f>(points.begin(), points.end()))) < 1) {
    return {};
  }
  const Quad dest{{{0, 0}, {w, 0}, {w, h}, {0, h}}};
  cv::Mat crop;
  cv::warpPerspective(image, crop, cv::getPerspectiveTransform(points.data(), dest.data()),
                      {width, height}, cv::INTER_CUBIC, cv::BORDER_REPLICATE);
  const bool rotate = h >= 1.5F * w;
  if (rotated) *rotated = rotate;
  if (rotate) cv::rotate(crop, crop, cv::ROTATE_90_COUNTERCLOCKWISE);
  return crop;
}

int resized_line_width(const cv::Mat& crop, int height) {
  return static_cast<int>(std::ceil(static_cast<double>(height) * crop.cols / crop.rows));
}

cv::Mat resize_line(const cv::Mat& crop, int height, int width) {
  const auto actual = std::min(width, resized_line_width(crop, height));
  cv::Mat resized;
  cv::resize(crop, resized, {actual, height});
  return resized;
}

void write_line(const cv::Mat& resized, const Tensor& canvas, cv::Mat& interleaved) {
  const auto width = static_cast<std::size_t>(canvas.size(2));
  resized.convertTo(interleaved, CV_32FC3, 1.0 / 127.5, -1.0);
  split_rgb_into_bgr_planes(interleaved, canvas.data_ptr<float>(), resized.rows * width, width);
  if (resized.cols < canvas.size(2)) {
    canvas.narrow(2, resized.cols, canvas.size(2) - resized.cols).zero_();
  }
}

struct PreparedLine {
  std::size_t index;
  cv::Mat resized_rgb;
  cv::Size crop;
  int resized_width;
};

Tensor prepare_line_batch(std::vector<PreparedLine>& items, int width) {
  auto input = torch::empty({static_cast<std::int64_t>(items.size()), 3, kTextHeight, width},
                            torch::kFloat32);
  cv::Mat interleaved;
  for (std::size_t j = 0; j < items.size(); ++j) {
    write_line(items[j].resized_rgb, input.select(0, j), interleaved);
    items[j].resized_rgb.release();
  }
  return input;
}

std::vector<OcrLine> split_words(const OcrLine& line, const PreparedLine& prepared,
                                 const Tensor& probabilities, std::int64_t space_token,
                                 const cv::Size& page, double minimum_recognition_score) {
  constexpr std::size_t kMaxWords = 16;
  constexpr double kMinimumSpaceConfidence = 0.5;
  auto [scores, indices] = probabilities.max(1);
  const auto host_scores = scores.to(torch::kCPU, torch::kFloat64).contiguous();
  const auto host_indices = indices.cpu().contiguous();
  const auto score = host_scores.accessor<double, 1>();
  const auto token = host_indices.accessor<std::int64_t, 1>();
  const auto& text = line.recognition.text;
  const float width = static_cast<float>(prepared.crop.width);
  const float height = static_cast<float>(prepared.crop.height);
  const Quad crop{{{0, 0}, {width, 0}, {width, height}, {0, height}}};
  Quad source;
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = {line.region.vertices[i].x, line.region.vertices[i].y};
  const auto inverse = cv::getPerspectiveTransform(crop.data(), source.data());
  std::vector<OcrLine> words;
  float start = 0;
  std::size_t start_char = 0;
  double confidence = 0;
  std::int64_t count = 0;
  std::int64_t previous = 0;
  for (std::int64_t step = 0; step <= probabilities.size(0); ++step) {
    const bool last = step == probabilities.size(0);
    if (!last) {
      const auto id = token[step];
      const bool retain = id != 0 && id != previous;
      previous = id;
      if (!retain) continue;
      if (id != space_token) {
        confidence += score[step];
        ++count;
        continue;
      }
      if (score[step] < kMinimumSpaceConfidence) return {};
    }
    if (count == 0 || words.size() == kMaxWords) return {};
    // The CTC horizontal stride is eight pixels on the unpadded resized line.
    const float end = last ? width : static_cast<float>(
        (8.0 * static_cast<double>(step) + 4.0) / prepared.resized_width) * width;
    if (end - start < 2 || (!last && width - end < 2)) return {};
    const auto end_char = last ? text.size() : text.find(' ', start_char);
    if (end_char == std::string::npos || end_char == start_char) return {};
    const double word_confidence = confidence / static_cast<double>(count);
    if (word_confidence < minimum_recognition_score) return {};
    const std::vector<cv::Point2f> interval{{start, 0}, {end, 0}, {end, height}, {start, height}};
    std::vector<cv::Point2f> projected;
    cv::perspectiveTransform(interval, projected, inverse);
    for (auto& point : projected) {
      if (!std::isfinite(point.x) || !std::isfinite(point.y)) return {};
      point.x = std::clamp(point.x, 0.F, static_cast<float>(page.width - 1));
      point.y = std::clamp(point.y, 0.F, static_cast<float>(page.height - 1));
    }
    if (!cv::isContourConvex(projected) || std::abs(cv::contourArea(projected)) < 1) return {};
    OcrLine word{line.region, {text.substr(start_char, end_char - start_char), word_confidence}};
    for (std::size_t i = 0; i < word.region.vertices.size(); ++i)
      word.region.vertices[i] = {projected[i].x, projected[i].y};
    words.push_back(std::move(word));
    start = end;
    start_char = end_char + 1;
    confidence = 0;
    count = 0;
  }
  if (words.size() < 2) return {};
  return words;
}

}  // namespace

Tensor prepare_ocr_line(const Tensor& rgb_line, int canvas_width, int height) {
  validate_rgb(rgb_line);
  if ((height != 32 && height != 48 && height != 64) ||
      canvas_width < 5 || canvas_width > kMaxTextWidth) {
    throw InvalidArgument("Invalid OCR text line canvas size");
  }
  const auto source = rgb_line.contiguous();
  const auto resized = resize_line(rgb_view(source), height, canvas_width);
  auto canvas = torch::empty({3, height, canvas_width}, torch::kFloat32);
  cv::Mat interleaved;
  write_line(resized, canvas, interleaved);
  return canvas;
}

Tensor prepare_ocr_detection(const Tensor& rgb_image, int height, int width) {
  validate_rgb(rgb_image);
  if (height < 32 || height > 4000 || width < 32 || width > 4000 ||
      height % 32 != 0 || width % 32 != 0) {
    throw InvalidArgument("DB canvas must use multiples of 32 in [32,4000]");
  }
  const auto source = rgb_image.contiguous();
  return prepare_detection(rgb_view(source), {width, height});
}

std::vector<TextRegion> decode_ocr_regions(const Tensor& shrink_map, int original_height,
                                          int original_width, const OcrOptions& options) {
  verify_options(options);
  if (!shrink_map.defined() || shrink_map.scalar_type() != torch::kFloat32 ||
      shrink_map.dim() != 4 || shrink_map.size(0) != 1 || shrink_map.size(1) != 1 ||
      shrink_map.size(2) < 1 || shrink_map.size(2) > 4000 ||
      shrink_map.size(3) < 1 || shrink_map.size(3) > 4000 ||
      original_height < 1 || original_height > 16384 ||
      original_width < 1 || original_width > 16384) {
    throw InvalidArgument("Invalid DB probability map or original image shape");
  }
  return regions(shrink_map, {original_width, original_height}, options);
}

double ocr_intersection_area(const std::array<OcrPoint, 4>& a,
                             const std::array<OcrPoint, 4>& b) {
  const auto polygon = [](const auto& quad) {
    std::vector<cv::Point2f> points;
    for (const auto& p : quad) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y))
        throw InvalidArgument("Nonfinite OCR quadrilateral");
      points.emplace_back(p.x, p.y);
    }
    if (cv::isContourConvex(points)) return points;
    // Removing a vertex on its neighbors' segment preserves the region exactly.
    for (std::size_t i = 0; i < points.size(); ++i) {
      const auto a = points[(i + 3) % 4];
      const auto b = points[i];
      const auto c = points[(i + 1) % 4];
      const cv::Point2d ab = cv::Point2d(b) - cv::Point2d(a);
      const cv::Point2d cb = cv::Point2d(b) - cv::Point2d(c);
      if (ab.cross(cb) == 0 && ab.dot(cb) <= 0) {
        points.erase(points.begin() + i);
        break;
      }
    }
    return points;
  };
  const auto lhs = polygon(a);
  const auto rhs = polygon(b);
  if (!cv::isContourConvex(lhs) || !cv::isContourConvex(rhs)) return 0;
  std::vector<cv::Point2f> intersection;
  return std::max(0.F, cv::intersectConvexConvex(lhs, rhs, intersection));
}

DetectionTargets make_db_targets(std::int64_t height, std::int64_t width,
                                 std::span<const TextAnnotation> annotations,
                                 double epoch_fraction) {
  if (height < 1 || width < 1 || height > 4000 || width > 4000 ||
      annotations.size() > 3000 || !(epoch_fraction >= 0 && epoch_fraction <= 1)) {
    throw InvalidArgument("Invalid DB target canvas or epoch fraction");
  }
  DetectionTargets result{torch::zeros({height, width}, torch::kFloat32),
                          torch::ones({height, width}, torch::kFloat32),
                          torch::full({height, width}, 0.3F, torch::kFloat32),
                          torch::zeros({height, width}, torch::kFloat32)};
  const int rows = static_cast<int>(height);
  const int cols = static_cast<int>(width);
  cv::Mat shrink(rows, cols, CV_32FC1, result.shrink.data_ptr<float>());
  cv::Mat mask(rows, cols, CV_32FC1, result.shrink_mask.data_ptr<float>());
  auto border = result.threshold.accessor<float, 2>();
  auto border_mask = result.threshold_mask.accessor<float, 2>();
  const auto ratio = 0.4 + 0.2 * epoch_fraction;
  std::uint64_t covered = 0;
  for (const auto& annotation : annotations) {
    std::vector<cv::Point2f> vertices;
    std::vector<cv::Point> raster;
    for (const auto& p : annotation.vertices) {
      if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        throw InvalidArgument("Nonfinite DB annotation coordinate");
      }
      vertices.emplace_back(std::clamp(p.x, 0.F, static_cast<float>(cols - 1)),
                            std::clamp(p.y, 0.F, static_cast<float>(rows - 1)));
      raster.emplace_back(static_cast<int>(vertices.back().x),
                          static_cast<int>(vertices.back().y));
    }
    const auto bounds = cv::boundingRect(vertices);
    const auto area = cv::contourArea(vertices);
    if (annotation.ignore || area < 1 || std::min(bounds.width, bounds.height) < 9) {
      cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{raster}, cv::Scalar(0));
      continue;
    }
    if (!cv::isContourConvex(vertices)) {
      throw InvalidArgument("DB target generator requires ordered convex quadrilaterals");
    }
    const auto distance = area * (1 - ratio * ratio) / cv::arcLength(vertices, true);
    const auto margin = static_cast<int>(std::ceil(distance));
    const auto roi = cv::Rect(bounds.x - margin, bounds.y - margin,
                             bounds.width + 2 * margin, bounds.height + 2 * margin) &
                     cv::Rect(0, 0, cols, rows);
    covered += static_cast<std::uint64_t>(roi.area());
    if (covered > 64000000) throw ResourceExhausted("DB annotation raster work budget exceeded");
    bool has_shrink = false;
    for (int y = roi.y; y < roi.y + roi.height; ++y) {
      for (int x = roi.x; x < roi.x + roi.width; ++x) {
        const auto signed_distance = cv::pointPolygonTest(
            vertices, cv::Point2f(static_cast<float>(x), static_cast<float>(y)), true);
        if (signed_distance >= distance) {
          shrink.at<float>(y, x) = 1;
          has_shrink = true;
        }
        if (signed_distance >= -distance) {
          border_mask[y][x] = 1;
          border[y][x] = std::max(border[y][x], static_cast<float>(
              0.3 + 0.4 * std::max(0.0, 1.0 - std::abs(signed_distance) / distance)));
        }
      }
    }
    if (!has_shrink) {
      cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{raster}, cv::Scalar(0));
    }
  }
  return result;
}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    std::span<const std::byte> detector_weights, std::span<const std::byte> recognizer_weights,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(OcrDetector(PpOcrV6TinyDet(detector_weights)), PpOcrV6TinyRec(recognizer_weights),
                          dictionary, device, options) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    OcrDetector detector, OcrRecognizer recognizer, std::span<const std::byte> dictionary,
    const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options,
                          std::visit([](auto&& model) -> PageDetector { return std::move(model); },
                                     std::move(detector)),
                          std::move(recognizer), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6SmallDet detector, OcrRecognizer recognizer, std::span<const std::byte> dictionary,
    const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          std::move(recognizer), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6SmallDetTraining detector, OcrRecognizer recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          std::move(recognizer), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6MediumDet detector, OcrRecognizer recognizer, std::span<const std::byte> dictionary,
    const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          std::move(recognizer), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    const Device& device, const OcrOptions& options, PageDetector detector,
    OcrRecognizer recognizer, std::span<const std::byte> dictionary)
    : PpOcrV6TinyPipeline(device, options, std::move(detector),
                          std::visit([](auto&& model) -> RecognizerModel { return std::move(model); },
                                     std::move(recognizer)),
                          dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    DetectorModel detector, PpOcrV6SmallRecTraining recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, page_detector(std::move(detector)),
                          RecognizerModel(std::move(recognizer)), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    DetectorModel detector, PpOcrV6MediumRecTraining recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, page_detector(std::move(detector)),
                          RecognizerModel(std::move(recognizer)), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6MediumDet detector, PpOcrV6SmallRecTraining recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          RecognizerModel(std::move(recognizer)), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6MediumDet detector, PpOcrV6MediumRecTraining recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          RecognizerModel(std::move(recognizer)), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6MediumDetTraining detector, OcrRecognizer recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          std::move(recognizer), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6MediumDetTraining detector, PpOcrV6SmallRecTraining recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          RecognizerModel(std::move(recognizer)), dictionary) {}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    PpOcrV6MediumDetTraining detector, PpOcrV6MediumRecTraining recognizer,
    std::span<const std::byte> dictionary, const Device& device, const OcrOptions& options)
    : PpOcrV6TinyPipeline(device, options, PageDetector(std::move(detector)),
                          RecognizerModel(std::move(recognizer)), dictionary) {}

PpOcrV6TinyPipeline::PageDetector PpOcrV6TinyPipeline::page_detector(DetectorModel detector) {
  return std::visit([](auto&& model) -> PageDetector { return std::move(model); },
                    std::move(detector));
}

PpOcrV6TinyPipeline::PpOcrV6TinyPipeline(
    const Device& device, const OcrOptions& options, PageDetector detector,
    RecognizerModel recognizer, std::span<const std::byte> dictionary)
    : options_(verify_options(options)), device_(device), detector_(std::move(detector)),
      recognizer_(std::move(recognizer)),
      dictionary_((std::holds_alternative<PpOcrV6SmallRecTraining>(recognizer_) ||
                   std::holds_alternative<PpOcrV6MediumRecTraining>(recognizer_))
          ? Dictionary(std::in_place_type<PpOcrV6SmallDictionary>, dictionary)
          : Dictionary(std::in_place_type<PpOcrV6TinyDictionary>, dictionary)) {
  const auto setup = [&](auto& model) {
    if (!model) throw InvalidArgument("OCR network is empty");
    model->to(device_);
    model->eval();
  };
  std::visit(setup, detector_);
  std::visit(setup, recognizer_);
}

std::vector<OcrLine> PpOcrV6TinyPipeline::recognize(const Tensor& rgb_image) {
  validate_rgb(rgb_image);
  torch::NoGradGuard guard;
  const auto source = rgb_image.contiguous();
  const auto rgb = rgb_view(source);
  const auto detected = [&] {
    auto detection_image = rgb;
    if (options_.detection_resize == OcrDetectionResize::paddle_short_side &&
        rgb.rows + rgb.cols < 64) {
      cv::copyMakeBorder(rgb, detection_image, 0, std::max(0, 32 - rgb.rows), 0,
                         std::max(0, 32 - rgb.cols), cv::BORDER_CONSTANT);
    }
    const auto input = prepare_detection(
        detection_image, detection_canvas(detection_image, options_)).unsqueeze(0).to(device_);
    const auto shrink = std::visit([&](auto& model) {
      if constexpr (requires { model->detect(input); }) {
        return model->detect(input).narrow(1, 0, 1);
      } else {
        if (input.device().is_cpu()) {
          c10::InferenceMode inference;
          return model->forward(input);
        }
        return model->forward(input);
      }
    }, detector_);
    return regions(shrink, rgb.size(), options_);
  }();
  const auto word_mode = options_.granularity == OcrOutputGranularity::word;
  const auto space_token = word_mode ? std::visit([](const auto& dictionary) {
    return dictionary.encode(" ").front();
  }, dictionary_) : 0;
  std::vector<OcrLine> output;
  std::vector<bool> recognized;
  std::map<std::size_t, std::vector<OcrLine>> words;
  // Bound the prepared images in each window while keeping same-width rows batched.
  for (std::size_t first = 0; first < detected.size(); first += options_.recognition_batch_size) {
    const auto count = std::min(options_.recognition_batch_size, detected.size() - first);
    output.resize(first + count);
    recognized.resize(first + count, false);
    std::map<int, std::vector<PreparedLine>> batches;
    for (std::size_t i = first; i < first + count; ++i) {
      bool rotated = false;
      const auto crop = crop_line(rgb, detected[i], &rotated);
      if (crop.empty()) continue;
      const auto actual = resized_line_width(crop, kTextHeight);
      const auto width = std::clamp(actual, 320, kMaxTextWidth);
      auto resized = resize_line(crop, kTextHeight, width);
      const int resized_width = rotated ? 0 : resized.cols;
      batches[width].push_back({i, std::move(resized), crop.size(), resized_width});
    }
    for (auto& [width, items] : batches) {
      const auto batch = prepare_line_batch(items, width).to(device_);
      const auto probabilities = std::visit([&](auto& model) {
        if constexpr (std::is_same_v<std::decay_t<decltype(model)>, PpOcrV6TinyRec>)
          return model->forward(batch);
        else
          return model->recognize(batch);
      }, recognizer_);
      auto decoded = std::visit([&](const auto& dictionary) {
        return dictionary.decode(probabilities);
      }, dictionary_);
      for (std::size_t j = 0; j < items.size(); ++j) {
        const auto index = items[j].index;
        if (decoded[j].confidence < options_.minimum_recognition_score) continue;
        output[index] = {detected[index], std::move(decoded[j])};
        recognized[index] = true;
        const auto& text = output[index].recognition.text;
        if (word_mode && items[j].resized_width != 0 && text.find(' ') != std::string::npos &&
            text.front() != ' ' && text.back() != ' ' && text.find("  ") == std::string::npos) {
          auto pieces = split_words(output[index], items[j], probabilities.select(0, j), space_token,
                                    rgb.size(), options_.minimum_recognition_score);
          if (!pieces.empty()) words.emplace(index, std::move(pieces));
        }
      }
    }
  }
  if (!words.empty()) {
    std::vector<OcrLine> expanded;
    expanded.reserve(output.size());
    for (std::size_t i = 0; i < output.size(); ++i) {
      if (!recognized[i]) continue;
      const auto parts = words.find(i);
      if (parts == words.end()) expanded.push_back(std::move(output[i]));
      else expanded.insert(expanded.end(), std::make_move_iterator(parts->second.begin()),
                           std::make_move_iterator(parts->second.end()));
    }
    return expanded;
  }
  std::size_t kept = 0;
  for (std::size_t i = 0; i < output.size(); ++i) {
    if (!recognized[i]) continue;
    if (kept != i) output[kept] = std::move(output[i]);
    ++kept;
  }
  output.resize(kept);
  return output;
}

}  // namespace jyppx::liuding::models::ocr
