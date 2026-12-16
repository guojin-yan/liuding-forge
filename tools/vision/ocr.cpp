// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "ocr.hpp"
#include "ocr_gradient_check.hpp"

#include <jyppx/liuding/data_image/image_decoder.hpp>
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/foundation/random.hpp>
#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/interop/file_state_archive.hpp>
#include <jyppx/liuding/vision/models/ocr/pipeline.hpp>

#include <ATen/ops/_foreach_add.h>
#include <ATen/ops/_foreach_copy.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/Context.h>
#include <ATen/Parallel.h>
#include <torch/nn/modules/batchnorm.h>
#include <torch/optim/adam.h>
#include <torch/serialize/archive.h>
#include <torch/version.h>

#if defined(_WIN32) && defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && \
    TORCH_VERSION_MINOR == 14 && TORCH_VERSION_PATCH == 0
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <type_traits>

namespace vision_ocr_cli {
namespace {

namespace j = jyppx::liuding;
namespace o = j::models::ocr;
namespace im = j::data::image;
namespace fs = std::filesystem;
using Json = nlohmann::json;
using torch::Device;
using torch::Tensor;
constexpr std::uint64_t kMetadataBytes = 1U << 20;
constexpr std::uint64_t kStateBytes = 256U << 20;
constexpr std::uint64_t kSmallRecStateBytes = 384U << 20;
constexpr std::uint64_t kMediumRecStateBytes = 704U << 20;
constexpr std::uint64_t kMediumDetStateBytes = 384U << 20;
constexpr auto kParticipant = "ppocrv6-tiny";

std::string_view detector_name(DetectorCapacity detector) {
  switch (detector) {
    case DetectorCapacity::tiny: return "ppocrv6_tiny_det";
    case DetectorCapacity::small_capacity: return o::ppocrv6_small_det_name;
    case DetectorCapacity::medium: return o::ppocrv6_medium_det_name;
  }
  throw j::InvalidArgument("Unknown OCR detector model");
}

std::string_view recognizer_name(Recognizer recognizer) {
  switch (recognizer) {
    case Recognizer::tiny: return o::ppocrv6_tiny_rec_name;
    case Recognizer::small_capacity: return o::ppocrv6_small_rec_name;
    case Recognizer::medium: return o::ppocrv6_medium_rec_name;
  }
  throw j::InvalidArgument("Unknown OCR recognition model");
}

std::uint64_t checkpoint_limit(Recognizer recognizer, DetectorCapacity detector) {
  if (detector == DetectorCapacity::medium) return kMediumDetStateBytes;
  switch (recognizer) {
    case Recognizer::tiny: return kStateBytes;
    case Recognizer::small_capacity: return kSmallRecStateBytes;
    case Recognizer::medium: return kMediumRecStateBytes;
  }
  throw j::InvalidArgument("Unknown OCR recognition model");
}

void configure_cpu_inference(const Device& device) {
#if defined(_WIN32) && defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && \
    TORCH_VERSION_MINOR == 14 && TORCH_VERSION_PATCH == 0
  if (!device.is_cpu()) return;
  // This OpenBLAS build commits a 128 MiB scratch buffer per active BLAS worker.
  const auto blas = GetModuleHandleW(L"rocm-openblas.dll");
  if (!blas) return;
  using SetThreads = void (*)(int);
  const auto set_threads = reinterpret_cast<SetThreads>(
      GetProcAddress(blas, "openblas_set_num_threads"));
  if (!set_threads) return;
  set_threads(1);
  // ATen prefers its BLAS-based fallback for many 1x1 convolutions with only
  // one intra-op thread. Allow oneDNN to handle these convolutions in parallel.
  if (at::hasMKLDNN() && at::globalContext().userEnabledMkldnn() &&
      at::get_num_threads() == 1)
    at::set_num_threads(2);
#else
  (void)device;
#endif
}

std::string read(const fs::path& path, std::uint64_t limit) {
  const auto bytes = fs::file_size(path);
  if (bytes == 0 || bytes > limit)
    throw j::ResourceExhausted("Invalid OCR input file size");
  std::string result(static_cast<std::size_t>(bytes), '\0');
  std::ifstream input(path, std::ios::binary);
  input.read(result.data(), static_cast<std::streamsize>(bytes));
  if (!input || input.peek() != std::char_traits<char>::eof())
    throw j::IoError("OCR input file changed or could not be read");
  return result;
}

auto bytes(std::string_view value) { return std::as_bytes(std::span(value)); }

std::string string_from(std::span<const std::byte> value) {
  return {reinterpret_cast<const char*>(value.data()), value.size()};
}

Tensor image(const std::string& encoded) {
  im::ImageDecodeOptions options;
  options.channels = im::ImageChannels::rgb;
  options.layout = im::ImageLayout::hwc;
  options.limits.max_dimension = 16384;
  options.limits.max_pixels = 64000000;
  auto decoded = im::decode_image(bytes(encoded), options);
  if (decoded.tensor.scalar_type() != torch::kUInt8)
    throw j::InvalidArgument("OCR images must decode to uint8 RGB");
  return decoded.tensor;
}

void fields(const Json& value,
            std::initializer_list<std::string_view> allowed) {
  if (!value.is_object()) throw j::InvalidArgument("Expected OCR JSON object");
  for (auto it = value.begin(); it != value.end(); ++it) {
    if (std::find(allowed.begin(), allowed.end(), it.key()) == allowed.end())
      throw j::InvalidArgument("Unknown OCR field: " + it.key());
  }
}

fs::path resolve(const fs::path& base, const Json& value) {
  const auto& text = value.get_ref<const std::string&>();
  const fs::path path(std::u8string(text.begin(), text.end()));
  if (path.empty()) throw j::InvalidArgument("Empty OCR input path");
  return (base / path).lexically_normal();
}

o::PpOcrV6TinyNrtrMode parse_nrtr_mode(const Json& json) {
  const auto mode = json.value("nrtr_mode", std::string("legacy"));
  if (mode == "legacy") return o::PpOcrV6TinyNrtrMode::legacy;
  if (mode == "paddle") return o::PpOcrV6TinyNrtrMode::paddle;
  if (mode == "paddle_3_7") return o::PpOcrV6TinyNrtrMode::paddle_3_7;
  throw j::InvalidArgument("OCR nrtr_mode must be legacy, paddle, or paddle_3_7");
}

struct Recipe {
  bool recognition;
  DetectorCapacity detector;
  Recognizer recognizer;
  fs::path manifest;
  fs::path dictionary_path;
  std::string dictionary;
  Device device;
  int height;
  int width;
  std::size_t batch;
  std::uint64_t epochs;
  std::uint64_t seed;
  double learning_rate;
  bool paddle_cosine;
  std::uint64_t warmup_epochs;
  double l2;
  double ctc_l2;
  double ctc_hidden_l2;
  o::PpOcrV6TinyNrtrMode nrtr_mode;
  std::optional<double> paddle_ema_decay;
  bool multi_scale_recognition;
  bool freeze_recognition_backbone;
  bool freeze_detection_bn_stats;

  Json identity() const {
    Json result{{"task", recognition ? "rec" : "det"},
                {"device", device.str()},
                {"height", height},
                {"width", width},
                {"batch", batch},
                {"epochs", epochs},
                {"seed", seed},
                {"learning_rate", learning_rate},
                {"dictionary_sha256",
                 recognition ? j::sha256_hex(bytes(dictionary)) : ""}};
    if (detector != DetectorCapacity::tiny) result["det_model"] = detector_name(detector);
    if (recognizer != Recognizer::tiny) result["rec_model"] = recognizer_name(recognizer);
    if (multi_scale_recognition) result["rec_sampling"] = "multi_scale";
    if (freeze_recognition_backbone) result["rec_freeze_backbone"] = true;
    if (freeze_detection_bn_stats) result["det_freeze_bn_stats"] = true;
    if (nrtr_mode == o::PpOcrV6TinyNrtrMode::paddle) result["nrtr_mode"] = "paddle";
    if (nrtr_mode == o::PpOcrV6TinyNrtrMode::paddle_3_7) result["nrtr_mode"] = "paddle_3_7";
    if (l2 != 0) result["l2"] = l2;
    if (ctc_l2 != 0) result["ctc_l2"] = ctc_l2;
    if (ctc_hidden_l2 != 0) result["ctc_hidden_l2"] = ctc_hidden_l2;
    if (paddle_cosine) {
      result["lr_schedule"] = "paddle_cosine";
      result["warmup_epochs"] = warmup_epochs;
    }
    if (paddle_ema_decay) result["paddle_ema_decay"] = *paddle_ema_decay;
    return result;
  }
};

std::optional<double> parse_paddle_ema_decay(const Json& json) {
  const auto value = json.find("paddle_ema_decay");
  if (value == json.end()) return std::nullopt;
  if (json.at("task") != "det")
    throw j::InvalidArgument("OCR paddle_ema_decay requires a detection recipe");
  if (value->is_number()) {
    const auto decay = value->get<double>();
    if (std::isfinite(decay) && decay >= 0 && decay < 1) return decay;
  }
  throw j::InvalidArgument("OCR paddle_ema_decay must be a number in [0,1)");
}

DetectorCapacity parse_detector(const Json& json) {
  const auto model = json.find("det_model");
  if (model == json.end()) return DetectorCapacity::tiny;
  if (json.at("task") != "det")
    throw j::InvalidArgument("OCR det_model requires a detection recipe");
  if (const auto* name = model->get_ptr<const Json::string_t*>())
    return parse_detector_name(*name);
  throw j::InvalidArgument("Unknown OCR detector model");
}

Recognizer parse_recognizer(const Json& json) {
  const auto model = json.find("rec_model");
  if (model == json.end()) return Recognizer::tiny;
  if (json.at("task") != "rec")
    throw j::InvalidArgument("OCR rec_model requires a recognition recipe");
  if (const auto* name = model->get_ptr<const Json::string_t*>())
    return parse_recognizer_name(*name);
  throw j::InvalidArgument("Unknown OCR recognition model");
}

Recipe parse_recipe(const fs::path& path, const Json& json, bool training) {
  fields(json, {"schema_version", "task", "manifest", "dictionary", "device",
                "height", "width", "batch", "epochs", "seed", "learning_rate",
                "l2", "ctc_l2", "ctc_hidden_l2", "nrtr_mode", "lr_schedule",
                "warmup_epochs", "paddle_ema_decay", "det_model", "rec_model",
                "rec_sampling", "rec_freeze_backbone", "det_freeze_bn_stats"});
  const auto task = json.at("task").get<std::string>();
  if (json.at("schema_version") != 1 || (task != "rec" && task != "det"))
    throw j::InvalidArgument("Unsupported OCR recipe version or task");
  for (const auto* key : {"height", "width", "batch", "epochs", "seed",
                          "warmup_epochs"}) {
    if (json.contains(key) && !json.at(key).is_number_unsigned())
      throw j::InvalidArgument(
          std::string("OCR recipe requires an unsigned integer: ") + key);
  }
  const auto schedule = json.find("lr_schedule");
  bool paddle_cosine = false;
  if (schedule != json.end()) {
    if (*schedule != "constant" && *schedule != "paddle_cosine")
      throw j::InvalidArgument("OCR lr_schedule must be constant or paddle_cosine");
    paddle_cosine = *schedule == "paddle_cosine";
  }
  const auto warmup_epochs = json.value("warmup_epochs", std::uint64_t{0});
  if (!paddle_cosine && warmup_epochs != 0)
    throw j::InvalidArgument("OCR warmup_epochs requires paddle_cosine");
  const bool rec = task == "rec";
  const auto recognizer = parse_recognizer(json);
  const bool light_svtr = recognizer != Recognizer::tiny;
  const auto detector = parse_detector(json);
  const auto sampling = json.find("rec_sampling");
  if (sampling != json.end() &&
      (!light_svtr || (*sampling != "fixed" && *sampling != "multi_scale")))
    throw j::InvalidArgument("OCR rec_sampling requires small or medium recognition and fixed or multi_scale");
  const bool multi_scale_rec = sampling != json.end() && *sampling == "multi_scale";
  const auto freeze_backbone = json.find("rec_freeze_backbone");
  if (freeze_backbone != json.end() && (!light_svtr || !freeze_backbone->is_boolean()))
    throw j::InvalidArgument("OCR rec_freeze_backbone requires small or medium recognition and a boolean");
  const auto freeze_bn = json.find("det_freeze_bn_stats");
  if (freeze_bn != json.end() &&
      (detector == DetectorCapacity::tiny || !freeze_bn->is_boolean()))
    throw j::InvalidArgument("OCR det_freeze_bn_stats requires small or medium detection and a boolean");
  if (!rec && json.contains("dictionary"))
    throw j::InvalidArgument("Detection recipe takes no dictionary");
  if (!rec && json.contains("nrtr_mode"))
    throw j::InvalidArgument("Detection recipe takes no nrtr_mode");
  if (!rec && json.contains("ctc_l2"))
    throw j::InvalidArgument("Detection recipe takes no ctc_l2");
  if (!rec && json.contains("ctc_hidden_l2"))
    throw j::InvalidArgument("Detection recipe takes no ctc_hidden_l2");
  if (light_svtr && json.contains("ctc_hidden_l2"))
    throw j::InvalidArgument("PP-OCRv6 small and medium have a single CTC projection");
  const auto nrtr_mode = light_svtr && !json.contains("nrtr_mode")
      ? o::PpOcrV6TinyNrtrMode::paddle_3_7 : parse_nrtr_mode(json);
  if (light_svtr && nrtr_mode != o::PpOcrV6TinyNrtrMode::paddle_3_7)
    throw j::InvalidArgument("PP-OCRv6 small and medium require nrtr_mode paddle_3_7");
  const auto l2_coefficient = [&](const char* key) {
    const auto value = json.find(key);
    if (value == json.end()) return 0.0;
    if (value->is_number()) {
      const auto coefficient = value->get<double>();
      if (std::isfinite(coefficient) && coefficient >= 0) return coefficient;
    }
    throw j::InvalidArgument(std::string("OCR ") + key +
                             " must be a finite nonnegative number");
  };
  const auto base = fs::absolute(path).parent_path();
  const auto dictionary_path =
      rec ? resolve(base, json.at("dictionary")) : fs::path{};
  Recipe recipe{rec,
                detector,
                recognizer,
                resolve(base, json.at("manifest")),
                dictionary_path,
                rec ? read(dictionary_path, kMetadataBytes) : std::string{},
                Device(json.value("device", std::string("cpu"))),
                rec ? 48 : 640,
                rec ? 320 : 640,
                json.value("batch", std::size_t{2}),
                json.value("epochs", std::uint64_t{1}),
                json.value("seed", std::uint64_t{42}),
                json.value("learning_rate", 0.001),
                paddle_cosine,
                warmup_epochs,
                l2_coefficient("l2"),
                l2_coefficient("ctc_l2"),
                l2_coefficient("ctc_hidden_l2"),
                nrtr_mode,
                parse_paddle_ema_decay(json),
                multi_scale_rec,
                freeze_backbone != json.end() && freeze_backbone->get<bool>(),
                freeze_bn != json.end() && freeze_bn->get<bool>()};
  const auto dimension = [&](const char* key, int default_value) {
    const auto value =
        json.value(key, static_cast<std::uint64_t>(default_value));
    if (value > 4000)
      throw j::InvalidArgument("OCR canvas dimension exceeds 4000");
    return static_cast<int>(value);
  };
  recipe.height = dimension("height", recipe.height);
  recipe.width = dimension("width", recipe.width);
  if (multi_scale_rec && (recipe.height != 48 || recipe.width != 320))
    throw j::InvalidArgument("OCR multi_scale recognition requires the default 48 x 320 canvas");
  if (recipe.warmup_epochs > recipe.epochs)
    throw j::InvalidArgument("OCR warmup_epochs exceeds epochs");
  const bool valid_rec_height = recipe.height == 48 ||
      (training && light_svtr && (recipe.height == 32 || recipe.height == 64));
  if ((!recipe.device.is_cpu() && !recipe.device.is_cuda()) ||
      recipe.batch == 0 || recipe.batch > 64 || recipe.epochs == 0 ||
      recipe.epochs > 10000 || !std::isfinite(recipe.learning_rate) ||
      recipe.learning_rate <= 0 ||
      (rec &&
       (!valid_rec_height || recipe.width < 32 || recipe.width > 3200)) ||
      (!rec &&
       (recipe.height < 64 || recipe.height > 4000 || recipe.height % 32 ||
        recipe.width < 64 || recipe.width > 4000 || recipe.width % 32))) {
    throw j::InvalidArgument(
        "Invalid OCR recipe device, canvas, batch, epochs or learning rate");
  }
  return recipe;
}

double paddle_cosine_rate(double base, std::uint64_t update,
                          std::uint64_t warmup, std::uint64_t total) {
  if (update < warmup)
    return base * (static_cast<double>(update) / static_cast<double>(warmup));
  // Paddle starts its inner cosine at the end of warmup with T_max unchanged.
  const auto angle =
      std::numbers::pi * static_cast<double>(update - warmup) /
      static_cast<double>(total);
  return base * ((1 + std::cos(angle)) / 2);
}

struct Example {
  fs::path path;
  std::string digest;
  std::string text;
  std::vector<o::TextAnnotation> boxes;
  std::vector<std::string> transcriptions;
};

double area(const std::array<o::OcrPoint, 4>& quad,
            bool require_four_corners = false) {
  double twice_area = 0;
  for (std::size_t i = 0; i < quad.size(); ++i) {
    const auto& a = quad[i];
    const auto& b = quad[(i + 1) % quad.size()];
    if (require_four_corners) {
      const auto& c = quad[(i + 2) % quad.size()];
      const double ab_x = static_cast<double>(b.x) - a.x;
      const double ab_y = static_cast<double>(b.y) - a.y;
      const double bc_x = static_cast<double>(c.x) - b.x;
      const double bc_y = static_cast<double>(c.y) - b.y;
      if (ab_x * bc_y == ab_y * bc_x) return 0;
    }
    twice_area +=
        static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  return std::abs(twice_area) / 2;
}

constexpr auto kImageBytes = 64U << 20;

struct Dataset {
  std::vector<Example> entries;
  std::string identity;
};

enum class ManifestKind { recognition, detection, pages };

Json parse_manifest(const fs::path& path, std::string_view source,
                    ManifestKind kind) {
  if (source.starts_with("\xEF\xBB\xBF")) source.remove_prefix(3);
  if (path.extension() != ".txt") return Json::parse(source);
  auto result = Json::array();
  while (!source.empty()) {
    const auto newline = source.find('\n');
    auto line = source.substr(0, newline);
    source.remove_prefix(newline == source.npos ? source.size() : newline + 1);
    if (line.ends_with('\r')) line.remove_suffix(1);
    if (line.empty()) continue;
    const auto tab = line.find('\t');
    if (tab == line.npos || tab == 0 || tab + 1 == line.size())
      throw j::InvalidArgument("OCR TSV manifest expects path<TAB>label");
    const auto image_name = line.substr(0, tab);
    const auto label = line.substr(tab + 1);
    if (kind == ManifestKind::recognition) {
      result.push_back({{"image", image_name}, {"text", label}});
    } else {
      const auto regions = Json::parse(label);
      if (!regions.is_array() || regions.size() > 3000)
        throw j::InvalidArgument("Invalid PaddleOCR region list");
      auto boxes = Json::array();
      for (const auto& region : regions) {
        const auto& text =
            region.at("transcription").get_ref<const std::string&>();
        Json box{{"quad", region.at("points")}, {"ignore", text == "###"}};
        if (kind == ManifestKind::pages) box["text"] = text;
        boxes.push_back(std::move(box));
      }
      result.push_back({{"image", image_name}, {"boxes", std::move(boxes)}});
    }
    if (result.size() > 1000000)
      throw j::ResourceExhausted("OCR manifest entry budget exceeded");
  }
  return result;
}

Dataset load_dataset(const fs::path& path, ManifestKind kind,
                     const fs::path& output = {}) {
  require_distinct_output(output, path);
  const auto manifest = read(path, 64U << 20);
  const auto entries = parse_manifest(path, manifest, kind);
  if (!entries.is_array() || entries.empty() || entries.size() > 1000000)
    throw j::InvalidArgument("OCR manifest requires 1 through 1000000 entries");
  Dataset data;
  data.entries.reserve(entries.size());
  j::Sha256 hash;
  hash.update(bytes(manifest));
  std::map<fs::path, std::string> digests;
  const bool recognition = kind == ManifestKind::recognition;
  for (const auto& entry : entries) {
    fields(entry, {"image", recognition ? "text" : "boxes"});
    Example example;
    example.path = resolve(path.parent_path(), entry.at("image"));
    if (recognition) {
      example.text = entry.at("text").get<std::string>();
    } else {
      const auto& boxes = entry.at("boxes");
      if (!boxes.is_array() || boxes.size() > 3000)
        throw j::InvalidArgument("Invalid OCR quadrilateral list");
      for (const auto& box : boxes) {
        if (kind == ManifestKind::pages)
          fields(box, {"quad", "ignore", "text"});
        else
          fields(box, {"quad", "ignore"});
        const auto vertices =
            box.at("quad").get<std::array<std::array<float, 2>, 4>>();
        o::TextAnnotation annotation;
        annotation.ignore = box.value("ignore", false);
        for (std::size_t i = 0; i < vertices.size(); ++i) {
          const auto [x, y] = vertices[i];
          if (!(x >= 0 && x <= 16383 && y >= 0 && y <= 16383))
            throw j::InvalidArgument("Invalid OCR annotation coordinate");
          annotation.vertices[i] = {x, y};
        }
        const auto polygon_area = area(annotation.vertices, !annotation.ignore);
        if (polygon_area == 0 ||
            o::ocr_intersection_area(annotation.vertices,
                                     annotation.vertices) == 0)
          throw j::InvalidArgument(
              "OCR annotation must be an ordered convex quadrilateral");
        example.boxes.push_back(annotation);
        if (kind == ManifestKind::pages) {
          auto text = box.value("text", std::string{});
          if (!annotation.ignore && text.empty())
            throw j::InvalidArgument("Non-ignored OCR region requires text");
          example.transcriptions.push_back(std::move(text));
        }
      }
    }
    auto [it, inserted] = digests.try_emplace(example.path);
    if (inserted) {
      require_distinct_output(output, example.path);
      it->second = j::sha256_hex(bytes(read(example.path, kImageBytes)));
    }
    example.digest = it->second;
    hash.update(bytes(example.digest));
    data.entries.push_back(std::move(example));
  }
  data.identity = j::sha256_digest_hex(hash.finish());
  return data;
}

Dataset load_dataset(const Recipe& recipe, const fs::path& output) {
  require_distinct_output(output, recipe.dictionary_path);
  return load_dataset(recipe.manifest, recipe.recognition
      ? ManifestKind::recognition : ManifestKind::detection, output);
}

Tensor image(const Example& example) {
  const auto encoded = read(example.path, kImageBytes);
  if (j::sha256_hex(bytes(encoded)) != example.digest)
    throw j::CompatibilityError("OCR image changed after manifest scan");
  const auto pixels = image(encoded);
  for (const auto& box : example.boxes) {
    for (const auto& point : box.vertices) {
      if (point.x > static_cast<float>(pixels.size(1) - 1) ||
          point.y > static_cast<float>(pixels.size(0) - 1))
        throw j::InvalidArgument(
            "OCR annotation lies outside the decoded image");
    }
  }
  return pixels;
}

std::vector<std::size_t> order(std::size_t size, std::uint64_t seed,
                               std::uint64_t epoch) {
  std::vector<std::size_t> indices(size);
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  std::vector<std::uint64_t> keys(size);
  for (std::size_t i = 0; i < size; ++i)
    keys[i] = j::core::derive_seed(seed, i, epoch);
  std::stable_sort(indices.begin(), indices.end(),
                   [&](auto a, auto b) { return keys[a] < keys[b]; });
  return indices;
}

struct RecognitionBatch {
  int height;
  std::size_t first;
  std::size_t available;
  std::size_t refill;
};

class MultiScaleRecognitionBatches {
 public:
  MultiScaleRecognitionBatches(std::size_t samples, std::size_t first_batch)
      : samples_(samples), sizes_{first_batch, std::max<std::size_t>(1, first_batch * 32 / 48),
                                 std::max<std::size_t>(1, first_batch * 32 / 64)},
        cycle_size_(sizes_[0] + sizes_[1] + sizes_[2]) {}

  std::size_t size() const { return ((samples_ + cycle_size_ - 1) / cycle_size_) * heights.size(); }

  RecognitionBatch at(std::size_t index) const {
    const auto scale = index % heights.size();
    const std::array<std::size_t, 3> offsets{0, sizes_[0], sizes_[0] + sizes_[1]};
    const auto first = std::min(samples_, index / heights.size() * cycle_size_ + offsets[scale]);
    const auto available = std::min(sizes_[scale], samples_ - first);
    return {heights[scale], first, available, std::min(sizes_[scale] - available, samples_)};
  }

 private:
  static constexpr std::array heights{32, 48, 64};
  std::size_t samples_;
  std::array<std::size_t, 3> sizes_;
  std::size_t cycle_size_;
};

j::interop::FileStateArchiveOptions archive_options(bool read_only, std::uint64_t state_bytes) {
  j::interop::FileStateArchiveOptions settings;
  settings.max_artifact_bytes = state_bytes + 8 * kMetadataBytes;
  settings.max_field_bytes = state_bytes;
  settings.read_only = read_only;
  return settings;
}

using Module = std::shared_ptr<torch::nn::Module>;

class PaddleDetectionEma {
 public:
  PaddleDetectionEma(const Module& model, double decay) : decay_(decay) {
    for (const auto& parameter : model->named_parameters())
      source_.push_back(parameter.value().detach());
    for (const auto& buffer : model->named_buffers()) {
      // The native BatchNorm counters have no Paddle counterpart.
      if (buffer.value().is_floating_point()) source_.push_back(buffer.value());
    }
    std::vector<std::int64_t> sizes;
    sizes.reserve(source_.size());
    for (const auto& value : source_) sizes.push_back(value.numel());
    const auto size = std::accumulate(sizes.begin(), sizes.end(), std::int64_t{0});
    values_ = torch::zeros({size}, source_.front().options());
    shadow_ = values_.split_with_sizes(sizes);
    for (std::size_t i = 0; i < shadow_.size(); ++i)
      shadow_[i] = shadow_[i].view(source_[i].sizes());
  }

  void update(std::uint64_t previous_updates) {
    const auto decay = threshold_decay(previous_updates);
    values_.mul_(decay);
    at::_foreach_add_(shadow_, at::_foreach_mul(source_, 1.0 - decay));
  }

  void load(torch::serialize::InputArchive& state) {
    Tensor saved;
    state.read("ema", saved);
    if (!saved.is_contiguous() || saved.sizes() != values_.sizes() ||
        saved.scalar_type() != values_.scalar_type() ||
        saved.device() != values_.device())
      throw j::CompatibilityError("Invalid OCR detection EMA tensor");
    values_.copy_(saved);
  }

  void apply_for_inference(std::uint64_t updates) {
    if (updates == 0)
      throw j::CompatibilityError("OCR detection EMA has no completed updates");
    const auto decay = threshold_decay(updates - 1);
    values_.div_(1.0 - std::pow(decay, static_cast<double>(updates)));
    at::_foreach_copy_(source_, shadow_);
  }

  const Tensor& values() const noexcept { return values_; }

 private:
  double threshold_decay(std::uint64_t previous_updates) const {
    const auto step = static_cast<double>(previous_updates);
    return (std::min)(decay_, (1.0 + step) / (10.0 + step));
  }

  double decay_;
  std::vector<Tensor> source_, shadow_;
  Tensor values_;
};

void freeze_recognition_backbone(const Module& model) {
  for (const auto& child : model->named_children()) {
    if (!child.key().starts_with("stem") && !child.key().starts_with("block"))
      continue;
    child.value()->eval();
    for (auto& parameter : child.value()->parameters())
      parameter.requires_grad_(false);
  }
}

torch::optim::Adam make_optimizer(const Module& model, const Recipe& recipe) {
  const auto options = torch::optim::AdamOptions(recipe.learning_rate);
  if (!recipe.freeze_recognition_backbone && recipe.l2 == 0 &&
      recipe.ctc_l2 == 0 && recipe.ctc_hidden_l2 == 0)
    return torch::optim::Adam(model->parameters(), options);

  const auto named = model->named_parameters();
  std::vector<Tensor> global;
  std::vector<Tensor> stem, output_projection, hidden_projection;
  global.reserve(named.size());
  for (const auto& parameter : named) {
    if (recipe.freeze_recognition_backbone && !parameter.value().requires_grad())
      continue;
    const auto& key = parameter.key();
    if (recipe.ctc_l2 != 0 && (key == "ctc2.weight" || key == "ctc2.bias"))
      output_projection.push_back(parameter.value());
    else if (recipe.ctc_hidden_l2 != 0 && (key == "ctc1.weight" || key == "ctc1.bias"))
      hidden_projection.push_back(parameter.value());
    else if (recipe.l2 != 0 &&
             ((!recipe.recognition && key.starts_with("stem_")) ||
              (recipe.recognizer != Recognizer::tiny && key.starts_with("stem"))) &&
             (key.ends_with(".norm.weight") || key.ends_with(".norm.bias")))
      stem.push_back(parameter.value());
    else
      global.push_back(parameter.value());
  }
  std::vector<torch::optim::OptimizerParamGroup> groups;
  const auto add_group = [&](std::vector<Tensor>& parameters, double l2) {
    if (parameters.empty()) return;
    auto group_options = std::make_unique<torch::optim::AdamOptions>(options);
    group_options->weight_decay(l2);
    groups.emplace_back(std::move(parameters), std::move(group_options));
  };
  // LibTorch fills default-valued group options from the optimizer defaults.
  add_group(global, recipe.l2);
  add_group(output_projection, recipe.ctc_l2);
  add_group(hidden_projection, recipe.ctc_hidden_l2);
  add_group(stem, 0);
  return torch::optim::Adam(groups, options);
}

void save(const fs::path& path, const Json& metadata, const Module& model,
          const torch::optim::Adam& optimizer, bool gpu,
          const PaddleDetectionEma* ema = nullptr) {
  torch::serialize::OutputArchive state, network, optim, random;
  model->save(network);
  optimizer.save(optim);
  const auto rng = j::core::get_rng_state(gpu);
  random.write("cpu", rng.cpu);
  for (std::size_t i = 0; i < rng.cuda.size(); ++i)
    random.write("device_" + std::to_string(i), rng.cuda[i]);
  random.write("count",
               torch::tensor(static_cast<std::int64_t>(rng.cuda.size())));
  random.write("version",
               torch::tensor(static_cast<std::int64_t>(rng.format_version)));
  state.write("model", network);
  state.write("optimizer", optim);
  state.write("rng", random);
  if (ema) state.write("ema", ema->values());
  const auto& recipe = metadata.at("recipe");
  const auto capacity = checkpoint_limit(parse_recognizer(recipe), parse_detector(recipe));
  j::interop::FileStateArchive archive(path, archive_options(false, capacity));
  archive.begin({{kParticipant,
                  ema ? 2U : 1U,
                  j::RestoreLevel::bounded,
                  {{"metadata", "application/json", kMetadataBytes, true},
                   {"state", "application/octet-stream", capacity, true}},
                  {"Backend kernels may be nondeterministic."}}});
  auto& writer = archive.writer_for(kParticipant);
  writer.write_blob("metadata", bytes(metadata.dump()));
  if (capacity > kStateBytes) {
    // Start with the live storages and room for archive framing. The recipe
    // limit is an admission bound and can be much larger than this checkpoint.
    constexpr std::uint64_t kFramingAllowance = 4U << 20U;
    auto reservation = (std::min)(capacity, kFramingAllowance);
    const auto account = [&](const Tensor& tensor) {
      if (!tensor.defined() || reservation == capacity) return;
      if (!tensor.has_storage()) {
        reservation = capacity;
        return;
      }
      reservation += (std::min)(
          capacity - reservation,
          static_cast<std::uint64_t>(tensor.storage().nbytes()));
    };
    for (const auto& parameter : model->parameters()) account(parameter);
    for (const auto& buffer : model->buffers()) account(buffer);
    for (const auto& entry : optimizer.state()) {
      const auto& slot =
          static_cast<const torch::optim::AdamParamState&>(*entry.second);
      account(slot.exp_avg());
      account(slot.exp_avg_sq());
      account(slot.max_exp_avg_sq());
    }
    account(rng.cpu);
    for (const auto& device_state : rng.cuda) account(device_state);
    if (ema) account(ema->values());

    std::vector<std::byte> serialized;
    serialized.reserve(reservation);
    state.save_to([&](const void* data, std::size_t size) {
      if (size > capacity - serialized.size())
        throw j::ResourceExhausted("OCR serialized state exceeds its checkpoint budget");
      // If framing exceeds the estimate, grow once to the existing bound.
      if (size > serialized.capacity() - serialized.size())
        serialized.reserve(capacity);
      if (size == 0) return size;
      if (data) {
        const auto* first = static_cast<const std::byte*>(data);
        serialized.insert(serialized.end(), first, first + size);
      } else {
        serialized.resize(serialized.size() + size);
      }
      return size;
    });
    archive.write_owned_blob(kParticipant, "state", std::move(serialized));
  } else {
    std::ostringstream stream(std::ios::binary);
    state.save_to(stream);
    writer.write_blob("state", bytes(stream.view()));
  }
  archive.commit();
}

struct Checkpoint {
  j::interop::FileStateArchive archive;
  Json metadata;
  std::optional<double> ema_decay;
  std::uint64_t state_bytes;

  explicit Checkpoint(const fs::path& path, Recognizer recognizer = Recognizer::tiny,
                      DetectorCapacity detector = DetectorCapacity::tiny)
      : archive(path, archive_options(true, checkpoint_limit(recognizer, detector))),
        state_bytes(checkpoint_limit(recognizer, detector)) {
    const auto& reader = archive.reader_for(kParticipant);
    const auto version = reader.manifest().schema_version;
    if (version != 1 && version != 2)
      throw j::CompatibilityError("Unsupported OCR checkpoint schema");
    metadata =
        Json::parse(string_from(reader.read_blob("metadata", kMetadataBytes)));
    if (parse_recognizer(metadata.at("recipe")) != recognizer)
      throw j::CompatibilityError("OCR recognition checkpoint model mismatch");
    ema_decay = parse_paddle_ema_decay(metadata.at("recipe"));
    if ((version == 2) != ema_decay.has_value())
      throw j::CompatibilityError("OCR detection EMA checkpoint schema mismatch");
  }

  void load(const Module& model, std::string_view task, const Device& device,
            torch::optim::Adam* optimizer = nullptr,
            std::optional<PaddleDetectionEma>* ema = nullptr) {
    if (metadata.at("recipe").at("task").get_ref<const std::string&>() != task)
      throw j::CompatibilityError("OCR checkpoint task mismatch");
    const auto payload =
        archive.reader_for(kParticipant).read_blob("state", state_bytes);
    torch::serialize::InputArchive state, network;
    state.load_from(reinterpret_cast<const char*>(payload.data()),
                    payload.size(), device);
    state.read("model", network);
    model->load(network);
    if (ema_decay) {
      if (ema) {
        ema->emplace(model, *ema_decay).load(state);
      } else {
        torch::NoGradGuard guard;
        PaddleDetectionEma evaluation(model, *ema_decay);
        evaluation.load(state);
        evaluation.apply_for_inference(metadata.at("next_step").get<std::uint64_t>());
      }
    }
    if (optimizer) {
      torch::serialize::InputArchive optim, random;
      state.read("optimizer", optim);
      optimizer->load(optim);
      state.read("rng", random);
      j::core::RngState rng;
      Tensor count, version;
      random.read("cpu", rng.cpu);
      random.read("count", count);
      random.read("version", version);
      const auto devices = count.item<std::int64_t>();
      if (devices < 0 || devices > 128 ||
          version.item<std::int64_t>() != j::core::kRngStateFormatVersion)
        throw j::CompatibilityError("Invalid OCR checkpoint RNG metadata");
      rng.cpu = rng.cpu.cpu();
      for (std::int64_t i = 0; i < devices; ++i) {
        Tensor state_tensor;
        random.read("device_" + std::to_string(i), state_tensor);
        rng.cuda.push_back(state_tensor.cpu());
      }
      j::core::set_rng_state(rng, device.is_cuda());
    }
  }
};

using Detector = std::variant<o::PpOcrV6TinyDet, o::PpOcrV6TinyDetTraining, o::PpOcrV6SmallDet,
                              o::PpOcrV6SmallDetTraining, o::PpOcrV6MediumDet,
                              o::PpOcrV6MediumDetTraining>;

Detector load_detector(const fs::path& weights, const fs::path& checkpoint,
                       const Device& device, DetectorCapacity capacity) {
  if (!weights.empty()) {
    const auto asset = read(weights, kImageBytes);
    const auto on_device = [&](auto model) -> Detector {
      model->to(device);
      return model;
    };
    switch (capacity) {
      case DetectorCapacity::tiny: return on_device(o::PpOcrV6TinyDet(bytes(asset)));
      case DetectorCapacity::small_capacity: return on_device(o::PpOcrV6SmallDet(bytes(asset)));
      case DetectorCapacity::medium: return on_device(o::PpOcrV6MediumDet(bytes(asset)));
    }
  }
  Checkpoint saved(checkpoint, Recognizer::tiny, capacity);
  const auto& identity = saved.metadata.at("recipe");
  if (identity.at("task") != "det" || parse_detector(identity) != capacity)
    throw j::CompatibilityError("OCR detector checkpoint model mismatch");
  const auto restore = [&](auto model) -> Detector {
    model->to(device);
    saved.load(model.ptr(), "det", device);
    model->eval();
    return model;
  };
  switch (capacity) {
    case DetectorCapacity::tiny: return restore(o::PpOcrV6TinyDetTraining());
    case DetectorCapacity::small_capacity: return restore(o::PpOcrV6SmallDetTraining());
    case DetectorCapacity::medium: return restore(o::PpOcrV6MediumDetTraining());
  }
  throw j::InvalidArgument("Unknown OCR detector model");
}

o::OcrRecognizer load_recognizer(const fs::path& weights,
                                 const fs::path& checkpoint,
                                 const Device& device) {
  if (!weights.empty()) {
    const auto asset = read(weights, o::ppocrv6_tiny_rec_training_weights_bytes);
    if (asset.size() == o::ppocrv6_tiny_rec_training_weights_bytes) {
      o::PpOcrV6TinyRecTraining model(bytes(asset));
      model->to(device);
      model->eval();
      return model;
    }
    o::PpOcrV6TinyRec model(bytes(asset));
    model->to(device);
    return model;
  }
  Checkpoint saved(checkpoint);
  o::PpOcrV6TinyRecTraining model(parse_nrtr_mode(saved.metadata.at("recipe")));
  model->to(device);
  saved.load(model.ptr(), "rec", device);
  model->eval();
  return model;
}

template <class Model>
Model make_svtr_recognizer(const fs::path& weights) {
  constexpr auto limit = std::is_same_v<Model, o::PpOcrV6MediumRecTraining>
      ? o::ppocrv6_medium_rec_training_weights_bytes : o::ppocrv6_small_rec_training_weights_bytes;
  return weights.empty() ? Model() : Model(bytes(read(weights, limit)));
}

template <class Model>
Model load_svtr_recognizer(const fs::path& weights, const fs::path& checkpoint,
                          const Device& device, Recognizer recognizer) {
  auto model = make_svtr_recognizer<Model>(weights);
  if (weights.empty()) {
    Checkpoint saved(checkpoint, recognizer);
    saved.load(model.ptr(), "rec", torch::kCPU);
  }
  model->to(device);
  model->eval();
  return model;
}

o::PpOcrV6TinyPipeline load_pipeline(
    const fs::path& detector_weights, const fs::path& detector_checkpoint,
    const fs::path& recognizer_weights, const fs::path& recognizer_checkpoint,
    const fs::path& dictionary, const std::string& device_name,
    bool split_words, bool paddle_short_side, DetectorCapacity detector_capacity,
    Recognizer capacity) {
  const Device device(device_name);
  if (!device.is_cpu() && !device.is_cuda())
    throw j::InvalidArgument("OCR device must be CPU or CUDA/HIP");
  configure_cpu_inference(device);
  o::OcrOptions options;
  if (split_words) options.granularity = o::OcrOutputGranularity::word;
  if (paddle_short_side)
    options.detection_resize = o::OcrDetectionResize::paddle_short_side;
  if (detector_capacity != DetectorCapacity::tiny) options.box_threshold = 0.45;
  auto detector = load_detector(detector_weights, detector_checkpoint, device, detector_capacity);
  const auto chars = read(dictionary, kMetadataBytes);
  const auto svtr_pipeline = [&](auto recognizer) {
    return std::visit([&](auto& network) {
      return o::PpOcrV6TinyPipeline(std::move(network), std::move(recognizer),
                                    bytes(chars), device, options);
    }, detector);
  };
  if (capacity == Recognizer::medium) {
    return svtr_pipeline(load_svtr_recognizer<o::PpOcrV6MediumRecTraining>(
        recognizer_weights, recognizer_checkpoint, device, capacity));
  }
  if (capacity == Recognizer::small_capacity) {
    return svtr_pipeline(load_svtr_recognizer<o::PpOcrV6SmallRecTraining>(
        recognizer_weights, recognizer_checkpoint, device, capacity));
  }
  auto recognizer = load_recognizer(recognizer_weights, recognizer_checkpoint, device);
  return std::visit([&](auto& network) {
    using Network = std::decay_t<decltype(network)>;
    if constexpr (std::is_same_v<Network, o::PpOcrV6TinyDet> ||
                  std::is_same_v<Network, o::PpOcrV6TinyDetTraining>) {
      return o::PpOcrV6TinyPipeline(o::OcrDetector(std::move(network)), std::move(recognizer),
                                    bytes(chars), device, options);
    } else {
      return o::PpOcrV6TinyPipeline(std::move(network), std::move(recognizer),
                                    bytes(chars), device, options);
    }
  }, detector);
}

o::DetectionTargets detection_batch(
    const std::vector<o::DetectionTargets>& targets, const Device& device) {
  return [&]<typename... Field>(Field... field) {
    const auto stack = [&](auto member) {
      std::vector<Tensor> values;
      for (const auto& item : targets) values.push_back(item.*member);
      return torch::stack(values).to(device);
    };
    return o::DetectionTargets{stack(field)...};
  }(&o::DetectionTargets::shrink, &o::DetectionTargets::shrink_mask,
         &o::DetectionTargets::threshold, &o::DetectionTargets::threshold_mask);
}

std::size_t edit_distance(const std::vector<std::int64_t>& a,
                          const std::vector<std::int64_t>& b) {
  std::vector<std::size_t> row(b.size() + 1);
  std::iota(row.begin(), row.end(), std::size_t{0});
  for (std::size_t i = 0; i < a.size(); ++i) {
    auto previous = row[0]++;
    for (std::size_t k = 0; k < b.size(); ++k) {
      const auto next = row[k + 1];
      row[k + 1] = std::min({row[k] + 1, next + 1, previous + (a[i] != b[k])});
      previous = next;
    }
  }
  return row.back();
}

double ratio(std::uint64_t numerator, std::uint64_t denominator) {
  return denominator
             ? static_cast<double>(numerator) / static_cast<double>(denominator)
             : 0;
}

struct DetectionMetrics {
  std::uint64_t ground_truth = 0, predicted = 0, matched = 0;

  void observe(const std::vector<o::TextAnnotation>& boxes,
               const std::vector<o::TextRegion>& regions,
               std::vector<std::pair<std::size_t, std::size_t>>* matches = nullptr) {
    ground_truth += std::count_if(boxes.begin(), boxes.end(),
                                  [](const auto& b) { return !b.ignore; });
    std::vector<bool> used(boxes.size());
    for (std::size_t prediction = 0; prediction < regions.size(); ++prediction) {
      const auto& region = regions[prediction];
      const auto region_area = area(region.vertices);
      if (region_area <= 0) continue;
      if (std::any_of(boxes.begin(), boxes.end(), [&](const auto& b) {
            return b.ignore &&
                   o::ocr_intersection_area(b.vertices, region.vertices) >
                       .5 * region_area;
          }))
        continue;
      ++predicted;
      std::size_t best = boxes.size();
      double best_iou = .5;
      for (std::size_t i = 0; i < boxes.size(); ++i) {
        if (boxes[i].ignore || used[i]) continue;
        const auto overlap =
            o::ocr_intersection_area(boxes[i].vertices, region.vertices);
        const auto iou =
            overlap / (area(boxes[i].vertices) + region_area - overlap);
        if (iou > best_iou) {
          best = i;
          best_iou = iou;
        }
      }
      if (best != boxes.size()) {
        used[best] = true;
        ++matched;
        if (matches) matches->emplace_back(prediction, best);
      }
    }
  }

  Json scores(std::uint64_t correct) const {
    return {{"matched", correct},
            {"predicted", predicted},
            {"ground_truth", ground_truth},
            {"precision", ratio(correct, predicted)},
            {"recall", ratio(correct, ground_truth)},
            {"hmean", ratio(2 * correct, predicted + ground_truth)}};
  }
};

}  // namespace

Recognizer parse_recognizer_name(std::string_view name) {
  for (const auto model : {Recognizer::tiny, Recognizer::small_capacity, Recognizer::medium})
    if (name == recognizer_name(model)) return model;
  throw j::InvalidArgument("Unknown OCR recognition model");
}

DetectorCapacity parse_detector_name(std::string_view name) {
  for (const auto model : {DetectorCapacity::tiny, DetectorCapacity::small_capacity,
                           DetectorCapacity::medium})
    if (name == detector_name(model)) return model;
  throw j::InvalidArgument("Unknown OCR detector model");
}

void require_distinct_output(const fs::path& output, const fs::path& input) {
  if (output.empty() || input.empty()) return;
  if (fs::weakly_canonical(output) == fs::weakly_canonical(input) ||
      (fs::exists(output) && fs::exists(input) &&
       fs::equivalent(output, input))) {
    throw j::InvalidArgument("OCR output path aliases an input file");
  }
}

Json predict(const fs::path& source, const fs::path& detector_weights,
             const fs::path& detector_checkpoint,
             const fs::path& recognizer_weights,
             const fs::path& recognizer_checkpoint, const fs::path& dictionary,
             const std::string& device_name, bool split_words,
             bool paddle_short_side, DetectorCapacity detector, Recognizer recognizer) {
  auto pipeline = load_pipeline(detector_weights, detector_checkpoint,
                                recognizer_weights, recognizer_checkpoint,
                                dictionary, device_name, split_words,
                                paddle_short_side, detector, recognizer);
  auto lines = Json::array();
  for (const auto& line :
       pipeline.recognize(image(read(source, kImageBytes)))) {
    auto polygon = Json::array();
    for (const auto& point : line.region.vertices)
      polygon.push_back({point.x, point.y});
    lines.push_back({{"quad", std::move(polygon)},
                     {"detection_score", line.region.detection_score},
                     {"text", line.recognition.text},
                     {"recognition_score", line.recognition.confidence}});
  }
  Json result{{"schema_version", 1}, {"lines", std::move(lines)}};
  if (split_words) result["granularity"] = "word";
  if (paddle_short_side) result["det_resize"] = "paddle-short-side";
  if (detector != DetectorCapacity::tiny) result["det_model"] = detector_name(detector);
  if (recognizer != Recognizer::tiny) result["rec_model"] = recognizer_name(recognizer);
  return result;
}

Json evaluate_pages(
    const fs::path& manifest, const fs::path& detector_weights,
    const fs::path& detector_checkpoint, const fs::path& recognizer_weights,
    const fs::path& recognizer_checkpoint, const fs::path& dictionary,
    const std::string& device, const fs::path& output, bool split_words,
    bool paddle_short_side, DetectorCapacity detector, Recognizer recognizer) {
  const auto data = load_dataset(manifest, ManifestKind::pages, output);
  auto pipeline = load_pipeline(detector_weights, detector_checkpoint,
                                recognizer_weights, recognizer_checkpoint,
                                dictionary, device, split_words,
                                paddle_short_side, detector, recognizer);
  DetectionMetrics metrics;
  std::uint64_t exact = 0;
  for (const auto& page : data.entries) {
    const auto lines = pipeline.recognize(image(page));
    std::vector<o::TextRegion> regions;
    regions.reserve(lines.size());
    for (const auto& line : lines) regions.push_back(line.region);
    std::vector<std::pair<std::size_t, std::size_t>> matches;
    metrics.observe(page.boxes, regions, &matches);
    for (const auto& [prediction, label] : matches)
      exact += lines[prediction].recognition.text == page.transcriptions[label];
  }
  Json result{{"schema_version", 1},
          {"task", "ocr"},
          {"dataset_sha256", data.identity},
          {"samples", data.entries.size()},
          {"localization", metrics.scores(metrics.matched)},
          {"end_to_end", metrics.scores(exact)},
          {"transcription_exact_match_on_localized", ratio(exact, metrics.matched)}};
  if (split_words) result["granularity"] = "word";
  if (paddle_short_side) result["det_resize"] = "paddle-short-side";
  if (detector != DetectorCapacity::tiny) result["det_model"] = detector_name(detector);
  if (recognizer != Recognizer::tiny) result["rec_model"] = recognizer_name(recognizer);
  return result;
}

Json train(const fs::path& path, const Json& specification,
           const fs::path& checkpoint, const fs::path& resume,
           const fs::path& initial_weights, std::uint64_t steps,
           const fs::path& output) {
  const auto recipe = parse_recipe(path, specification, true);
  const bool supports_initial_weights = recipe.recognition
      ? recipe.nrtr_mode == o::PpOcrV6TinyNrtrMode::paddle_3_7
      : recipe.detector != DetectorCapacity::tiny;
  if (!initial_weights.empty() &&
      (!resume.empty() || !supports_initial_weights)) {
    throw j::InvalidArgument(
        "OCR --init-weights requires a paddle_3_7 recognition recipe or ppocrv6_small_det/ppocrv6_medium_det without --resume");
  }
  if (recipe.freeze_recognition_backbone && initial_weights.empty() && resume.empty())
    throw j::InvalidArgument("OCR rec_freeze_backbone requires --init-weights or --resume");
  if (recipe.freeze_detection_bn_stats && initial_weights.empty() && resume.empty())
    throw j::InvalidArgument("OCR det_freeze_bn_stats requires --init-weights or --resume");
  const auto data = load_dataset(recipe, output);
  require_distinct_output(checkpoint, path);
  require_distinct_output(checkpoint, recipe.manifest);
  require_distinct_output(checkpoint, recipe.dictionary_path);
  require_distinct_output(checkpoint, initial_weights);
  // An existing destination must either be the explicit resume input or be
  // left untouched. The archive serializes concurrent publication requests.
  if (fs::exists(checkpoint) &&
      (resume.empty() || !fs::equivalent(checkpoint, resume)))
    throw j::InvalidArgument(
        "OCR checkpoint destination must be new or the selected resume "
        "checkpoint");
  const MultiScaleRecognitionBatches scale_batches(data.entries.size(), recipe.batch);
  const auto batches = recipe.multi_scale_recognition ? scale_batches.size()
      : (data.entries.size() + recipe.batch - 1) / recipe.batch;
  const auto total = recipe.epochs * batches;
  const auto warmup = recipe.warmup_epochs * batches;
  const auto identity = recipe.identity();
  const bool gpu = recipe.device.is_cuda();
  j::core::manual_seed(recipe.seed, gpu);
  o::PpOcrV6TinyRecTraining rec{nullptr};
  std::variant<o::PpOcrV6SmallRecTraining, o::PpOcrV6MediumRecTraining> svtr_rec{
      o::PpOcrV6SmallRecTraining{nullptr}};
  std::variant<o::PpOcrV6TinyDetTraining, o::PpOcrV6SmallDetTraining, o::PpOcrV6MediumDetTraining>
      det{o::PpOcrV6TinyDetTraining{nullptr}};
  std::optional<o::PpOcrV6TinyDictionary> dictionary;
  std::optional<o::PpOcrV6SmallDictionary> small_dictionary;
  Module model;
  if (recipe.recognizer != Recognizer::tiny) {
    small_dictionary.emplace(bytes(recipe.dictionary));
    if (recipe.recognizer == Recognizer::medium)
      svtr_rec = make_svtr_recognizer<o::PpOcrV6MediumRecTraining>(initial_weights);
    else
      svtr_rec = make_svtr_recognizer<o::PpOcrV6SmallRecTraining>(initial_weights);
    model = std::visit([](auto& recognizer) -> Module { return recognizer.ptr(); }, svtr_rec);
  } else if (recipe.recognition) {
    dictionary.emplace(bytes(recipe.dictionary));
    rec = initial_weights.empty()
        ? o::PpOcrV6TinyRecTraining(recipe.nrtr_mode)
        : o::PpOcrV6TinyRecTraining(bytes(read(initial_weights, 80U << 20)));
    model = rec.ptr();
  } else {
    if (recipe.detector == DetectorCapacity::medium)
      det = initial_weights.empty()
          ? o::PpOcrV6MediumDetTraining()
          : o::PpOcrV6MediumDetTraining(bytes(read(
                initial_weights, o::ppocrv6_medium_det_weights_bytes)));
    else if (recipe.detector == DetectorCapacity::small_capacity)
      det = initial_weights.empty()
          ? o::PpOcrV6SmallDetTraining()
          : o::PpOcrV6SmallDetTraining(bytes(read(
                initial_weights, o::ppocrv6_small_det_weights_bytes)));
    else
      det = o::PpOcrV6TinyDetTraining();
    model = std::visit([](auto& detector) -> Module { return detector.ptr(); }, det);
  }
  model->to(recipe.device);
  model->train();
  if (recipe.freeze_detection_bn_stats) {
    for (const auto& entry : model->named_modules()) {
      if (auto norm = std::dynamic_pointer_cast<torch::nn::BatchNorm2dImpl>(entry.value()))
        norm->eval();
    }
  }
  if (recipe.freeze_recognition_backbone)
    freeze_recognition_backbone(model);
  auto optimizer = make_optimizer(model, recipe);
  std::optional<PaddleDetectionEma> ema;
  std::uint64_t start = 0;
  Json initialization;
  if (!initial_weights.empty()) {
    if (!recipe.recognition)
      initialization = recipe.detector == DetectorCapacity::medium
          ? o::ppocrv6_medium_det_weights_sha256 : o::ppocrv6_small_det_weights_sha256;
    else if (recipe.recognizer == Recognizer::medium)
      initialization = o::ppocrv6_medium_rec_training_weights_sha256;
    else if (recipe.recognizer == Recognizer::small_capacity)
      initialization = o::ppocrv6_small_rec_training_weights_sha256;
    else
      initialization = o::ppocrv6_tiny_rec_training_weights_sha256;
  }
  if (!resume.empty()) {
    Checkpoint saved(resume, recipe.recognizer, recipe.detector);
    if (saved.metadata.at("recipe") != identity ||
        saved.metadata.at("dataset_sha256") != data.identity)
      throw j::CompatibilityError(
          "OCR resume requires the same recipe and image content");
    start = saved.metadata.at("next_step").get<std::uint64_t>();
    if (start >= total)
      throw j::InvalidArgument("OCR checkpoint has no pending updates");
    if (saved.metadata.contains("initial_weights_sha256"))
      initialization = saved.metadata.at("initial_weights_sha256");
    saved.load(model, recipe.recognition ? "rec" : "det", recipe.device,
               &optimizer, &ema);
  } else if (recipe.paddle_ema_decay) {
    ema.emplace(model, *recipe.paddle_ema_decay);
  }
  const auto end = start + std::min(total - start, steps);
  std::vector<std::size_t> indices;
  std::vector<std::size_t> batch_order;
  std::uint64_t recognition_samples = 0;
  double last_loss = 0;
  double last_rate = recipe.learning_rate;
  for (auto step = start; step < end; ++step) {
    const auto epoch = step / batches;
    const auto batch_index = step % batches;
    if (indices.empty() || batch_index == 0) {
      indices = order(data.entries.size(), recipe.seed, epoch);
      if (recipe.multi_scale_recognition)
        batch_order = order(batches, j::core::derive_seed(recipe.seed, 1), epoch);
    }
    const auto first = batch_index * recipe.batch;
    const auto planned = recipe.multi_scale_recognition ? scale_batches.at(batch_order[batch_index])
        : RecognitionBatch{recipe.height, first, std::min(recipe.batch, data.entries.size() - first), 0};
    std::vector<Tensor> images;
    std::vector<std::string> labels;
    std::vector<o::DetectionTargets> targets;
    const auto count = planned.available + planned.refill;
    for (std::size_t i = 0; i < count; ++i) {
      const auto offset = i < planned.available ? planned.first + i : i - planned.available;
      const auto& sample = data.entries[indices[offset]];
      const auto pixels = image(sample);
      if (recipe.recognition) {
        images.push_back(
            o::prepare_ocr_line(pixels, recipe.width, planned.height));
        labels.push_back(sample.text);
      } else {
        images.push_back(
            o::prepare_ocr_detection(pixels, recipe.height, recipe.width));
        auto boxes = sample.boxes;
        for (auto& box : boxes) {
          for (auto& point : box.vertices) {
            point.x *= static_cast<float>(recipe.width) /
                       static_cast<float>(pixels.size(1));
            point.y *= static_cast<float>(recipe.height) /
                       static_cast<float>(pixels.size(0));
          }
        }
        const auto fraction =
            static_cast<double>(epoch) / static_cast<double>(recipe.epochs);
        targets.push_back(
            o::make_db_targets(recipe.height, recipe.width, boxes, fraction));
      }
    }
    optimizer.zero_grad();
    // The stack owns its storage, and this device copy is blocking.
    const auto batch = torch::stack(images).to(recipe.device);
    if (!recipe.recognition) images.clear();
    Tensor loss;
    if (recipe.recognizer != Recognizer::tiny) {
      const auto encoded = o::encode_recognition_targets(*small_dictionary, labels);
      loss = std::visit([&](auto& recognizer) {
        const auto predictions = recognizer->forward(batch, encoded);
        if constexpr (std::is_same_v<std::decay_t<decltype(recognizer)>, o::PpOcrV6MediumRecTraining>)
          return o::ppocrv6_medium_rec_loss(predictions, encoded).total;
        else
          return o::ppocrv6_small_rec_loss(predictions, encoded).total;
      }, svtr_rec);
    } else if (recipe.recognition) {
      const auto encoded = o::encode_recognition_targets(*dictionary, labels);
      loss =
          o::ppocrv6_tiny_rec_loss(rec->forward(batch, encoded), encoded).total;
    } else {
      const auto predictions = std::visit([&](auto& detector) { return detector->forward(batch); }, det);
      const auto supervision = detection_batch(targets, recipe.device);
      targets.clear();
      loss = o::ppocrv6_det_loss(predictions, supervision).total;
    }
    last_loss = loss.item<double>();
    if (!std::isfinite(last_loss))
      throw j::InvalidArgument("Nonfinite OCR training loss");
    loss.backward();
    detail::check_adam_gradients(optimizer, *model, recipe.recognition ? "rec" : "det",
                                 step, batch_index);
    if (recipe.paddle_cosine) {
      last_rate = paddle_cosine_rate(recipe.learning_rate, step, warmup, total);
      for (auto& group : optimizer.param_groups())
        group.options().set_lr(last_rate);
    }
    optimizer.step();
    if (ema) ema->update(step);
    if (recipe.multi_scale_recognition) recognition_samples += count;
  }
  Json metadata{{"recipe", identity},
                {"dataset_sha256", data.identity},
                {"next_step", end}};
  if (!initialization.is_null())
    metadata["initial_weights_sha256"] = std::move(initialization);
  optimizer.zero_grad();
  save(checkpoint, metadata, model, optimizer, gpu, ema ? &*ema : nullptr);
  metadata["completed"] = end == total;
  metadata["last_loss"] = last_loss;
  metadata["updates"] = end - start;
  if (recipe.multi_scale_recognition) {
    metadata["batches_per_epoch"] = batches;
    metadata["sample_visits"] = recognition_samples;
  }
  if (recipe.paddle_cosine) metadata["last_learning_rate"] = last_rate;
  return metadata;
}

Json validate(const fs::path& path, const Json& specification,
              const fs::path& checkpoint, const fs::path& weights,
              const fs::path& output) {
  const auto recipe = parse_recipe(path, specification, false);
  configure_cpu_inference(recipe.device);
  const auto data = load_dataset(recipe, output);
  torch::NoGradGuard guard;
  Json result{{"schema_version", 1},
              {"dataset_sha256", data.identity},
              {"samples", data.entries.size()}};
  if (recipe.recognition) {
    std::uint64_t errors = 0, characters = 0, exact = 0;
    const auto evaluate = [&](const auto& dictionary, auto&& predict) {
      for (const auto& sample : data.entries) {
        const auto input = o::prepare_ocr_line(image(sample), recipe.width, recipe.height);
        const auto batch = input.unsqueeze(0).to(recipe.device);
        const auto decoded = dictionary.decode(predict(batch));
        const auto expected = dictionary.encode(sample.text);
        if (expected.empty())
          throw j::InvalidArgument("Empty OCR validation label");
        errors += edit_distance(expected, dictionary.encode(decoded.front().text));
        characters += expected.size();
        exact += decoded.front().text == sample.text;
      }
    };
    if (recipe.recognizer != Recognizer::tiny) {
      o::PpOcrV6SmallDictionary dictionary(bytes(recipe.dictionary));
      const auto evaluate_svtr = [&]<class Model>() {
        auto model = load_svtr_recognizer<Model>(weights, checkpoint, recipe.device, recipe.recognizer);
        evaluate(dictionary, [&](const Tensor& batch) { return model->recognize(batch); });
      };
      if (recipe.recognizer == Recognizer::medium)
        evaluate_svtr.template operator()<o::PpOcrV6MediumRecTraining>();
      else
        evaluate_svtr.template operator()<o::PpOcrV6SmallRecTraining>();
      result["rec_model"] = recognizer_name(recipe.recognizer);
    } else {
      o::PpOcrV6TinyDictionary dictionary(bytes(recipe.dictionary));
      auto model = load_recognizer(weights, checkpoint, recipe.device);
      evaluate(dictionary, [&](const Tensor& batch) {
        return std::visit([&](auto& network) {
            if constexpr (std::is_same_v<std::decay_t<decltype(network)>,
                                         o::PpOcrV6TinyRec>)
              return network->forward(batch);
            else
              return network->recognize(batch);
        }, model);
      });
    }
    result.update(Json{{"task", "rec"},
                       {"character_errors", errors},
                       {"characters", characters},
                       {"cer", ratio(errors, characters)},
                       {"exact_match", ratio(exact, data.entries.size())}});
  } else {
    auto model = load_detector(weights, checkpoint, recipe.device, recipe.detector);
    o::OcrOptions options;
    if (recipe.detector != DetectorCapacity::tiny) options.box_threshold = 0.45;
    DetectionMetrics metrics;
    for (const auto& sample : data.entries) {
      const auto pixels = image(sample);
      const auto input =
          o::prepare_ocr_detection(pixels, recipe.height, recipe.width);
      const auto batch = input.unsqueeze(0).to(recipe.device);
      const auto shrink = std::visit(
          [&](auto& network) {
            if constexpr (requires { network->detect(batch); })
              return network->detect(batch);
            else
              return network->forward(batch);
          },
          model);
      metrics.observe(
          sample.boxes,
          o::decode_ocr_regions(shrink, static_cast<int>(pixels.size(0)),
                                static_cast<int>(pixels.size(1)), options));
    }
    result.update(metrics.scores(metrics.matched));
    result["task"] = "det";
    if (recipe.detector != DetectorCapacity::tiny) result["det_model"] = detector_name(recipe.detector);
  }
  return result;
}

}  // namespace vision_ocr_cli
