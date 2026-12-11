// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>
#include <string>
#include <string_view>

namespace vision_ocr_cli {

enum class Recognizer { tiny, small_capacity, medium };
enum class DetectorCapacity { tiny, small_capacity, medium };
Recognizer parse_recognizer_name(std::string_view name);
DetectorCapacity parse_detector_name(std::string_view name);

void require_distinct_output(const std::filesystem::path& output,
                             const std::filesystem::path& input);

nlohmann::json predict(const std::filesystem::path& source,
                       const std::filesystem::path& detector_weights,
                       const std::filesystem::path& detector_checkpoint,
                       const std::filesystem::path& recognizer_weights,
                       const std::filesystem::path& recognizer_checkpoint,
                       const std::filesystem::path& dictionary,
                       const std::string& device, bool split_words,
                       bool paddle_short_side, DetectorCapacity detector, Recognizer recognizer);

nlohmann::json evaluate_pages(
    const std::filesystem::path& manifest,
    const std::filesystem::path& detector_weights,
    const std::filesystem::path& detector_checkpoint,
    const std::filesystem::path& recognizer_weights,
    const std::filesystem::path& recognizer_checkpoint,
    const std::filesystem::path& dictionary, const std::string& device,
    const std::filesystem::path& output, bool split_words, bool paddle_short_side,
    DetectorCapacity detector, Recognizer recognizer);

nlohmann::json train(const std::filesystem::path& recipe,
                     const nlohmann::json& specification,
                     const std::filesystem::path& checkpoint,
                     const std::filesystem::path& resume,
                     const std::filesystem::path& initial_weights,
                     std::uint64_t steps,
                     const std::filesystem::path& output);

nlohmann::json validate(const std::filesystem::path& recipe,
                        const nlohmann::json& specification,
                        const std::filesystem::path& checkpoint,
                        const std::filesystem::path& weights,
                        const std::filesystem::path& output);

}  // namespace vision_ocr_cli
