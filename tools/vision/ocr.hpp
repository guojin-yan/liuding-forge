// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <cstdint>
#include <filesystem>
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace vision_ocr_cli {

void require_distinct_output(const std::filesystem::path& output,
                             const std::filesystem::path& input);

nlohmann::json predict(const std::filesystem::path& source,
                       const std::filesystem::path& detector_weights,
                       const std::filesystem::path& detector_checkpoint,
                       const std::filesystem::path& recognizer_weights,
                       const std::filesystem::path& recognizer_checkpoint,
                       const std::filesystem::path& dictionary,
                       const std::string& device, bool split_words,
                       bool paddle_short_side, bool small_detector, bool small_recognizer);

nlohmann::json evaluate_pages(
    const std::filesystem::path& manifest,
    const std::filesystem::path& detector_weights,
    const std::filesystem::path& detector_checkpoint,
    const std::filesystem::path& recognizer_weights,
    const std::filesystem::path& recognizer_checkpoint,
    const std::filesystem::path& dictionary, const std::string& device,
    const std::filesystem::path& output, bool split_words, bool paddle_short_side,
    bool small_detector, bool small_recognizer);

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
