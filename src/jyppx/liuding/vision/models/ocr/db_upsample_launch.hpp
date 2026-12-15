// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

namespace jyppx::liuding::models::ocr::detail {

// For [2,64,320,320] -> [2,1,640,640], rocBLAS 5.7 on the Windows
// ROCm 10.1 build partitions each K dimension at 5242 elements.
constexpr int kDbSide = 320;
constexpr int kDbArea = kDbSide * kDbSide;
constexpr int kDbChannels = 64;
constexpr int kDbWeights = kDbChannels * 4;
constexpr int kDbSegment = 5242;
constexpr int kDbParts = (kDbArea + kDbSegment - 1) / kDbSegment;
constexpr int kDbBatch = 2;

int launch_db_weight_gradient(const float* input, const float* gradient,
                              float* partial, float* result, void* stream);

}  // namespace jyppx::liuding::models::ocr::detail
