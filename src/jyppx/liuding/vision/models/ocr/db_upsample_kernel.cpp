// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "db_upsample_launch.hpp"

#include <hip/hip_runtime.h>

namespace jyppx::liuding::models::ocr::detail {
namespace {
constexpr int kChannelsPerBlock = 8;

__global__ void segments(const float* __restrict__ input,
                         const float* __restrict__ gradient,
                         float* __restrict__ partial) {
  const int part = blockIdx.x;
  const int channel = blockIdx.y * kChannelsPerBlock + threadIdx.x / 4;
  const int phase = threadIdx.x % 4;
  const int sample = part / kDbParts;
  const int start = (part % kDbParts) * kDbSegment;
  const int count = start + kDbSegment > kDbArea ? kDbArea - start : kDbSegment;
  const float* x = input + (sample * kDbChannels + channel) * kDbArea + start;
  const float* dy =
      gradient + sample * 4 * kDbArea + (phase / 2) * 2 * kDbSide + phase % 2;
  // Adjacent input rows are two output rows apart. Read the selected
  // position directly, without materializing an im2col buffer.
  float sum = 0;
  int i = 0;
  for (; i + 32 <= count; i += 32) {
    float a[32], b[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int k = start + i + j;
      a[j] = x[i + j];
      b[j] = dy[(k / kDbSide) * 2 * kDbSide + 2 * k];
    }
#pragma unroll
    for (int j = 0; j < 32; ++j) sum = fmaf(a[j], b[j], sum);
  }
  for (; i < count; ++i) {
    const int k = start + i;
    sum = fmaf(x[i], dy[(k / kDbSide) * 2 * kDbSide + 2 * k], sum);
  }
  partial[part * kDbWeights + channel * 4 + phase] = sum;
}

__global__ void accumulate(const float* partial, float* result) {
  // Carry the accumulated result into the next sample. Summing the samples
  // independently would insert a different FP32 rounding boundary.
  float sum = 0;
#pragma unroll
  for (int i = 0; i < kDbBatch * kDbParts; ++i)
    sum += partial[i * kDbWeights + threadIdx.x];
  result[threadIdx.x] = sum;
}
}  // namespace

int launch_db_weight_gradient(const float* input, const float* gradient,
                              float* partial, float* result, void* stream) {
  const auto current = static_cast<hipStream_t>(stream);
  hipLaunchKernelGGL(
      segments, dim3(kDbBatch * kDbParts, kDbChannels / kChannelsPerBlock),
      dim3(4 * kChannelsPerBlock), 0, current, input, gradient, partial);
  if (auto status = hipGetLastError(); status != hipSuccess)
    return static_cast<int>(status);
  hipLaunchKernelGGL(accumulate, dim3(1), dim3(kDbWeights), 0, current, partial,
                     result);
  return static_cast<int>(hipGetLastError());
}
}  // namespace jyppx::liuding::models::ocr::detail
