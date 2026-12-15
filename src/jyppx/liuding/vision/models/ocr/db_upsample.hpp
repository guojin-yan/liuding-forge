// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <ATen/core/Tensor.h>

namespace jyppx::liuding::models::ocr::detail {

// Undefined means the DB map should use its original ConvTranspose2d.
at::Tensor try_db_upsample(const at::Tensor& input, const at::Tensor& weight,
                           const at::Tensor& bias);

}  // namespace jyppx::liuding::models::ocr::detail
