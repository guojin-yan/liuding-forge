// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <ATen/core/Tensor.h>

namespace jyppx::liuding::models::ocr::detail {

// Pool the detector stem's right/bottom-padded feature map with a 2x2 window.
at::Tensor detector_stem_pool(const at::Tensor& padded);

}  // namespace jyppx::liuding::models::ocr::detail
