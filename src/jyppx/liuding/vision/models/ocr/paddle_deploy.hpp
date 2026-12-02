// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#pragma once

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/nn/model_adapter.hpp>

#include <bit>
#include <cstddef>
#include <cstring>
#include <map>
#include <span>
#include <utility>

namespace jyppx::liuding::models::ocr::detail {

using BoundState = std::map<std::string, Tensor>;

// The pinned Paddle save_combine file stores DenseTensors in name order.
// Every tensor has empty LoD and a protobuf descriptor with FP32 and
// dimensions.
class PaddleStateReader {
 public:
  explicit PaddleStateReader(std::span<const std::byte> bytes)
      : bytes_(bytes) {}

  void read_tensor(const Tensor& destination) {
    if (read_integer(8) != 0 || read_integer(8) != 0) {
      throw SerializationError("Invalid PP-OCRv6 tensor version or LoD");
    }
    const auto descriptor = take(static_cast<std::size_t>(read_integer(4)));
    PaddleStateReader fields(descriptor);
    if (fields.read_integer(2) != 0x0508) {
      throw SerializationError("Invalid PP-OCRv6 tensor dtype");
    }
    for (const auto dimension : destination.sizes()) {
      if (fields.read_integer(1) != 0x10 ||
          fields.read_varint() != static_cast<std::uint64_t>(dimension)) {
        throw SerializationError("Invalid PP-OCRv6 tensor shape");
      }
    }
    fields.require_end();
    const auto payload = take(destination.nbytes());
    std::memcpy(destination.data_ptr<float>(), payload.data(), payload.size());
  }

  void require_end() const {
    if (!bytes_.empty()) {
      throw SerializationError("Unexpected trailing PP-OCRv6 weight data");
    }
  }

 private:
  std::span<const std::byte> take(std::size_t size) {
    if (size > bytes_.size()) {
      throw SerializationError("Truncated PP-OCRv6 weight data");
    }
    const auto result = bytes_.first(size);
    bytes_ = bytes_.subspan(size);
    return result;
  }

  std::uint64_t read_integer(std::size_t size) {
    const auto input = take(size);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
      value |= std::to_integer<std::uint64_t>(input[i]) << (i * 8);
    }
    return value;
  }

  std::uint64_t read_varint() {
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 7) {
      const auto byte = read_integer(1);
      value |= (byte & 0x7f) << shift;
      if ((byte & 0x80) == 0) return value;
    }
    throw SerializationError("Invalid PP-OCRv6 descriptor varint");
  }

  std::span<const std::byte> bytes_;
};

inline void load_pinned_state(std::span<const std::byte> bytes,
                       const BoundState& state,
                       std::size_t expected_tensors) {
  static_assert(std::endian::native == std::endian::little &&
                sizeof(float) == 4);
  if (state.size() != expected_tensors) {
    throw InternalError("Incomplete PP-OCRv6 deployment state inventory");
  }
  PaddleStateReader reader(bytes);
  for (const auto& entry : state) reader.read_tensor(entry.second);
  reader.require_end();
}

template <typename Conv, typename Options>
Conv make_conv(torch::nn::Module& module, BoundState& state, std::string name,
               Options options) {
  auto conv = module.register_module(name, Conv(options));
  state.emplace(name + ".w_0", conv->weight);
  if (options.bias()) state.emplace(name + ".b_0", conv->bias);
  return conv;
}

}  // namespace jyppx::liuding::models::ocr::detail
