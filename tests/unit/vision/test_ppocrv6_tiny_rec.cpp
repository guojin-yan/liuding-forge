// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/models/ocr/ppocrv6_tiny_rec.hpp>

#include <gtest/gtest.h>

#ifdef JYPPX_TEST_OCR_REFERENCE
#include <jyppx/liuding/interop/safetensors.hpp>

#include <ATen/Parallel.h>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#endif

namespace jyppx::liuding::models::ocr {
namespace {

TEST(PpOcrTiny, RejectsUnpinnedAssets) {
  const std::span<const std::byte> empty{};
  EXPECT_THROW(PpOcrV6TinyRecImpl{empty}, CompatibilityError);
  EXPECT_THROW(PpOcrV6TinyDictionary{empty}, CompatibilityError);
}

#ifdef JYPPX_TEST_OCR_REFERENCE
std::vector<std::byte> read(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  const auto size = stream.tellg();
  if (size <= 0 || size > 32 * 1024 * 1024) {
    throw std::runtime_error("Bad OCR reference file length");
  }
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), size)) {
    throw std::runtime_error("Cannot read OCR reference file");
  }
  return bytes;
}

Tensor reference(const interop::SafeTensorsView& view, std::string_view name,
                 at::IntArrayRef shape) {
  auto tensor = torch::empty(shape, torch::kFloat32);
  const auto bytes = view.tensor_bytes(name);
  if (bytes.size() != tensor.nbytes()) {
    throw std::runtime_error("Bad OCR reference tensor length");
  }
  std::memcpy(tensor.data_ptr<float>(), bytes.data(), bytes.size());
  return tensor;
}

std::string source_key(const std::string& key) {
  const auto point = key.rfind('.');
  const auto suffix = key.substr(point + 1);
  auto prefix = key.substr(0, point + 1);
  if (suffix == "weight") return prefix + "w_0";
  if (suffix == "bias") return prefix + "b_0";
  if (suffix == "running_mean") return prefix + "w_1";
  if (suffix == "running_var") return prefix + "w_2";
  throw std::runtime_error("Unknown OCR state field");
}

TEST(PpOcrTiny, PaddleReference) {
  const auto directory = std::filesystem::current_path();
  const auto bytes = read(directory / "inference.pdiparams");
  const auto dictionary_bytes = read(directory / "dictionary.txt");
  const auto state_bytes = read(directory / "paddle_state.safetensors");
  const auto output_bytes = read(directory / "paddle.safetensors");
  const interop::SafeTensorsView expected_state(state_bytes);
  const interop::SafeTensorsView expected_outputs(output_bytes);
  auto corrupt = bytes;
  corrupt.back() ^= std::byte{1};
  EXPECT_THROW(PpOcrV6TinyRecImpl{corrupt}, CompatibilityError);

  at::set_num_threads(1);
  torch::NoGradGuard guard;
  PpOcrV6TinyRec model(bytes);
  PpOcrV6TinyDictionary dictionary(dictionary_bytes);
  std::int64_t parameters = 0;
  ASSERT_EQ(model->named_parameters().size(), 82);
  ASSERT_EQ(model->named_buffers().size(), 8);
  ASSERT_EQ(expected_state.directory().tensors.size(), 90);
  for (const auto& entry : model->named_parameters()) {
    parameters += entry.value().numel();
    const auto expected = reference(expected_state, source_key(entry.key()),
                                    entry.value().sizes());
    EXPECT_TRUE(torch::equal(entry.value(), expected)) << entry.key();
  }
  for (const auto& entry : model->named_buffers()) {
    EXPECT_TRUE(torch::equal(entry.value(),
                             reference(expected_state, source_key(entry.key()),
                                       entry.value().sizes())))
        << entry.key();
  }
  EXPECT_EQ(parameters, 1103710);

  const auto adapter = create_ppocrv6_tiny_rec(bytes);
  for (const auto width : std::array<std::int64_t, 3>{32, 95, 320}) {
    SCOPED_TRACE(width);
    const auto indices = torch::arange(2 * 3 * 48 * width, torch::kInt32);
    const auto images =
        (((indices * 71).remainder(257).to(torch::kFloat32) - 128) / 128)
            .reshape({2, 3, 48, width});
    const auto expected =
        reference(expected_outputs, "probabilities_" + std::to_string(width),
                  {2, (width + 3) / 8, ppocrv6_tiny_rec_classes});
    const auto actual = model->forward(images);
    ASSERT_EQ(actual.sizes(), expected.sizes());
    const auto maximum_error = (actual - expected).abs().max().item<double>();
    RecordProperty("max_abs_width_" + std::to_string(width), maximum_error);
    EXPECT_TRUE(torch::allclose(actual, expected, 2e-4, 2e-5)) << maximum_error;
    EXPECT_TRUE(torch::equal(actual.argmax(2), expected.argmax(2)));
    const auto decoded = dictionary.decode(actual);
    const auto decoded_reference = dictionary.decode(expected);
    for (std::size_t i = 0; i < decoded.size(); ++i) {
      EXPECT_EQ(decoded[i].text, decoded_reference[i].text);
      EXPECT_NEAR(decoded[i].confidence, decoded_reference[i].confidence, 2e-5);
    }
    const auto captured =
        adapter.invoke(nn::Invocation{{images}, {}}).value.toTensor();
    EXPECT_TRUE(torch::equal(captured, actual));
    const auto features = model->forward_features(images);
    ASSERT_EQ(features.size(), 5);
    EXPECT_EQ(features.back().sizes(),
              (std::vector<std::int64_t>{2, 160, 3, (width + 3) / 4}));
  }

  auto probabilities = torch::zeros({2, 6, ppocrv6_tiny_rec_classes});
  const std::vector<std::int64_t> token_ids{
      1, 1, 0, 1, ppocrv6_tiny_rec_classes - 1, 0, 0, 0, 0, 0, 0, 0};
  const auto tokens = torch::tensor(token_ids, torch::kInt64).view({2, 6, 1});
  probabilities.scatter_(2, tokens, 0.75);
  const auto decoded = dictionary.decode(probabilities);
  ASSERT_EQ(decoded.size(), 2);
  EXPECT_EQ(decoded[0].text, "!! ");
  EXPECT_EQ(decoded[0].confidence, 0.75);
  EXPECT_TRUE(decoded[1].text.empty());
  EXPECT_EQ(decoded[1].confidence, 0.0);
  EXPECT_THROW(model->forward(torch::zeros({1, 3, 48, 4})), InvalidArgument);
  model->train();
  EXPECT_THROW(model->forward(torch::zeros({1, 3, 48, 32})), InvalidArgument);
}
#endif
}  // namespace
}  // namespace jyppx::liuding::models::ocr
