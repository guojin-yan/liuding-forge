// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/models/swin.hpp>

#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <torch/torch.h>
#include <torch/version.h>

#include <gtest/gtest.h>
#include <map>
#include <string>

#if defined(JYPPX_LIUDING_MODELS_CUDA_METRICS)
#if defined(USE_ROCM)
#include <ATen/hip/HIPGraph.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPGuard.h>
#else
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#endif
#endif

namespace jyppx::liuding::models {
namespace {
using Values = std::map<std::string, Tensor>;
struct Policy {
  bool cudnn = at::globalContext().deterministicCuDNN();
  bool benchmark = at::globalContext().benchmarkCuDNN();
  bool tf32_cudnn = at::globalContext().allowTF32CuDNN();
  bool tf32_blas = at::globalContext().allowTF32CuBLAS();
  int threads = torch::get_num_threads();
  Policy() {
    torch::set_num_threads(2);
    at::globalContext().setDeterministicCuDNN(true);
    at::globalContext().setBenchmarkCuDNN(false);
    at::globalContext().setAllowTF32CuDNN(false);
    at::globalContext().setAllowTF32CuBLAS(false);
  }
  ~Policy() {
    at::globalContext().setDeterministicCuDNN(cudnn);
    at::globalContext().setBenchmarkCuDNN(benchmark);
    at::globalContext().setAllowTF32CuDNN(tf32_cudnn);
    at::globalContext().setAllowTF32CuBLAS(tf32_blas);
    torch::set_num_threads(threads);
  }
};

void Equal(const Values& expected, const Values& actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (const auto& [key, value] : expected) {
    SCOPED_TRACE(key);
    ASSERT_TRUE(actual.contains(key));
    const auto& other = actual.at(key);
    ASSERT_EQ(value.sizes(), other.sizes());
    ASSERT_EQ(value.scalar_type(), other.scalar_type());
    ASSERT_TRUE(torch::isfinite(value).all().item<bool>());
    ASSERT_TRUE(torch::isfinite(other).all().item<bool>());
    EXPECT_TRUE(torch::allclose(value, other, 2e-4, 2e-5))
        << (value - other).abs().max().item<double>();
  }
}

Values Step(const torch::Device& device, bool warm, bool recomputation) {
  torch::manual_seed(20261129);
  auto model =
      swin_tiny_patch4_window7_224({.activation_recomputation = recomputation,
                                    .num_classes = 5,
                                    .dynamic_image_size = true});
  model->to(device);
  EXPECT_EQ(model->named_parameters().size(), 173U);
  EXPECT_TRUE(model->named_buffers().is_empty());
  if (warm) {
    {
      c10::InferenceMode inference;
      model->eval();
      model->forward(
          torch::zeros({1, 3, 56, 84}, torch::TensorOptions().device(device)));
      model->forward(
          torch::zeros({1, 3, 64, 96}, torch::TensorOptions().device(device)));
    }
    model->to(torch::kCPU, torch::kFloat64);
    {
      torch::NoGradGuard guard;
      model->forward(torch::zeros({1, 3, 64, 96}, torch::kFloat64));
    }
    model->to(torch::kFloat32);
    model->to(device);
  }
  model->train();
  torch::manual_seed(1717);
  auto input =
      torch::randn({2, 3, 56, 84}, torch::TensorOptions().device(device))
          .requires_grad_(true);
  auto output = model->forward(input);
  auto loss = output.square().mean();
  loss.backward();
  Values values{{"output", output.detach().cpu()},
                {"loss", loss.detach().cpu()},
                {"input.gradient", input.grad().cpu()}};
  for (const auto& p : model->named_parameters()) {
    TORCH_CHECK(p.value().grad().defined(), "missing gradient ", p.key());
    values["gradient." + p.key()] = p.value().grad().cpu();
  }
  torch::optim::SGD optimizer(model->parameters(),
                              torch::optim::SGDOptions(.001).momentum(.9));
  optimizer.step();
  for (const auto& p : model->named_parameters())
    values["updated." + p.key()] = p.value().detach().cpu();
  EXPECT_EQ(model->named_parameters().size(), 173U);
  EXPECT_TRUE(model->named_buffers().is_empty());
  return values;
}

TEST(SwinDerived, CpuInferenceWarmupMigrationAndRecomputationKeepTraining) {
  Policy policy;
  for (bool recomputation : {false, true}) {
    const auto cold = Step(torch::Device(torch::kCPU), false, recomputation);
    const auto warm = Step(torch::Device(torch::kCPU), true, recomputation);
    Equal(cold, warm);
  }
}

TEST(SwinDerived, CpuWarmedTraceReplaysNewInputs) {
  Policy policy;
  auto model = swin_tiny_patch4_window7_224(
      {.num_classes = 5, .dynamic_image_size = true});
  model->eval();
  for (auto& p : model->parameters()) p.set_requires_grad(false);
  torch::NoGradGuard guard;
  const auto input = torch::randn({1, 3, 56, 84});
  model->forward(input);
  const auto traced = torch::jit::tracer::trace(
      {input},
      [&](torch::jit::Stack inputs) {
        return torch::jit::Stack{model->forward(inputs[0].toTensor())};
      },
      [](const auto&) { return std::string(); }, true, false);
  torch::jit::GraphExecutor executor(traced.first->graph, "swin_derived");
  const auto next = input * 1.5 + .3;
  torch::jit::Stack values{next};
  executor.run(values);
  ASSERT_EQ(values.size(), 1U);
  EXPECT_TRUE(
      torch::allclose(values[0].toTensor(), model->forward(next), 2e-4, 2e-5));
  EXPECT_FALSE(
      torch::allclose(values[0].toTensor(), model->forward(input), 2e-4, 2e-5));
}

#if defined(JYPPX_LIUDING_MODELS_CUDA_METRICS)
TEST(SwinDerived, CudaInferenceWarmupMigrationAndRecomputationKeepTraining) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA/HIP unavailable";
  Policy policy;
  for (bool recomputation : {false, true}) {
    const auto cold =
        Step(torch::Device(torch::kCUDA, 0), false, recomputation);
    const auto warm = Step(torch::Device(torch::kCUDA, 0), true, recomputation);
    Equal(cold, warm);
  }
}

TEST(SwinDerived, CudaStreamChangesKeepInputsAndBackwardLive) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA/HIP unavailable";
  Policy policy;
  auto model = swin_tiny_patch4_window7_224(
      {.num_classes = 5, .dynamic_image_size = true});
  model->to(torch::Device(torch::kCUDA, 0));
  model->eval();
  auto input =
      torch::randn({2, 3, 56, 84}, torch::TensorOptions().device(torch::kCUDA))
          .requires_grad_(true);
  torch::cuda::synchronize();
  const auto first = c10::cuda::getStreamFromPool(false, 0);
  const auto second = c10::cuda::getStreamFromPool(false, 0);
  Tensor original, changed;
  {
    c10::cuda::CUDAStreamGuard guard(first);
    original = model->forward(input);
  }
  // The two calls only share immutable parameters and structural data.
  // No dependency on the first stream's unfinished derived tensors is valid.
  {
    c10::cuda::CUDAStreamGuard guard(second);
    changed = model->forward(input * 1.5 + .3);
    changed.square().mean().backward();
  }
  torch::cuda::synchronize();
  ASSERT_TRUE(input.grad().defined());
  ASSERT_TRUE(torch::isfinite(input.grad()).all().item<bool>());
  torch::NoGradGuard guard;
  EXPECT_TRUE(
      torch::allclose(changed, model->forward(input * 1.5 + .3), 2e-4, 2e-5));
  EXPECT_FALSE(torch::allclose(changed, original, 2e-4, 2e-5));
}

TEST(SwinDerived, CudaMigrationReleasesPrivateDeviceTensors) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA/HIP unavailable";
  Policy policy;
  c10::cuda::CUDAGuard device_guard(torch::Device(torch::kCUDA, 0));
  const auto allocator_anchor = torch::zeros(
      {1}, torch::TensorOptions().device(torch::Device(torch::kCUDA, 0)));
  torch::cuda::synchronize(0);
  auto model = swin_tiny_patch4_window7_224({.num_classes = 5});
  model->to(torch::Device(torch::kCUDA, 0));
  model->eval();
  {
    c10::InferenceMode inference;
    model->forward(torch::zeros({1, 3, 224, 224},
                                torch::TensorOptions().device(torch::kCUDA)));
  }
  model->to(torch::kCPU);
  torch::cuda::synchronize(0);
  const auto after_migration =
      c10::cuda::CUDACachingAllocator::getDeviceStats(0)
          .allocated_bytes[0]
          .current;
  // BLAS may retain a process workspace after its first real operation.
  // Destroying the CPU model must release no additional device allocation;
  // otherwise Module::to left a private model tensor behind.
  model = SwinTiny{nullptr};
  torch::cuda::synchronize(0);
  EXPECT_EQ(c10::cuda::CUDACachingAllocator::getDeviceStats(0)
                .allocated_bytes[0]
                .current,
            after_migration);
}

#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 14)
TEST(SwinDerived, CudaCapturePreservesOriginalConstructionBoundary) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA/HIP unavailable";
  Policy policy;
  auto model = swin_tiny_patch4_window7_224(
      {.num_classes = 5, .dynamic_image_size = true});
  model->to(torch::Device(torch::kCUDA, 0));
  model->eval();
  torch::NoGradGuard no_grad;
  auto input =
      torch::randn({1, 3, 56, 84}, torch::TensorOptions().device(torch::kCUDA));
  torch::cuda::synchronize();
  const auto stream = c10::cuda::getStreamFromPool(false, 0);
  at::cuda::CUDAGraph graph;
  Tensor captured;
  std::string restriction;
  {
    c10::cuda::CUDAStreamGuard guard(stream);
    for (int i = 0; i < 3; ++i) model->forward(input);
    stream.synchronize();
    graph.capture_begin();
    try {
      captured = model->forward(input);
    } catch (const std::exception& error) {
      restriction = error.what();
    }
    graph.capture_end();
  }
  stream.synchronize();
  if (!restriction.empty()) {
    // Some declared backends reject the original pageable CPU index upload.
    // Always finish capture before unwinding graph/module objects. This branch
    // qualifies the preserved restriction, not successful graph execution.
    EXPECT_NE(restriction.find("Cannot copy between CPU and CUDA tensors"),
              std::string::npos);
    EXPECT_NE(restriction.find("graph capture"), std::string::npos);
    return;
  }
  for (int step = 0; step < 3; ++step) {
    input.add_(.1);
    graph.replay();
    const auto expected = model->forward(input);
    EXPECT_TRUE(torch::allclose(captured, expected, 2e-4, 2e-5));
  }
  torch::cuda::synchronize();
}
#endif
#endif
}  // namespace
}  // namespace jyppx::liuding::models
