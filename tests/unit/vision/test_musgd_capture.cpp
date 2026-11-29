// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/tasks/training/musgd_direction_graph.hpp"

#include <jyppx/liuding/core/runtime.hpp>
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/training/amp/autocast.hpp>
#include <jyppx/liuding/vision/tasks/training/musgd.hpp>
#include <jyppx/liuding/vision/tasks/workflow/recipe.hpp>

#include <torch/cuda.h>
#include <torch/torch.h>

#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
namespace jyppx::liuding::vision::tests {
namespace {
namespace j = jyppx::liuding;
namespace t = j::vision::tasks;
using J = nlohmann::json;
struct State : j::StateReader, j::StateWriter {
  j::StateManifest description;
  std::map<std::string, std::vector<std::byte>> blobs;
  explicit State(const t::MuSgdOptimizer& opt)
      : description(opt.describe_state()) {
    opt.save_state(*this);
  }
  const j::StateManifest& manifest() const noexcept override {
    return description;
  }
  bool contains(std::string_view k) const override {
    return blobs.contains(std::string(k));
  }
  std::span<const std::byte> read_blob(std::string_view k,
                                       std::uint64_t bound) const override {
    const auto& b = blobs.at(std::string(k));
    if (b.size() > bound) throw std::runtime_error("bound");
    return b;
  }
  void write_blob(std::string_view k, std::span<const std::byte> b) override {
    blobs.emplace(k, std::vector<std::byte>(b.begin(), b.end()));
  }
};
struct Domain {
  std::vector<torch::Tensor> params;
  std::unique_ptr<t::MuSgdOptimizer> opt;
  Domain(const std::vector<torch::Tensor>& initial, bool channels_last,
         t::MuSgdMath math = t::MuSgdMath::bf16_separate, bool nesterov = true,
         bool capture = false, bool preserve = false) {
    std::vector<j::optim::SgdParameterGroup> groups(2);
    groups[0].group_id = "matrix";
    groups[1].group_id = "vector";
    for (auto& group : groups)
      group.options = {.learning_rate = .012,
                       .momentum = .83,
                       .weight_decay = .017,
                       .nesterov = nesterov};
    for (std::size_t n = 0; n < initial.size(); ++n) {
      auto p = preserve ? initial[n].detach() : initial[n].detach().clone();
      if (channels_last && p.dim() == 4)
        p = p.contiguous(at::MemoryFormat::ChannelsLast);
      p.set_requires_grad(true);
      params.push_back(p);
      groups[p.dim() >= 2 ? 0 : 1].parameters.push_back(
          {.parameter_id = "parameter_" + std::to_string(n), .parameter = p});
    }
    opt = std::make_unique<t::MuSgdOptimizer>(
        "optimizer.musgd.fixture", groups,
        t::MuSgdOptions{.muon = .528,
                        .sgd = .674,
                        .math = math,
                        .capture_directions = capture});
  }
  void set_grads(const std::vector<torch::Tensor>& grad) {
    for (std::size_t n = 0; n < params.size(); ++n) {
      if (!grad[n].defined())
        params[n].mutable_grad() = torch::Tensor{};
      else {
        auto value = torch::empty_like(params[n],
                                       params[n].options().requires_grad(false),
                                       torch::MemoryFormat::Preserve);
        value.copy_(grad[n]);
        params[n].mutable_grad() = value;
      }
    }
  }
};
bool equal(const Domain& a, const Domain& b) {
  if (a.opt->completed_steps() != b.opt->completed_steps() ||
      a.opt->momentums() != b.opt->momentums() ||
      a.opt->learning_rates() != b.opt->learning_rates())
    return false;
  for (std::size_t n = 0; n < a.params.size(); ++n)
    if (!torch::equal(a.params[n], b.params[n])) return false;
  return State(*a.opt).blobs == State(*b.opt).blobs;
}

namespace d = t::detail;
struct MathScope {
#if JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND
  at::BlasBackend backend = at::globalContext().blasPreferredBackend();
  at::Float32MatmulPrecision precision =
      at::globalContext().float32MatmulPrecision();
  bool deterministic = at::globalContext().deterministicAlgorithms(),
       warn = at::globalContext().deterministicAlgorithmsWarnOnly();
  MathScope() {
    at::globalContext().setBlasPreferredBackend(at::BlasBackend::Cublas);
    at::globalContext().setAllowTF32CuBLAS(false);
  }
  ~MathScope() {
    at::globalContext().setBlasPreferredBackend(backend);
    at::globalContext().setFloat32MatmulPrecision(
        precision == at::Float32MatmulPrecision::HIGHEST ? "highest"
        : precision == at::Float32MatmulPrecision::HIGH  ? "high"
                                                         : "medium");
    at::globalContext().setDeterministicAlgorithms(deterministic, warn);
  }
#endif
};
std::vector<torch::Tensor> Initial(const c10::Device& device) {
  return {torch::arange(16 * 27, torch::kFloat)
              .reshape({16, 27})
              .mul(.00001)
              .to(device),
          torch::arange(27 * 16, torch::kFloat)
              .reshape({27, 16})
              .mul(-.00001)
              .to(device),
          torch::ones({8}).mul(.01).to(device)};
}
std::vector<torch::Tensor> Grads(const Domain& domain) {
  std::vector<torch::Tensor> result;
  for (const auto& p : domain.params)
    result.push_back(torch::full_like(p, .002));
  return result;
}
TEST(MuSgdCapture, CpuFallbackAndProfileBoundary) {
  MathScope math;
  auto initial = Initial(torch::Device(torch::kCPU));
  Domain a(initial, false),
      b(initial, false, t::MuSgdMath::bf16_separate, true, true);
  for (int step = 0; step < 3; ++step) {
    auto grads = Grads(a);
    a.set_grads(grads);
    b.set_grads(grads);
    a.opt->step();
    b.opt->step();
    EXPECT_TRUE(equal(a, b));
  }
  EXPECT_EQ(b.opt->direction_graph_replays(), 0U);
  EXPECT_THROW((Domain(initial, false, t::MuSgdMath::fp32_native, true, true)),
               j::InvalidArgument);
  EXPECT_THROW((Domain(initial, false, t::MuSgdMath::bf16_batched, true, true)),
               j::InvalidArgument);
}
TEST(MuSgdCapture, RecipeRoundTripDefaultIdentityAndStrictType) {
  t::RecipeSpec r;
  r.schema_version = 2;
  r.extension.training_manifest = std::filesystem::absolute("fixture.json");
  r.optimizer_name = "musgd_bf16_separate";
  const auto original = t::recipe_identity(r);
  const auto json = t::recipe_json(r);
  EXPECT_EQ(json.find("capture_directions"), std::string::npos);
  r.musgd_capture_directions = true;
  EXPECT_NE(t::recipe_identity(r), original);
  auto restored =
      t::parse_recipe(t::recipe_json(r), std::filesystem::current_path());
  EXPECT_TRUE(restored.musgd_capture_directions);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(r));
  auto bad = J::parse(t::recipe_json(r));
  bad["optimizer"]["capture_directions"] = 1;
  EXPECT_THROW(t::parse_recipe(bad.dump(), std::filesystem::current_path()),
               j::InvalidArgument);
  r.musgd_capture_directions = false;
  EXPECT_EQ(t::recipe_identity(r), original);
  r.musgd_capture_directions = true;
  r.schema_version = 1;
  EXPECT_THROW(t::check_recipe(r), j::InvalidArgument);
  r.schema_version = 2;
  r.optimizer_name = "musgd_bf16";
  EXPECT_THROW(t::check_recipe(r), j::InvalidArgument);
}
TEST(MuSgdCapture, DeviceUpdatesMissingGradientsAndExactRestore) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  d::MuSgdWorkflowStream stream(true, device);
  for (bool channels_last : {false, true}) {
    SCOPED_TRACE(channels_last);
    auto initial = Initial(device);
    initial.insert(initial.begin(), torch::arange(16 * 3 * 3 * 3, torch::kFloat)
                                        .reshape({16, 3, 3, 3})
                                        .mul(.00001)
                                        .to(device));
    Domain a(initial, channels_last),
        b(initial, channels_last, t::MuSgdMath::bf16_separate, true, true);
#if JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND
    {
      torch::NoGradGuard guard;
      for (const auto& p : b.params)
        EXPECT_TRUE(d::MuSgdGraphEligible(p))
            << "blas="
            << static_cast<int>(at::globalContext().blasPreferredBackend())
            << " tf32=" << at::globalContext().allowTF32CuBLAS()
            << " inference=" << c10::InferenceMode::is_enabled();
    }
#endif
    std::unique_ptr<Domain> restored;
    for (int step = 0; step < 5; ++step) {
      auto grads = Grads(a);
      if (step == 2) grads[1] = torch::Tensor{};
      for (auto* domain : {&a, &b, restored.get()})
        if (domain) {
          domain->set_grads(grads);
          domain->opt->set_learning_rates(
              {.013 / (step + 1), .009 / (step + 1)});
          domain->opt->set_momentums(
              {step < 2 ? .83 : .71, step < 2 ? .83 : .71});
          domain->opt->step();
        }
      ASSERT_TRUE(equal(a, b));
      if (restored) EXPECT_TRUE(equal(b, *restored));
      if (step == 1) {
        const State state(*b.opt);
        restored = std::make_unique<Domain>(
            initial, channels_last, t::MuSgdMath::bf16_separate, true, true);
        {
          torch::NoGradGuard guard;
          for (std::size_t i = 0; i < initial.size(); ++i)
            restored->params[i].copy_(b.params[i]);
        }
        restored->opt->load_state(state, j::RestorePolicy::exact_only);
        EXPECT_TRUE(equal(b, *restored));
      }
    }
#if JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND
    EXPECT_EQ(b.opt->direction_graph_replays(), 5U);
#else
    EXPECT_EQ(b.opt->direction_graph_replays(), 0U);
#endif
    State corrupt(*b.opt);
    corrupt.blobs["learning_rates"].pop_back();
    const State before(*b.opt);
    EXPECT_THROW(b.opt->load_state(corrupt, j::RestorePolicy::exact_only),
                 std::exception);
    EXPECT_EQ(before.blobs, State(*b.opt).blobs);
    auto grads = Grads(a);
    a.set_grads(grads);
    b.set_grads(grads);
    a.opt->step();
    b.opt->step();
    EXPECT_TRUE(equal(a, b));
    const auto replays = b.opt->direction_graph_replays();
    a.set_grads(std::vector<torch::Tensor>(grads.size()));
    b.set_grads(std::vector<torch::Tensor>(grads.size()));
    a.opt->step();
    b.opt->step();
    EXPECT_TRUE(equal(a, b));
    EXPECT_EQ(b.opt->direction_graph_replays(), replays);
  }
}
TEST(MuSgdCapture, LayoutAliasingAndAutocastFallback) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  d::MuSgdWorkflowStream stream(true, device);
  auto check = [](Domain& a, Domain& b) {
    auto grads = Grads(a);
    a.set_grads(grads);
    b.set_grads(grads);
    a.opt->step();
    b.opt->step();
    EXPECT_TRUE(equal(a, b));
    EXPECT_EQ(b.opt->direction_graph_replays(), 0U);
  };
  {
    auto initial = Initial(device);
    initial[0] = initial[0].transpose(0, 1);
    std::vector<torch::Tensor> copied;
    for (const auto& p : initial) copied.push_back(p.clone());
    Domain a(initial, false, t::MuSgdMath::bf16_separate, true, false, true),
        b(copied, false, t::MuSgdMath::bf16_separate, true, true, true);
    check(a, b);
  }
  {
    const auto base = torch::arange(64, torch::kFloat).mul(.0001).to(device);
    auto aliases = [&](torch::Tensor value) {
      auto options = value.options();
      return std::vector<torch::Tensor>{
          torch::from_blob(
              value.mutable_data_ptr<float>(), {8, 8}, [keep = value](void*) {},
              options),
          torch::from_blob(
              value.mutable_data_ptr<float>() + 16, {8, 6},
              [keep = value](void*) {}, options)};
    };
    auto first = aliases(base.clone()), second = aliases(base.clone());
    ASSERT_NE(second[0].storage().unsafeGetStorageImpl(),
              second[1].storage().unsafeGetStorageImpl());
    Domain a(first, false, t::MuSgdMath::bf16_separate, true, false, true),
        b(second, false, t::MuSgdMath::bf16_separate, true, true, true);
    check(a, b);
  }
  {
    auto initial = Initial(device);
    Domain a(initial, false),
        b(initial, false, t::MuSgdMath::bf16_separate, true, true);
    for (auto* domain : {&a, &b}) {
      auto grads = Grads(*domain);
      domain->set_grads(grads);
      domain->params[0].mutable_grad() = domain->params[0].detach();
      domain->opt->step();
    }
    EXPECT_TRUE(equal(a, b));
    EXPECT_EQ(b.opt->direction_graph_replays(), 0U);
  }
  {
    auto initial = Initial(device);
    Domain a(initial, false),
        b(initial, false, t::MuSgdMath::bf16_separate, true, true);
    auto grads = Grads(a);
    a.set_grads(grads);
    b.set_grads(grads);
    {
      j::training::amp::AutocastGuard guard(at::kCUDA, at::kHalf);
      a.opt->step();
      b.opt->step();
    }
    EXPECT_TRUE(equal(a, b));
    EXPECT_EQ(b.opt->direction_graph_replays(), 0U);
  }
}
TEST(MuSgdCapture, WorkspaceBoundsHeldOutputAndMathIdentity) {
  d::MuSgdDirectionGraph graph;
  EXPECT_FALSE(graph.prepare({{16, 27, 27, 1, 1.}},
                             torch::Device(torch::kCUDA, 0), 5, 0));
  EXPECT_FALSE(graph.prepare({{1LL << 40, 1LL << 40, 1, 1, 1.}},
                             torch::Device(torch::kCUDA, 0), 5));
  EXPECT_FALSE(
      graph.prepare(std::vector<d::MuSgdGraphSpec>(1025, {1, 1, 1, 1, 1.}),
                    torch::Device(torch::kCUDA, 0), 5));
#if JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND
  ASSERT_TRUE(torch::cuda::is_available());
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  d::MuSgdWorkflowStream stream(true, device);
  torch::NoGradGuard guard;
  auto value = torch::arange(31 * 7, torch::kFloat)
                   .reshape({31, 7})
                   .mul(.001)
                   .to(device);
  d::MuSgdGraphInput input{value, 1.3};
  auto expected = d::OriginalMuSgdDirection(input, 5);
  auto held = graph.run({input}, 5).front();
  EXPECT_TRUE(torch::equal(held, expected));
  at::globalContext().setDeterministicAlgorithms(
      !at::globalContext().deterministicAlgorithms(), false);
  auto current = graph.run({input}, 5).front();
  EXPECT_NE(held.const_data_ptr(), current.const_data_ptr());
  EXPECT_TRUE(torch::equal(current, expected));
  graph.clear();
  EXPECT_TRUE(torch::equal(held, expected));
#else
  EXPECT_FALSE(
      graph.prepare({{16, 27, 27, 1, 1.}}, torch::Device(torch::kCPU), 5));
#endif
}
TEST(MuSgdCapture,
     OuterCaptureRejectsBeforeMutationAndRecoversAfterDestruction) {
#if JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND
  ASSERT_TRUE(torch::cuda::is_available());
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  d::MuSgdWorkflowStream stream(true, device);
  auto initial = Initial(device);
  Domain a(initial, false),
      b(initial, false, t::MuSgdMath::bf16_separate, true, true);
  auto grads = Grads(a);
  a.set_grads(grads);
  b.set_grads(grads);
  a.opt->step();
  b.opt->step();
  ASSERT_TRUE(equal(a, b));
  const State before(*b.opt);
  std::vector<torch::Tensor> params;
  for (const auto& p : b.params) params.push_back(p.detach().clone());
  torch::cuda::synchronize();
  {
    at::cuda::CUDAGraph outer;
    outer.capture_begin();
    auto dummy = torch::ones({3}, torch::TensorOptions().device(device));
    dummy.mul_(2.);
    EXPECT_THROW(b.opt->step(), std::exception);
    EXPECT_THROW((d::MuSgdWorkflowStream(true, device)), std::exception);
    hipStreamCaptureStatus status;
    ASSERT_EQ(hipStreamIsCapturing(c10::cuda::getCurrentCUDAStream().stream(),
                                   &status),
              hipSuccess);
    EXPECT_EQ(status, hipStreamCaptureStatusActive);
    outer.capture_end();
    outer.replay();
  }
  EXPECT_EQ(before.blobs, State(*b.opt).blobs);
  for (std::size_t i = 0; i < params.size(); ++i)
    EXPECT_TRUE(torch::equal(params[i], b.params[i]));
  EXPECT_EQ(b.opt->direction_graph_replays(), 1U);
  a.opt->step();
  b.opt->step();
  EXPECT_TRUE(equal(a, b));
  EXPECT_EQ(b.opt->direction_graph_replays(), 2U);
#else
  EXPECT_FALSE(d::MuSgdGraphEligible(torch::ones({2, 2})));
#endif
}
TEST(MuSgdCapture, OwnedStreamRestoresCallerOnException) {
#if JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND
  ASSERT_TRUE(torch::cuda::is_available());
  const torch::Device device(torch::kCUDA, 0);
  const auto original = c10::cuda::getCurrentCUDAStream(0);
  try {
    d::MuSgdWorkflowStream stream(true, device);
    EXPECT_NE(c10::cuda::getCurrentCUDAStream(0), original);
    throw std::runtime_error("scope failure");
  } catch (const std::runtime_error&) {
  }
  EXPECT_EQ(c10::cuda::getCurrentCUDAStream(0), original);
#else
  EXPECT_NO_THROW((d::MuSgdWorkflowStream(true, torch::Device(torch::kCPU))));
#endif
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
