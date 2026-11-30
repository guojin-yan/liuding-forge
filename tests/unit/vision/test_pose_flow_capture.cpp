// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/models/yolo/pose_flow_graph.hpp"
#include "../../../src/jyppx/liuding/vision/tasks/training/musgd_direction_graph.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/vision/models/yolo/model.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>

#include <torch/cuda.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace jyppx::liuding::vision::tests {
namespace {
namespace y = models::yolo;
namespace t = vision::tasks;
namespace d = y::detail;
using T = torch::Tensor;
struct MathScope {
  bool tf32 = at::globalContext().allowTF32CuBLAS();
  MathScope() { at::globalContext().setAllowTF32CuBLAS(false); }
  ~MathScope() { at::globalContext().setAllowTF32CuBLAS(tf32); }
};
y::Model Model(bool capture, torch::Device device) {
  torch::manual_seed(202612011);
  y::ModelOptions options;
  options.family = y::Family::yolo26;
  options.task = y::Task::pose;
  options.num_classes = 1;
  options.capture_pose_flow = capture;
  y::Model result(options);
  result->to(device);
  result->train();
  return result;
}
std::vector<T> FlowParameters(const y::Model& model) {
  std::vector<T> result;
  for (const auto& p : model->named_parameters())
    if (p.key().find("flow_model.") != std::string::npos)
      result.push_back(p.value());
  return result;
}
T Mask(const y::Model& model) {
  for (const auto& p : model->named_buffers())
    if (p.key().ends_with("flow_model.mask")) return p.value();
  throw std::runtime_error("Missing flow mask");
}
std::vector<T> Leaves(const y::Model& model, const T& input) {
  auto values = FlowParameters(model);
  values.insert(values.begin(), input);
  return values;
}
void Equal(const std::vector<T>& a, const std::vector<T>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    ASSERT_TRUE(torch::isfinite(a[i]).all().item<bool>()) << i;
    EXPECT_TRUE(torch::equal(a[i], b[i])) << i;
  }
}
void Near(const std::vector<T>& a, const std::vector<T>& b) {
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    ASSERT_TRUE(torch::isfinite(a[i]).all().item<bool>()) << i;
    EXPECT_TRUE(torch::allclose(a[i], b[i], 2e-4, 2e-5)) << i;
  }
}
T Input(torch::Device device, int rows = 17) {
  return torch::linspace(-2., 2., rows * 2)
      .view({rows, 2})
      .to(device)
      .requires_grad_(true);
}
TEST(PoseFlowCapture, RecipeIdentityAndValidation) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "yolo26n";
  recipe.model.task = t::TaskKind::pose;
  recipe.model.num_classes = 1;
  recipe.training.source = std::filesystem::absolute("pose.json");
  const auto original = t::recipe_json(recipe);
  const auto identity = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("capture_pose_flow"), std::string::npos);
  recipe.model.capture_pose_flow = true;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_TRUE(restored.model.capture_pose_flow);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  const auto binding = t::bind_task(restored);
  auto model = std::dynamic_pointer_cast<y::ModelImpl>(
      binding.model->state().shared_module());
  ASSERT_TRUE(model);
  EXPECT_TRUE(model->options().capture_pose_flow);
  recipe.schema_version = 1;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.schema_version = 2;
  recipe.model.task = t::TaskKind::detect;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  EXPECT_THROW(t::describe_binding(recipe.model), InvalidArgument);
  recipe.model.task = t::TaskKind::pose;
  recipe.model.architecture = "yolo11n";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.model.architecture = "yolo26n";
  recipe.model.capture_pose_flow = false;
  EXPECT_EQ(t::recipe_json(recipe), original);
  auto document = nlohmann::json::parse(original);
  document["model"]["capture_pose_flow"] = false;
  EXPECT_EQ(t::recipe_identity(t::parse_recipe(
                document.dump(), std::filesystem::current_path())),
            identity);
  for (auto value :
       {nlohmann::json(nullptr), nlohmann::json(1), nlohmann::json("true")}) {
    document["model"]["capture_pose_flow"] = value;
    EXPECT_THROW(
        t::parse_recipe(document.dump(), std::filesystem::current_path()),
        InvalidArgument);
  }
}
TEST(PoseFlowCapture, CpuFallbackAndUnchangedState) {
  const torch::Device device(torch::kCPU);
  auto a = Model(false, device), b = Model(true, device);
  auto x = Input(device), z = Input(device);
  auto p = a->pose_log_probability(x), q = b->pose_log_probability(z);
  EXPECT_TRUE(torch::equal(p, q));
  Equal(torch::autograd::grad({p.sum()}, Leaves(a, x)),
        torch::autograd::grad({q.sum()}, Leaves(b, z)));
  EXPECT_EQ(b->pose_flow_graph_replays(), 0);
  EXPECT_EQ(a->named_parameters().size(), b->named_parameters().size());
  for (const auto& item : a->named_buffers())
    EXPECT_TRUE(torch::equal(item.value(), b->named_buffers()[item.key()]));
  y::ModelOptions bad;
  bad.capture_pose_flow = true;
  EXPECT_THROW(y::describe_model(bad), InvalidArgument);
}
TEST(PoseFlowCapture, DeviceMultiplePendingCallsRepeatBackwardAndUpdates) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto a = Model(false, device), b = Model(true, device);
  for (int update = 0; update < 3; ++update) {
    auto x = Input(device), z = Input(device);
    std::vector<T> p, q;
    for (int i = 0; i < 3; ++i) {
      p.push_back(a->pose_log_probability(x + i * .31));
      q.push_back(b->pose_log_probability(z + i * .31));
    }
    Equal(p, q);
    auto left = (p[0] + p[1] * .73 + p[2] * 1.1).sum();
    auto right = (q[0] + q[1] * .73 + q[2] * 1.1).sum();
    auto ga = torch::autograd::grad({left}, Leaves(a, x), {}, true);
    auto gb = torch::autograd::grad({right}, Leaves(b, z), {}, true);
    Equal(ga, gb);
    Equal(torch::autograd::grad({left}, Leaves(a, x)),
          torch::autograd::grad({right}, Leaves(b, z)));
    torch::NoGradGuard guard;
    auto pa = FlowParameters(a), pb = FlowParameters(b);
    for (std::size_t i = 0; i < pa.size(); ++i) {
      pa[i].add_(ga[i + 1], -.0001);
      pb[i].add_(gb[i + 1], -.0001);
    }
  }
#if JYPPX_POSE_FLOW_GRAPH_BACKEND
  EXPECT_EQ(b->pose_flow_graph_replays(), 9);
#else
  EXPECT_EQ(b->pose_flow_graph_replays(), 0);
#endif
}
TEST(PoseFlowCapture, DeviceHigherOrderAndNoncontiguousAdjoint) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto a = Model(false, device), b = Model(true, device);
  auto x = Input(device), z = Input(device);
  auto p = a->pose_log_probability(x), q = b->pose_log_probability(z);
  auto dy = torch::linspace(.1, 1., 34, x.options()).slice(0, 0, 34, 2);
  auto ga = torch::autograd::grad({p}, {x}, {dy}, true, true);
  auto gb = torch::autograd::grad({q}, {z}, {dy}, true, true);
  Near(ga, gb);
  Near(torch::autograd::grad({ga[0].square().sum()}, {x}),
       torch::autograd::grad({gb[0].square().sum()}, {z}));
}
TEST(PoseFlowCapture, DeviceModelDestructionBeforeBackward) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto x = Input(device), z = Input(device);
  T p, q;
  {
    auto a = Model(false, device), b = Model(true, device);
    p = a->pose_log_probability(x);
    q = b->pose_log_probability(z);
  }
  Equal({p}, {q});
  Equal(torch::autograd::grad({p.sum()}, {x}),
        torch::autograd::grad({q.sum()}, {z}));
}
TEST(PoseFlowCapture, DeviceVersionChecksAndMigration) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto model = Model(true, device);
  auto x = Input(device);
  auto value = model->pose_log_probability(x);
#if JYPPX_POSE_FLOW_GRAPH_BACKEND
  EXPECT_THROW(model->to(torch::Device(torch::kCPU)), std::exception);
  EXPECT_TRUE(model->parameters().front().is_cuda());
#endif
  value.sum().backward();
  model->to(torch::Device(torch::kCPU));
  model->to(device);
  auto bad = model->pose_log_probability(Input(device));
  {
    torch::NoGradGuard guard;
    FlowParameters(model).front().add_(.01);
  }
  EXPECT_THROW(bad.sum().backward(), std::exception);
}
TEST(PoseFlowCapture, DeviceFallbacksPreserveNativeMath) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto a = Model(false, device), b = Model(true, device);
  for (int rows : {0, 1, 16, 18}) {
    auto x = Input(device, rows), z = Input(device, rows);
    auto p = a->pose_log_probability(x), q = b->pose_log_probability(z);
    Equal({p}, {q});
  }
  {
    torch::NoGradGuard guard;
    Equal({a->pose_log_probability(Input(device))},
          {b->pose_log_probability(Input(device))});
  }
  for (auto& p : a->parameters()) p.requires_grad_(false);
  for (auto& p : b->parameters()) p.requires_grad_(false);
  auto x = Input(device), z = Input(device);
  Equal(torch::autograd::grad({a->pose_log_probability(x).sum()}, {x}),
        torch::autograd::grad({b->pose_log_probability(z).sum()}, {z}));
  EXPECT_EQ(b->pose_flow_graph_replays(), 0);
}
TEST(PoseFlowCapture, DeviceInputAndMaskVersions) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  for (bool change_mask : {false, true}) {
    SCOPED_TRACE(change_mask);
    auto native = Model(false, device), model = Model(true, device);
    auto control_input = Input(device), input = Input(device);
    auto control = native->pose_log_probability(control_input);
    auto value = model->pose_log_probability(input);
    {
      torch::NoGradGuard guard;
      if (change_mask) {
        Mask(native).add_(.001);
        Mask(model).add_(.001);
      } else {
        control_input.add_(.001);
        input.add_(.001);
      }
    }
    bool native_rejected = false, candidate_rejected = false;
    try {
      control.sum().backward();
    } catch (const std::exception&) {
      native_rejected = true;
    }
    try {
      value.sum().backward();
    } catch (const std::exception&) {
      candidate_rejected = true;
    }
    if (model->pose_flow_graph_replays() != 0) {
      EXPECT_TRUE(candidate_rejected);
    } else {
      // Native autograd may save a copied/derived value rather than the
      // original input/mask. A fallback preserves that backend's behavior.
      EXPECT_EQ(candidate_rejected, native_rejected);
      if (!candidate_rejected && !native_rejected) {
        Equal({input.grad()}, {control_input.grad()});
        const auto actual = FlowParameters(model),
                   expected = FlowParameters(native);
        for (std::size_t i = 0; i < actual.size(); ++i)
          Equal({actual[i].grad()}, {expected[i].grad()});
      }
    }
  }
}
TEST(PoseFlowCapture, DeviceEvalAutocastAndStrictFallback) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU unavailable";
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto a = Model(false, device), b = Model(true, device);
  a->eval();
  b->eval();
  auto x = Input(device), z = Input(device);
  Equal({a->pose_log_probability(x)}, {b->pose_log_probability(z)});
  a->train();
  b->train();
  x = Input(device).to(torch::kHalf).detach().requires_grad_(true);
  z = Input(device).to(torch::kHalf).detach().requires_grad_(true);
  Equal({a->pose_log_probability(x)}, {b->pose_log_probability(z)});
#if JYPPX_POSE_FLOW_GRAPH_BACKEND
  const auto deterministic = at::globalContext().deterministicAlgorithms();
  const auto warn = at::globalContext().deterministicAlgorithmsWarnOnly();
  at::globalContext().setDeterministicAlgorithms(true, false);
  Equal({a->pose_log_probability(Input(device))},
        {b->pose_log_probability(Input(device))});
  at::globalContext().setDeterministicAlgorithms(deterministic, warn);
  const auto enabled = at::autocast::is_autocast_enabled(at::kCUDA);
  at::autocast::set_autocast_enabled(at::kCUDA, true);
  Equal({a->pose_log_probability(Input(device))},
        {b->pose_log_probability(Input(device))});
  at::autocast::set_autocast_enabled(at::kCUDA, enabled);
#endif
  EXPECT_EQ(b->pose_flow_graph_replays(), 0);
}
TEST(PoseFlowCapture, DeviceStreamPolicyAndOuterCapture) {
#if JYPPX_POSE_FLOW_GRAPH_BACKEND
  ASSERT_TRUE(torch::cuda::is_available());
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  c10::cuda::CUDAGuard device_guard(device);
  {
    c10::cuda::CUDAStreamGuard default_stream(
        c10::cuda::getDefaultCUDAStream());
    auto model = Model(true, device);
    model->pose_log_probability(Input(device)).sum().backward();
    EXPECT_EQ(model->pose_flow_graph_replays(), 0);
  }
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto model = Model(true, device);
  auto value = model->pose_log_probability(Input(device));
  value.sum().backward();
  auto count = model->pose_flow_graph_replays();
  auto other = c10::cuda::getStreamFromPool();
  c10::cuda::getCurrentCUDAStream().synchronize();
  {
    c10::cuda::CUDAStreamGuard guard(other);
    model->pose_log_probability(Input(device)).sum().backward();
    other.synchronize();
  }
  EXPECT_EQ(model->pose_flow_graph_replays(), count + 1);
  auto input = Input(device);
  auto ordinary_stream = c10::cuda::getCurrentCUDAStream();
  ordinary_stream.synchronize();
  at::cuda::CUDAGraph outer;
  outer.capture_begin();
  EXPECT_THROW(model->pose_log_probability(input), std::exception);
  outer.capture_end();
  outer.reset();
  EXPECT_NO_THROW(model->pose_log_probability(input).sum().backward());
#endif
}
TEST(PoseFlowCapture, CaptureFailureRestoresStreamAndAllocator) {
#if JYPPX_POSE_FLOW_GRAPH_BACKEND
  ASSERT_TRUE(torch::cuda::is_available());
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream stream(true, device);
  auto model = Model(false, device);
  d::PoseFlowGraph graph;
  auto input = Input(device);
  int calls = 0;
  auto failing = [&](const T& x) {
    if (++calls == 3) throw std::runtime_error("Private capture body fault");
    return model->pose_log_probability(x);
  };
  EXPECT_THROW(graph.run(input, FlowParameters(model), Mask(model), failing),
               std::exception);
  EXPECT_FALSE(at::cuda::is_graph_capture_active());
  auto ordinary = [&](const T& x) { return model->pose_log_probability(x); };
  auto result = graph.run(input, FlowParameters(model), Mask(model), ordinary);
  ASSERT_TRUE(result);
  Equal({*result}, {ordinary(input)});
  result->sum().backward();
  graph.clear();
#endif
}
TEST(PoseFlowCapture, ForeignStreamInputsReleasedBeforeAllocatorChurn) {
#if JYPPX_POSE_FLOW_GRAPH_BACKEND
  ASSERT_TRUE(torch::cuda::is_available());
  MathScope math;
  const torch::Device device(torch::kCUDA, 0);
  t::detail::MuSgdWorkflowStream scope(true, device);
  auto native = Model(false, device), captured = Model(true, device);
  captured->pose_log_probability(Input(device)).sum().backward();
  auto consumer = c10::cuda::getCurrentCUDAStream();
  auto producer = c10::cuda::getStreamFromPool();
  for (int iteration = 0; iteration < 32; ++iteration) {
    SCOPED_TRACE(iteration);
    T input, adjoint;
    {
      c10::cuda::CUDAStreamGuard guard(producer);
      input = (Input(device).detach() + iteration * .001).requires_grad_(true);
      adjoint = torch::linspace(.1, 1., 17, input.options());
      producer.synchronize();
    }
    auto reference_input = input.detach().clone().requires_grad_(true);
    auto expected = native->pose_log_probability(reference_input);
    auto expected_gradient =
        torch::autograd::grad({expected}, {reference_input}, {adjoint})[0];
    auto value = captured->pose_log_probability(input);
    auto actual = torch::autograd::grad({value}, {input}, {adjoint})[0];
    auto actual_value = value.detach();
    // Release foreign-stream sources before the consumer is synchronized,
    // then force allocations of the same size on their original stream.
    value = input = adjoint = T{};
    std::vector<T> churn;
    {
      c10::cuda::CUDAStreamGuard guard(producer);
      for (int i = 0; i < 64; ++i)
        churn.push_back(
            torch::empty({17, 2}, torch::TensorOptions().device(device)));
    }
    consumer.synchronize();
    Equal({actual_value}, {expected});
    Near({actual}, {expected_gradient});
  }
#endif
}

}  // namespace
}  // namespace jyppx::liuding::vision::tests
