// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_MODELS_YOLO_POSE_FLOW_GRAPH_HPP
#define JYPPX_LIUDING_VISION_MODELS_YOLO_POSE_FLOW_GRAPH_HPP
#include <torch/torch.h>
#include <torch/version.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#if defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14
#define JYPPX_POSE_FLOW_GRAPH_BACKEND 1
#include <torch/csrc/autograd/custom_function.h>
#include <torch/csrc/jit/frontend/tracer.h>

#include <ATen/autocast_mode.h>
#include <ATen/hip/HIPGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime_api.h>
#else
#define JYPPX_POSE_FLOW_GRAPH_BACKEND 0
#endif

namespace jyppx::liuding::models::yolo::detail {
using PoseFlowCompute = std::function<torch::Tensor(const torch::Tensor&)>;

#if JYPPX_POSE_FLOW_GRAPH_BACKEND
inline bool PoseFlowPlain(const torch::Tensor& tensor) {
  return tensor.defined() && tensor.layout() == torch::kStrided &&
         tensor.scalar_type() == torch::kFloat32 && tensor.is_cuda() &&
         tensor.is_contiguous() && !tensor.is_conj() && !tensor.is_neg();
}
inline std::string PoseFlowIdentity(const std::vector<torch::Tensor>& tensors) {
  std::ostringstream key;
  key << c10::cuda::getCurrentCUDAStream().id() << ':'
      << at::globalContext().deterministicAlgorithms() << ':'
      << at::globalContext().deterministicAlgorithmsWarnOnly() << ':'
      << static_cast<int>(at::globalContext().allowBF16ReductionCuBLAS()) << ':'
      << static_cast<int>(at::globalContext().allowFP16ReductionCuBLAS()) << ':'
      << at::globalContext().allowFP16AccumulationCuBLAS() << ':'
      << static_cast<int>(at::globalContext().float32MatmulPrecision()) << ':'
      << static_cast<int>(at::globalContext().blasPreferredBackend());
  for (const auto& tensor : tensors) {
    key << ';' << tensor.device().str() << ':' << tensor.data_ptr() << ':'
        << static_cast<int>(tensor.scalar_type()) << ':'
        << tensor.requires_grad() << ':' << tensor.is_conj() << ':'
        << tensor.is_neg();
    for (auto x : tensor.sizes()) key << ',' << x;
    key << '/';
    for (auto x : tensor.strides()) key << ',' << x;
  }
  return key.str();
}
inline void PoseFlowRequireIdle(c10::Device device) {
  c10::cuda::CUDAGuard device_guard(device);
  hipStreamCaptureStatus status;
  TORCH_CHECK(hipStreamIsCapturing(c10::cuda::getCurrentCUDAStream().stream(),
                                   &status) == hipSuccess &&
                  status == hipStreamCaptureStatusNone &&
                  !at::cuda::is_graph_capture_active(),
              "Pose flow graph requires an exclusive stream outside other "
              "captures; destroy the outer graph before resuming");
}

class PoseFlowGraphEntry {
  c10::cuda::CUDAStream stream_;
  PoseFlowCompute compute_;
  std::vector<torch::Tensor> canonical_, storage_owners_, leaves_;
  std::string identity_;
  torch::Tensor input_, adjoint_, value_, flat_gradients_;
  std::vector<std::int64_t> sizes_;
  std::vector<std::vector<std::int64_t>> shapes_;
  std::unique_ptr<at::cuda::CUDAGraph> forward_, backward_;

  template <class Body>
  static void capture(std::unique_ptr<at::cuda::CUDAGraph>& graph, Body body) {
    graph = std::make_unique<at::cuda::CUDAGraph>();
    bool began = false;
    try {
      graph->capture_begin();
      began = true;
      body();
      graph->capture_end();
    } catch (...) {
      if (began) {
        try {
          graph->capture_end();
        } catch (...) {
        }
      }
      graph.reset();
      throw;
    }
  }

 public:
  PoseFlowGraphEntry(PoseFlowCompute compute,
                     const std::vector<torch::Tensor>& parameters,
                     const torch::Tensor& mask, const torch::Tensor& sample)
      : stream_(c10::cuda::getCurrentCUDAStream(sample.get_device())),
        compute_(std::move(compute)),
        canonical_(parameters) {
    canonical_.push_back(mask);
    identity_ = PoseFlowIdentity(canonical_);
    // Retain the original storage even if Module::to/set_data replaces a
    // canonical tensor while an earlier autograd graph still owns this entry.
    for (const auto& tensor : canonical_)
      storage_owners_.push_back(tensor.detach());
    const auto before =
        c10::cuda::CUDACachingAllocator::getDeviceStats(sample.get_device())
            .reserved_bytes[0]
            .current;
    stream_.synchronize();
    input_ = torch::zeros_like(sample.detach()).requires_grad_(true);
    adjoint_ = torch::ones({17}, sample.options());
    leaves_.push_back(input_);
    leaves_.insert(leaves_.end(), parameters.begin(), parameters.end());
    for (const auto& tensor : leaves_) {
      sizes_.push_back(tensor.numel());
      shapes_.push_back(tensor.sizes().vec());
    }
    {
      torch::AutoGradMode grad(true);
      auto value = compute_(input_);
      auto warm = torch::autograd::grad({value}, leaves_, {adjoint_});
      stream_.synchronize();
    }
    {
      torch::NoGradGuard no_grad;
      auto warm = compute_(input_);
      stream_.synchronize();
      capture(forward_, [&] { value_ = compute_(input_); });
    }
    {
      torch::AutoGradMode grad(true);
      capture(backward_, [&] {
        auto value = compute_(input_);
        auto gradients = torch::autograd::grad({value}, leaves_, {adjoint_});
        std::vector<torch::Tensor> pieces;
        for (const auto& gradient : gradients)
          pieces.push_back(gradient.reshape({-1}));
        flat_gradients_ = torch::cat(pieces);
      });
    }
    stream_.synchronize();
    const auto after =
        c10::cuda::CUDACachingAllocator::getDeviceStats(sample.get_device())
            .reserved_bytes[0]
            .current;
    TORCH_CHECK((std::max)(std::int64_t(0), after - before) <=
                    (std::int64_t(128) << 20),
                "Pose flow graph preparation reservation increment exceeds "
                "128 MiB");
  }
  ~PoseFlowGraphEntry() {
    const auto status = hipStreamSynchronize(stream_.stream());
    if (status != hipSuccess)
      TORCH_WARN("Pose flow graph destruction: ", hipGetErrorString(status));
  }
  bool matches(const std::vector<torch::Tensor>& parameters,
               const torch::Tensor& mask) const {
    auto tensors = parameters;
    tensors.push_back(mask);
    return identity_ == PoseFlowIdentity(tensors);
  }
  c10::Device device() const { return input_.device(); }
  void validate(const torch::Tensor& input) const {
    c10::cuda::CUDAGuard device_guard(input_.device());
    PoseFlowRequireIdle(input_.device());
    TORCH_CHECK(c10::cuda::getCurrentCUDAStream() == stream_ &&
                    PoseFlowIdentity(canonical_) == identity_ &&
                    !at::autocast::is_autocast_enabled(at::kCUDA) &&
                    input.device() == input_.device() &&
                    input.sizes() == input_.sizes() && PoseFlowPlain(input),
                "Pose flow graph stream, parameters, math policy or input "
                "changed before replay");
  }
  torch::Tensor forward(const torch::Tensor& input) {
    c10::cuda::CUDAGuard device_guard(input_.device());
    validate(input);
    c10::cuda::CUDACachingAllocator::recordStream(input.storage().data_ptr(),
                                                  stream_);
    input_.copy_(input);
    forward_->replay();
    // A pending loss owns its result; later positives cannot overwrite it.
    return value_.clone();
  }
  std::vector<torch::Tensor> backward(const torch::Tensor& input,
                                      const torch::Tensor& adjoint) {
    c10::cuda::CUDAGuard device_guard(input_.device());
    validate(input);
    TORCH_CHECK(adjoint.device() == input_.device() &&
                    adjoint.sizes() == adjoint_.sizes(),
                "Pose flow graph adjoint device or shape changed");
    c10::cuda::CUDACachingAllocator::recordStream(input.storage().data_ptr(),
                                                  stream_);
    c10::cuda::CUDACachingAllocator::recordStream(adjoint.storage().data_ptr(),
                                                  stream_);
    if (torch::GradMode::is_enabled()) {
      auto value = compute_(input);
      auto leaves = leaves_;
      leaves[0] = input;
      return torch::autograd::grad({value}, leaves, {adjoint}, true, true);
    }
    input_.copy_(input);
    adjoint_.copy_(adjoint);
    backward_->replay();
    auto owned = flat_gradients_.clone();
    std::vector<torch::Tensor> result;
    std::int64_t offset = 0;
    for (std::size_t i = 0; i < sizes_.size(); ++i) {
      result.push_back(owned.narrow(0, offset, sizes_[i]).view(shapes_[i]));
      offset += sizes_[i];
    }
    return result;
  }
};

class PoseFlowGraphFunction
    : public torch::autograd::Function<PoseFlowGraphFunction> {
 public:
  static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                               std::shared_ptr<PoseFlowGraphEntry> entry,
                               torch::Tensor input, at::TensorList parameters,
                               torch::Tensor mask) {
    using Owner = std::shared_ptr<PoseFlowGraphEntry>;
    // An opaque CPU tensor carries shared ownership through SavedVariable.
    // It never enters device math, outputs, serialization or user state.
    auto owner = torch::from_blob(
        new Owner(entry), {static_cast<std::int64_t>(sizeof(Owner))},
        [](void* p) { delete static_cast<Owner*>(p); },
        torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    std::vector<torch::Tensor> saved{input};
    saved.insert(saved.end(), parameters.begin(), parameters.end());
    saved.push_back(mask);
    saved.push_back(owner);
    ctx->save_for_backward(saved);
    return entry->forward(input);
  }
  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list gradients) {
    auto saved = ctx->get_saved_variables();
    auto& entry = *static_cast<std::shared_ptr<PoseFlowGraphEntry>*>(
        saved.back().data_ptr());
    auto result = entry->backward(saved.front(), gradients.at(0));
    result.insert(result.begin(), torch::Tensor{});  // shared owner argument
    result.push_back(torch::Tensor{});               // nontrainable mask
    return result;
  }
};

class PoseFlowGraph {
  std::shared_ptr<PoseFlowGraphEntry> entry_;
  std::uint64_t replays_ = 0;

 public:
  std::uint64_t replays() const noexcept { return replays_; }
  void clear() {
    if (!entry_) return;
    PoseFlowRequireIdle(entry_->device());
    TORCH_CHECK(entry_.use_count() == 1,
                "Finish pending pose backwards before migrating the model");
    entry_.reset();
  }
  std::optional<torch::Tensor> run(const torch::Tensor& input,
                                   const std::vector<torch::Tensor>& parameters,
                                   const torch::Tensor& mask,
                                   PoseFlowCompute compute) {
    if (!input.is_cuda()) return std::nullopt;
    PoseFlowRequireIdle(input.device());
    if (!torch::GradMode::is_enabled() || c10::InferenceMode::is_enabled() ||
        at::autocast::is_autocast_enabled(at::kCUDA) ||
        torch::jit::tracer::isTracing() || !PoseFlowPlain(input) ||
        !input.requires_grad() ||
        input.sizes() != torch::IntArrayRef({17, 2}) ||
        at::globalContext().deterministicAlgorithms() ||
        at::globalContext().allowTF32CuBLAS() ||
        at::globalContext().blasPreferredBackend() != at::BlasBackend::Cublas ||
        parameters.size() != 72 || !PoseFlowPlain(mask) ||
        mask.device() != input.device() || mask.requires_grad() ||
        mask.sizes() != torch::IntArrayRef({6, 2}) ||
        c10::cuda::getCurrentCUDAStream(input.get_device()) ==
            c10::cuda::getDefaultCUDAStream(input.get_device()))
      return std::nullopt;
    const std::vector<std::vector<std::int64_t>> expected{
        {64, 2}, {64}, {64, 64}, {64}, {2, 64}, {2}};
    for (std::size_t i = 0; i < parameters.size(); ++i) {
      const auto& parameter = parameters[i];
      if (!PoseFlowPlain(parameter) || !parameter.requires_grad() ||
          !parameter.is_leaf() || parameter.device() != input.device() ||
          parameter.sizes() != torch::IntArrayRef(expected[i % 6]))
        return std::nullopt;
    }
    c10::cuda::CUDAGuard device_guard(input.device());
    if (entry_ && !entry_->matches(parameters, mask)) {
      TORCH_CHECK(entry_.use_count() == 1,
                  "Finish pending pose backwards before changing the graph "
                  "stream, model storage or math policy");
      entry_.reset();
    }
    if (!entry_)
      entry_ = std::make_shared<PoseFlowGraphEntry>(std::move(compute),
                                                    parameters, mask, input);
    auto result = PoseFlowGraphFunction::apply(
        entry_, input, at::TensorList(parameters), mask);
    ++replays_;
    return result;
  }
};
#else
class PoseFlowGraph {
 public:
  std::uint64_t replays() const noexcept { return 0; }
  void clear() {}
  std::optional<torch::Tensor> run(const torch::Tensor&,
                                   const std::vector<torch::Tensor>&,
                                   const torch::Tensor&, PoseFlowCompute) {
    return std::nullopt;
  }
};
#endif
}  // namespace jyppx::liuding::models::yolo::detail
#endif  // JYPPX_LIUDING_VISION_MODELS_YOLO_POSE_FLOW_GRAPH_HPP
