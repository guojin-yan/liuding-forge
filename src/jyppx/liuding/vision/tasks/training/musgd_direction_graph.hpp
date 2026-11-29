// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_TRAINING_MUSGD_DIRECTION_GRAPH_HPP
#define JYPPX_LIUDING_VISION_TASKS_TRAINING_MUSGD_DIRECTION_GRAPH_HPP
#include <torch/torch.h>
#include <torch/version.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <vector>
#if defined(USE_ROCM) && TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR == 14
#define JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND 1
#include <torch/csrc/jit/frontend/tracer.h>

#include <ATen/autocast_mode.h>
#include <ATen/hip/HIPGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/hip/HIPCachingAllocator.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime_api.h>
#else
#define JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND 0
#endif
namespace jyppx::liuding::vision::tasks::detail {
struct MuSgdStorageRange {
  c10::Device device;
  std::uintptr_t begin, end;
};
inline std::optional<MuSgdStorageRange> MuSgdStorage(
    const torch::Tensor& tensor) {
  const auto& storage = tensor.storage();
  const auto begin = reinterpret_cast<std::uintptr_t>(storage.data_ptr().get());
  const auto bytes = storage.nbytes();
  if (!begin || bytes == 0 ||
      bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
    return std::nullopt;
  return MuSgdStorageRange{tensor.device(), begin, begin + bytes};
}
inline bool MuSgdStorageOverlaps(const MuSgdStorageRange& a,
                                 const MuSgdStorageRange& b) {
  return a.device == b.device && a.begin < b.end && b.begin < a.end;
}
inline bool MuSgdRecordDisjoint(const torch::Tensor& tensor,
                                std::vector<MuSgdStorageRange>& ranges) {
  const auto range = MuSgdStorage(tensor);
  if (!range) return false;
  for (const auto& existing : ranges)
    if (MuSgdStorageOverlaps(*range, existing)) return false;
  ranges.push_back(*range);
  return true;
}
inline bool MuSgdDisjointGradient(
    const torch::Tensor& tensor, const std::vector<MuSgdStorageRange>& ranges) {
  const auto range = MuSgdStorage(tensor);
  if (!range) return false;
  for (const auto& existing : ranges)
    if (MuSgdStorageOverlaps(*range, existing)) return false;
  return true;
}
inline constexpr std::int64_t kMuSgdGraphBudget = 512LL << 20;
#if JYPPX_MUSGD_DIRECTION_GRAPH_BACKEND
// The workflow scope is declared before its model/pipeline/optimizer objects.
// Caller-current transfer, forward, backward and graph replay share its stream.
class MuSgdWorkflowStream {
  std::optional<c10::cuda::CUDAStream> stream_;
  std::unique_ptr<c10::cuda::CUDAStreamGuard> guard_;

 public:
  MuSgdWorkflowStream(bool requested, const torch::Device& device) {
    if (!requested || !device.is_cuda()) return;
    const auto current = c10::cuda::getCurrentCUDAStream(device.index());
    hipStreamCaptureStatus status;
    TORCH_CHECK(hipStreamIsCapturing(current.stream(), &status) == hipSuccess,
                "MuSGD workflow capture query");
    TORCH_CHECK(status == hipStreamCaptureStatusNone &&
                    !at::cuda::is_graph_capture_active(),
                "MuSGD workflow cannot start inside another graph capture");
    current.synchronize();
    stream_ = c10::cuda::getStreamFromPool(false, device.index());
    guard_ = std::make_unique<c10::cuda::CUDAStreamGuard>(*stream_);
  }
  ~MuSgdWorkflowStream() {
    if (stream_) {
      const auto status = hipStreamSynchronize(stream_->stream());
      if (status != hipSuccess)
        TORCH_WARN("MuSGD workflow stream exit error: ",
                   hipGetErrorString(status));
    }
  }
};
struct MuSgdGraphInput {
  torch::Tensor flat;
  double scale;
};
struct MuSgdGraphSpec {
  std::int64_t rows, cols, stride0, stride1;
  double scale;
};
inline torch::Tensor OriginalMuSgdDirection(const MuSgdGraphInput& input,
                                            std::uint32_t steps) {
  auto matrix = input.flat.to(torch::kBFloat16);
  matrix.div_(matrix.norm() + 1e-7);
  const bool transposed = matrix.size(0) > matrix.size(1);
  if (transposed) matrix = matrix.transpose(0, 1);
  for (std::uint32_t i = 0; i < steps; ++i) {
    auto gram = matrix.matmul(matrix.transpose(0, 1));
    auto polynomial = gram * -4.7750 + (gram * 2.0315).matmul(gram);
    matrix = matrix * 3.4445 + polynomial.matmul(matrix);
  }
  if (transposed) matrix = matrix.transpose(0, 1);
  return (matrix.to(torch::kFloat32) * input.scale).to(torch::kBFloat16);
}
inline bool MuSgdGraphEligible(const torch::Tensor& value) {
  if (!value.is_cuda() || value.layout() != torch::kStrided ||
      value.numel() == 0 || value.scalar_type() != torch::kFloat ||
      !(value.is_contiguous() ||
        (value.dim() == 4 &&
         value.is_contiguous(torch::MemoryFormat::ChannelsLast))) ||
      value.is_conj() || value.is_neg() || torch::GradMode::is_enabled() ||
      c10::InferenceMode::is_enabled() ||
      at::autocast::is_autocast_enabled(at::kCUDA) ||
      torch::jit::tracer::isTracing() ||
      at::globalContext().allowTF32CuBLAS() ||
      at::globalContext().blasPreferredBackend() != at::BlasBackend::Cublas ||
      at::cuda::is_graph_capture_active())
    return false;
  hipStreamCaptureStatus status;
  TORCH_CHECK(hipStreamIsCapturing(
                  c10::cuda::getCurrentCUDAStream(value.get_device()).stream(),
                  &status) == hipSuccess,
              "MuSGD direction graph capture query");
  return status == hipStreamCaptureStatusNone;
}
struct MuSgdGraphEntry {
  c10::cuda::CUDAStream owner;
  torch::Tensor packed;
  std::vector<MuSgdGraphInput> inputs;
  std::vector<torch::Tensor> outputs;
  std::unique_ptr<at::cuda::CUDAGraph> graph;
  explicit MuSgdGraphEntry(c10::cuda::CUDAStream stream) : owner(stream) {}
};
class MuSgdDirectionGraph {
  std::string identity_;
  std::unique_ptr<MuSgdGraphEntry> entry_;
  std::uint64_t replays_ = 0;
  bool invalidated_ = false;
  static std::vector<torch::Tensor> calculate(
      const std::vector<MuSgdGraphInput>& values, std::uint32_t steps) {
    std::vector<torch::Tensor> result;
    result.reserve(values.size());
    for (const auto& value : values)
      result.push_back(OriginalMuSgdDirection(value, steps));
    return result;
  }
  static std::string identity(const std::vector<MuSgdGraphSpec>& specs,
                              c10::Device device, c10::cuda::CUDAStream stream,
                              std::uint32_t steps) {
    std::ostringstream key;
    key << device.str() << ':' << stream.id() << ':' << steps << ':'
        << at::globalContext().deterministicAlgorithms() << ':'
        << at::globalContext().deterministicAlgorithmsWarnOnly() << ':'
        << static_cast<int>(at::globalContext().allowBF16ReductionCuBLAS())
        << ':'
        << static_cast<int>(at::globalContext().allowFP16ReductionCuBLAS())
        << ':' << at::globalContext().allowFP16AccumulationCuBLAS() << ':'
        << static_cast<int>(at::globalContext().float32MatmulPrecision());
    for (const auto& spec : specs)
      key << ';' << spec.rows << ',' << spec.cols << ',' << spec.stride0 << ','
          << spec.stride1 << ',' << std::bit_cast<std::uint64_t>(spec.scale);
    return key.str();
  }
  static std::vector<MuSgdGraphSpec> describe(
      const std::vector<MuSgdGraphInput>& values) {
    std::vector<MuSgdGraphSpec> specs;
    specs.reserve(values.size());
    for (const auto& input : values) {
      const auto& flat = input.flat;
      TORCH_CHECK(flat.dim() == 2 && flat.scalar_type() == torch::kFloat &&
                      flat.is_non_overlapping_and_dense() && !flat.is_conj() &&
                      !flat.is_neg(),
                  "MuSGD direction graph dense input");
      specs.push_back({flat.size(0), flat.size(1), flat.stride(0),
                       flat.stride(1), input.scale});
    }
    return specs;
  }

 public:
  std::uint64_t replays() const noexcept { return replays_; }
  void require_idle_context(c10::Device device) {
    if (!device.is_cuda()) return;
    hipStreamCaptureStatus status;
    TORCH_CHECK(hipStreamIsCapturing(
                    c10::cuda::getCurrentCUDAStream(device.index()).stream(),
                    &status) == hipSuccess,
                "MuSGD graph context query");
    if (status != hipStreamCaptureStatusNone ||
        at::cuda::is_graph_capture_active()) {
      invalidated_ = true;
      TORCH_CHECK(
          false,
          "MuSGD direction capture requires an exclusive stream outside other "
          "graph captures; destroy the outer graph before resuming");
    }
  }
  ~MuSgdDirectionGraph() {
    if (entry_) {
      const auto status = hipStreamSynchronize(entry_->owner.stream());
      if (status != hipSuccess)
        TORCH_WARN("MuSGD graph destruction stream error: ",
                   hipGetErrorString(status));
    }
  }
  void clear() {
    if (entry_) {
      entry_->owner.synchronize();
      entry_.reset();
    }
    identity_.clear();
    invalidated_ = false;
  }
  // A fallback inside an outer capture must not synchronize or destroy an
  // existing cached graph. Keep it until the next ordinary call/explicit reset.
  bool try_clear() {
    if (!entry_) {
      identity_.clear();
      return true;
    }
    if (at::cuda::is_graph_capture_active()) {
      invalidated_ = true;
      return false;
    }
    for (const auto stream :
         {entry_->owner,
          c10::cuda::getCurrentCUDAStream(entry_->owner.device_index())}) {
      hipStreamCaptureStatus status;
      TORCH_CHECK(hipStreamIsCapturing(stream.stream(), &status) == hipSuccess,
                  "MuSGD graph reset capture query");
      if (status != hipStreamCaptureStatusNone) {
        invalidated_ = true;
        return false;
      }
    }
    clear();
    return true;
  }
  bool prepare(const std::vector<MuSgdGraphSpec>& specs, c10::Device device,
               std::uint32_t steps, std::int64_t budget = kMuSgdGraphBudget) {
    if (specs.empty() || specs.size() > 1024 || budget < 0 ||
        budget > kMuSgdGraphBudget || steps < 1 || steps > 16 ||
        !device.is_cuda()) {
      clear();
      return false;
    }
    std::int64_t total = 0, estimate = 0;
    for (const auto& spec : specs) {
      // Bound each multiplication before computing it; no signed overflow.
      if (spec.rows <= 0 || spec.cols <= 0 || spec.rows > budget / spec.cols ||
          !std::isfinite(spec.scale)) {
        clear();
        return false;
      }
      if (!((spec.stride0 == spec.cols && spec.stride1 == 1) ||
            (spec.stride0 == 1 && spec.stride1 == spec.rows))) {
        clear();
        return false;
      }
      const auto n = spec.rows * spec.cols,
                 smaller = (std::min)(spec.rows, spec.cols);
      if (smaller > budget / smaller) {
        clear();
        return false;
      }
      const auto square = smaller * smaller;
      if (n > budget / 6 || square > budget / 6 || n > budget / (6 * steps) ||
          square > budget / (6 * steps)) {
        clear();
        return false;
      }
      const auto part = 6 * n + 6 * std::int64_t(steps) * (square + n);
      if (part > budget - estimate || n > budget - total) {
        clear();
        return false;
      }
      estimate += part;
      total += n;
    }
    c10::cuda::CUDAGuard device_guard(device);
    const auto current = c10::cuda::getCurrentCUDAStream(device.index());
    if (current == c10::cuda::getDefaultCUDAStream(device.index())) {
      clear();
      return false;
    }
    const auto key = identity(specs, device, current, steps);
    if (entry_ && !invalidated_ && key == identity_) return true;
    clear();
    current.synchronize();
    const auto before =
        c10::cuda::CUDACachingAllocator::getDeviceStats(device.index())
            .reserved_bytes[0]
            .current;
    auto next = std::make_unique<MuSgdGraphEntry>(current);
    next->packed = torch::zeros(
        {total}, torch::TensorOptions().device(device).dtype(torch::kFloat));
    current.synchronize();
    std::int64_t offset = 0;
    for (const auto& spec : specs) {
      auto input =
          next->packed.narrow(0, offset, spec.rows * spec.cols)
              .as_strided({spec.rows, spec.cols}, {spec.stride0, spec.stride1});
      next->inputs.push_back({input, spec.scale});
      offset += spec.rows * spec.cols;
    }
    const auto capture_stream = current;
    std::vector<std::vector<std::int64_t>> strides;
    {
      c10::cuda::CUDAStreamGuard side_guard(capture_stream);
      {
        auto warm = calculate(next->inputs, steps);
        for (const auto& x : warm) strides.push_back(x.strides().vec());
        capture_stream.synchronize();
      }
      next->graph = std::make_unique<at::cuda::CUDAGraph>();
      next->graph->capture_begin();
      next->outputs = calculate(next->inputs, steps);
      next->graph->capture_end();
    }
    const auto after =
        c10::cuda::CUDACachingAllocator::getDeviceStats(device.index())
            .reserved_bytes[0]
            .current;
    TORCH_CHECK(
        (std::max)(estimate, (std::max)(std::int64_t(0), after - before)) <=
            budget,
        "MuSGD direction graph retained workspace bound before state mutation");
    for (std::size_t i = 0; i < strides.size(); ++i)
      TORCH_CHECK(next->outputs[i].strides().vec() == strides[i],
                  "MuSGD direction graph output layout");
    identity_ = key;
    entry_ = std::move(next);
    return true;
  }
  const std::vector<torch::Tensor>& consume(
      const std::vector<MuSgdGraphInput>& values, std::uint32_t steps) {
    TORCH_CHECK(entry_ && !values.empty(),
                "MuSGD direction graph requires successful prepare");
    const auto device = values.front().flat.device();
    c10::cuda::CUDAGuard device_guard(device);
    const auto current = c10::cuda::getCurrentCUDAStream(device.index());
    TORCH_CHECK(
        identity(describe(values), device, current, steps) == identity_,
        "MuSGD direction graph update metadata differs after preparation");
    std::vector<torch::Tensor> physical;
    physical.reserve(values.size());
    for (const auto& input : values) {
      TORCH_CHECK(input.flat.device() == device,
                  "MuSGD direction graph device mismatch");
      physical.push_back(input.flat.as_strided({input.flat.numel()}, {1}));
    }
    torch::cat_out(entry_->packed, physical);
    entry_->graph->replay();
    ++replays_;
    return entry_->outputs;
  }
  const std::vector<torch::Tensor>& run(
      const std::vector<MuSgdGraphInput>& values, std::uint32_t steps) {
    TORCH_CHECK(!values.empty() && prepare(describe(values),
                                           values.front().flat.device(), steps),
                "MuSGD direction graph input budget/eligibility");
    return consume(values, steps);
  }
};

#else
struct MuSgdGraphInput {
  torch::Tensor flat;
  double scale;
};
struct MuSgdGraphSpec {
  std::int64_t rows, cols, stride0, stride1;
  double scale;
};
inline bool MuSgdGraphEligible(const torch::Tensor&) { return false; }
class MuSgdWorkflowStream {
 public:
  MuSgdWorkflowStream(bool, const torch::Device&) {}
};
class MuSgdDirectionGraph {
  std::vector<torch::Tensor> unused_;

 public:
  void clear() {}
  bool try_clear() { return true; }
  void require_idle_context(c10::Device) {}
  std::uint64_t replays() const noexcept { return 0; }
  bool prepare(const std::vector<MuSgdGraphSpec>&, c10::Device, std::uint32_t,
               std::int64_t = kMuSgdGraphBudget) {
    return false;
  }
  const std::vector<torch::Tensor>& consume(const std::vector<MuSgdGraphInput>&,
                                            std::uint32_t) {
    TORCH_CHECK(false, "MuSGD graph backend unavailable");
    return unused_;
  }
};
#endif
}  // namespace jyppx::liuding::vision::tasks::detail
#endif
