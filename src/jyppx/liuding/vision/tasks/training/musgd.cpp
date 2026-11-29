// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "checkpoint_codec.hpp"
#include "musgd_direction_graph.hpp"

#include <jyppx/liuding/nn/model_checkpoint_participant.hpp>
#include <jyppx/liuding/vision/tasks/training/musgd.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <tuple>
namespace jyppx::liuding::vision::tasks {
namespace {
using Bf16BucketKey =
    std::tuple<std::int64_t, double, c10::DeviceType, std::int64_t>;

// Check every batch before changing any parameter or momentum buffer.
void CheckBatchedGramBudget(const std::vector<optim::SgdParameterGroup>& groups,
                            std::int64_t limit) {
  using I = std::int64_t;
  for (const auto& group : groups) {
    std::map<Bf16BucketKey, std::vector<I>> buckets;
    for (const auto& binding : group.parameters) {
      const auto grad = binding.parameter.grad();
      if (!grad.defined() || grad.dim() < 2) continue;
      const auto scale = std::sqrt(
          (std::max)(1., static_cast<double>(grad.size(-2)) / grad.size(-1)));
      buckets[{grad.numel() / grad.size(0), scale, grad.device().type(),
               grad.device().index()}]
          .push_back(grad.size(0));
    }
    for (auto& [key, rows] : buckets) {
      std::sort(rows.begin(), rows.end(), std::greater<>{});
      for (std::size_t first = 0; first < rows.size();) {
        auto last = first + 1;
        while (last < rows.size() && rows[first] <= 16 * rows[last]) ++last;
        const I smaller = (std::min)(rows[first], std::get<0>(key));
        if (smaller > limit / smaller / static_cast<I>(last - first))
          throw ResourceExhausted(
              "MuSGD batched Gram workspace bound exceeded");
        first = last;
      }
    }
  }
}

class PrefixWriter : public StateWriter {
 public:
  StateWriter& target;
  std::string prefix;
  PrefixWriter(StateWriter& t, std::string p)
      : target(t), prefix(std::move(p)) {}
  void write_blob(std::string_view n, std::span<const std::byte> b) override {
    target.write_blob(prefix + std::string(n), b);
  }
};
class PrefixReader : public StateReader {
 public:
  const StateReader& source;
  StateManifest descriptor;
  std::string prefix;
  PrefixReader(const StateReader& s, StateManifest d, std::string p)
      : source(s), descriptor(std::move(d)), prefix(std::move(p)) {}
  const StateManifest& manifest() const noexcept override { return descriptor; }
  bool contains(std::string_view n) const override {
    return source.contains(prefix + std::string(n));
  }
  std::span<const std::byte> read_blob(std::string_view n,
                                       std::uint64_t max) const override {
    return source.read_blob(prefix + std::string(n), max);
  }
};
class Snapshot : public StateReader, public StateWriter {
 public:
  StateManifest descriptor;
  std::map<std::string, std::vector<std::byte>> blobs;
  std::uint64_t bytes = 0;
  explicit Snapshot(StateManifest d) : descriptor(std::move(d)) {}
  const StateManifest& manifest() const noexcept override { return descriptor; }
  bool contains(std::string_view n) const override {
    return blobs.contains(std::string(n));
  }
  std::span<const std::byte> read_blob(std::string_view n,
                                       std::uint64_t max) const override {
    const auto& v = blobs.at(std::string(n));
    if (v.size() > max) throw ResourceExhausted("MuSGD snapshot read bound");
    return v;
  }
  void write_blob(std::string_view n, std::span<const std::byte> b) override {
    if (b.size() > (4ULL << 30U) - bytes)
      throw ResourceExhausted("MuSGD rollback snapshot exceeds 4 GiB");
    blobs.emplace(n, std::vector<std::byte>(b.begin(), b.end()));
    bytes += b.size();
  }
};
}  // namespace
struct MuSgdOptimizer::Impl {
  std::string id, recipe;
  MuSgdOptions options;
  std::vector<optim::SgdParameterGroup> groups;
  std::shared_ptr<optim::SgdOptimizerAdapter> sgd;
  std::unique_ptr<optim::SgdOptimizerCheckpointParticipant> sgd_checkpoint;
  std::shared_ptr<torch::nn::Module> momentum =
      std::make_shared<torch::nn::Module>();
  std::unique_ptr<nn::ModelCheckpointParticipant> momentum_checkpoint;
  std::vector<Tensor> buffers;
  std::vector<std::string> ids;
  std::vector<double> rates;
  detail::MuSgdDirectionGraph direction_graph;
  Impl(std::string value, std::vector<optim::SgdParameterGroup> g,
       MuSgdOptions o)
      : id(std::move(value)), options(o), groups(std::move(g)) {
    if (!state::Identifier(id) || !std::isfinite(o.muon) || o.muon < 0 ||
        !std::isfinite(o.sgd) || o.sgd <= 0 || o.newton_schulz_steps < 1 ||
        o.newton_schulz_steps > 16 || o.max_gram_elements < 1 ||
        (o.math != MuSgdMath::fp32_native &&
         o.math != MuSgdMath::bf16_batched &&
         o.math != MuSgdMath::bf16_separate) ||
        (o.capture_directions && o.math != MuSgdMath::bf16_separate))
      throw InvalidArgument("Invalid MuSGD profile");
    // Split matrix and vector parameters so pure SGD vectors retain full LR.
    std::vector<optim::SgdParameterGroup> split;
    for (const auto& group : groups)
      for (bool matrix : {true, false}) {
        auto part = group;
        part.group_id += (matrix ? ".muon" : ".sgd");
        part.parameters.clear();
        for (const auto& p : group.parameters)
          if ((p.parameter.dim() >= 2) == matrix) part.parameters.push_back(p);
        if (part.parameters.empty()) continue;
        split.push_back(std::move(part));
      }
    groups = std::move(split);
    auto native = groups;
    std::size_t index = 0;
    for (auto& group : native) {
      ids.push_back(group.group_id);
      rates.push_back(group.options.learning_rate);
      const bool matrix = group.group_id.ends_with(".muon");
      if (matrix) group.options.learning_rate *= o.sgd;
      for (const auto& binding : group.parameters) {
        if (matrix) {
          if (binding.parameter.scalar_type() != torch::kFloat32 ||
              binding.parameter.layout() != torch::kStrided)
            throw InvalidArgument(
                "MuSGD native profile requires dense FP32 model parameters");
          const auto rows = binding.parameter.size(0),
                     cols = binding.parameter.numel() / rows,
                     minimum = (std::min)(rows, cols);
          if (minimum > o.max_gram_elements / minimum)
            throw ResourceExhausted("MuSGD Gram workspace bound exceeded");
          buffers.push_back(
              momentum->register_buffer("momentum_" + std::to_string(index++),
                                        torch::zeros_like(binding.parameter)));
        } else
          buffers.push_back(Tensor{});
      }
    }
    if (!index) momentum->register_buffer("empty", torch::zeros({1}));
    sgd = std::make_shared<optim::SgdOptimizerAdapter>(id + ".sgd",
                                                       std::move(native));
    sgd_checkpoint =
        std::make_unique<optim::SgdOptimizerCheckpointParticipant>(sgd);
    momentum_checkpoint = std::make_unique<nn::ModelCheckpointParticipant>(
        std::make_shared<nn::ModelStateView>(momentum),
        nn::ModelCheckpointParticipantOptions{.participant_id =
                                                  id + ".momentum"});
    recipe =
        nlohmann::json{
            o.math == MuSgdMath::fp32_native    ? "musgd/fp32-ns/v1"
            : o.math == MuSgdMath::bf16_batched ? "musgd/bf16-batched-ns/v1"
                                                : "musgd/bf16-separate-ns/v1",
            o.muon, o.sgd, o.newton_schulz_steps, o.max_gram_elements}
            .dump();
  }
};
MuSgdOptimizer::MuSgdOptimizer(std::string id,
                               std::vector<optim::SgdParameterGroup> groups,
                               MuSgdOptions options)
    : impl_(std::make_unique<Impl>(std::move(id), std::move(groups), options)) {
}
MuSgdOptimizer::~MuSgdOptimizer() = default;
Tensor MuSgdOptimizer::step(LossClosure closure) {
  Tensor loss;
  if (closure) loss = closure();
  auto& s = *impl_;
  torch::NoGradGuard guard;
  std::size_t index = 0;
  for (const auto& g : s.groups)
    for (const auto& p : g.parameters) {
      const auto grad = p.parameter.grad();
      if (grad.defined() &&
          (grad.is_sparse() || grad.device() != p.parameter.device() ||
           grad.sizes() != p.parameter.sizes() ||
           grad.scalar_type() != p.parameter.scalar_type()))
        throw InvalidArgument("MuSGD gradient topology mismatch");
    }
  std::vector<detail::MuSgdGraphSpec> specs;
  if (s.options.capture_directions) {
    const auto check_context = [&] {
      for (const auto& group : s.groups)
        for (const auto& binding : group.parameters)
          if (binding.parameter.is_cuda()) {
            s.direction_graph.require_idle_context(binding.parameter.device());
            return;
          }
    };
    check_context();
  }
  const auto prepare_graph = [&] {
    std::vector<detail::MuSgdStorageRange> persistent;
    std::optional<torch::Device> device;
    for (const auto& group : s.groups)
      for (const auto& binding : group.parameters) {
        const auto& p = binding.parameter;
        if (!detail::MuSgdGraphEligible(p) ||
            !detail::MuSgdRecordDisjoint(p, persistent) ||
            (device && p.device() != *device))
          return false;
        device = p.device();
      }
    for (const auto& buffer : s.buffers)
      if (buffer.defined() && !detail::MuSgdRecordDisjoint(buffer, persistent))
        return false;
    std::size_t bi = 0;
    for (const auto& group : s.groups)
      for (const auto& binding : group.parameters) {
        const auto grad = binding.parameter.grad();
        const auto& buffer = s.buffers[bi++];
        if (!grad.defined()) continue;
        if (grad.layout() != torch::kStrided ||
            !grad.is_non_overlapping_and_dense() || grad.is_conj() ||
            grad.is_neg() || grad.strides() != binding.parameter.strides() ||
            !detail::MuSgdDisjointGradient(grad, persistent))
          return false;
        if (!buffer.defined()) continue;
        if (buffer.strides() != grad.strides()) return false;
        const auto rows = grad.size(0), cols = grad.numel() / rows;
        const auto scale = std::sqrt(
            (std::max)(1., static_cast<double>(grad.size(-2)) / grad.size(-1)));
        specs.push_back({rows, cols, cols, 1, scale});
      }
    // Allocate/warm/capture before mutating momentum, parameters or delegated
    // SGD.
    return device && !specs.empty() &&
           s.direction_graph.prepare(specs, *device,
                                     s.options.newton_schulz_steps);
  };
  const bool grouped = s.options.capture_directions && prepare_graph();
  if (!grouped) s.direction_graph.try_clear();
  if (grouped) {
    struct Pending {
      Tensor parameter;
      double alpha;
    };
    std::vector<Pending> pending;
    std::vector<detail::MuSgdGraphInput> inputs;
    pending.reserve(specs.size());
    inputs.reserve(specs.size());
    std::size_t bi = 0;
    for (std::size_t gi = 0; gi < s.groups.size(); ++gi)
      for (const auto& binding : s.groups[gi].parameters) {
        auto buffer = s.buffers[bi++];
        const auto grad = binding.parameter.grad();
        if (!buffer.defined() || !grad.defined()) continue;
        const auto& options = s.groups[gi].options;
        buffer.lerp_(grad, 1 - options.momentum);
        auto update = options.nesterov
                          ? torch::lerp(grad, buffer, options.momentum)
                          : buffer;
        auto flat = update.reshape({update.size(0), -1});
        const auto scale = std::sqrt(
            (std::max)(1., static_cast<double>(grad.size(-2)) / grad.size(-1)));
        inputs.push_back({flat, scale});
        pending.push_back({binding.parameter, -s.rates[gi] * s.options.muon});
      }
    const auto& directions =
        s.direction_graph.consume(inputs, s.options.newton_schulz_steps);
    for (std::size_t i = 0; i < directions.size(); ++i)
      pending[i].parameter.add_(directions[i].reshape_as(pending[i].parameter),
                                pending[i].alpha);
    s.sgd->step();
    return loss;
  }
  if (s.options.math == MuSgdMath::bf16_batched) {
    CheckBatchedGramBudget(s.groups, s.options.max_gram_elements);
    using I = std::int64_t;
    struct Update {
      Tensor parameter, matrix;
    };
    for (std::size_t gi = 0; gi < s.groups.size(); ++gi) {
      const auto& group = s.groups[gi];
      std::map<Bf16BucketKey, std::vector<Update>> buckets;
      for (const auto& binding : group.parameters) {
        auto buffer = s.buffers[index++];
        const auto grad = binding.parameter.grad();
        if (!buffer.defined() || !grad.defined()) continue;
        const auto& o = group.options;
        buffer.mul_(o.momentum).add_(grad, 1 - o.momentum);
        auto update =
            o.nesterov ? buffer * o.momentum + grad * (1 - o.momentum) : buffer;
        if (update.dim() == 4 &&
            update.is_contiguous(torch::MemoryFormat::ChannelsLast))
          update = update.permute({0, 2, 3, 1});
        auto matrix = update.reshape({update.size(0), -1});
        const auto scale = std::sqrt(
            (std::max)(1., static_cast<double>(grad.size(-2)) / grad.size(-1)));
        buckets[{matrix.size(1), scale, grad.device().type(),
                 grad.device().index()}]
            .push_back({binding.parameter, matrix});
      }
      for (auto& [key, items] : buckets) {
        std::stable_sort(items.begin(), items.end(),
                         [](const auto& a, const auto& b) {
                           return a.matrix.size(0) > b.matrix.size(0);
                         });
        for (std::size_t first = 0; first < items.size();) {
          auto last = first + 1;
          while (last < items.size() &&
                 items[first].matrix.size(0) <= 16 * items[last].matrix.size(0))
            ++last;
          const I rows = items[first].matrix.size(0), cols = std::get<0>(key);
          const I count = static_cast<I>(last - first);
          auto matrix =
              torch::zeros({count, rows, cols}, items[first].matrix.options());
          for (auto j = first; j < last; ++j)
            matrix[static_cast<I>(j - first)]
                .narrow(0, 0, items[j].matrix.size(0))
                .add_(items[j].matrix);
          matrix = matrix.to(torch::kBFloat16);
          matrix.div_(torch::linalg_vector_norm(matrix, 2,
                                                std::vector<I>{-2, -1}, true) +
                      1e-7);
          const bool transposed = rows > cols;
          if (transposed) matrix = matrix.transpose(-2, -1);
          for (std::uint32_t i = 0; i < s.options.newton_schulz_steps; ++i) {
            auto gram = matrix.matmul(matrix.transpose(-2, -1));
            auto polynomial = torch::baddbmm(gram, gram, gram, -4.7750, 2.0315);
            matrix = torch::baddbmm(matrix, polynomial, matrix, 3.4445, 1.);
          }
          if (transposed) matrix = matrix.transpose(-2, -1);
          matrix = matrix.contiguous().to(torch::kFloat32);
          matrix.mul_(std::get<1>(key));
          for (auto j = first; j < last; ++j) {
            auto update = matrix[static_cast<I>(j - first)].narrow(
                0, 0, items[j].matrix.size(0));
            auto parameter = items[j].parameter;
            if (parameter.dim() == 4 &&
                parameter.is_contiguous(torch::MemoryFormat::ChannelsLast))
              update = update
                           .reshape({parameter.size(0), parameter.size(2),
                                     parameter.size(3), parameter.size(1)})
                           .permute({0, 3, 1, 2});
            else
              update = update.reshape_as(parameter);
            parameter.add_(update, -s.rates[gi] * s.options.muon);
          }
          first = last;
        }
      }
    }
  } else
    for (std::size_t gi = 0; gi < s.groups.size(); ++gi)
      for (const auto& binding : s.groups[gi].parameters) {
        auto buffer = s.buffers[index++];
        const auto grad = binding.parameter.grad();
        if (!buffer.defined() || !grad.defined()) continue;
        const auto& o = s.groups[gi].options;
        if (s.options.math == MuSgdMath::bf16_separate) {
          buffer.lerp_(grad, 1 - o.momentum);
          auto update =
              o.nesterov ? torch::lerp(grad, buffer, o.momentum) : buffer;
          auto matrix =
              update.reshape({update.size(0), -1}).to(torch::kBFloat16);
          matrix.div_(matrix.norm() + 1e-7);
          const bool transposed = matrix.size(0) > matrix.size(1);
          if (transposed) matrix = matrix.transpose(0, 1);
          for (std::uint32_t i = 0; i < s.options.newton_schulz_steps; ++i) {
            auto gram = matrix.matmul(matrix.transpose(0, 1));
            // Preserve each BF16 rounding boundary, including the scalar
            // multiply before the Gram product; baddbmm is a different profile.
            auto polynomial = gram * -4.7750 + (gram * 2.0315).matmul(gram);
            matrix = matrix * 3.4445 + polynomial.matmul(matrix);
          }
          if (transposed) matrix = matrix.transpose(0, 1);
          const auto scale =
              std::sqrt((std::max)(1., static_cast<double>(grad.size(-2)) /
                                           grad.size(-1)));
          // Native CPU BF16 in-place multiplication can quantize the scalar
          // first. Keep FP32 scalar arithmetic and round the result to BF16.
          matrix = (matrix.to(torch::kFloat32) * scale).to(torch::kBFloat16);
          binding.parameter.add_(matrix.reshape_as(binding.parameter),
                                 -s.rates[gi] * s.options.muon);
          continue;
        }
        buffer.mul_(o.momentum).add_(grad, 1 - o.momentum);
        auto update =
            o.nesterov ? buffer * o.momentum + grad * (1 - o.momentum) : buffer;
        auto matrix = update.reshape({update.size(0), -1});
        bool transposed = matrix.size(0) > matrix.size(1);
        if (transposed) matrix = matrix.transpose(0, 1);
        matrix = matrix / (matrix.norm() + 1e-7);
        for (std::uint32_t i = 0; i < s.options.newton_schulz_steps; ++i) {
          auto gram = matrix.matmul(matrix.transpose(0, 1));
          matrix = matrix * 3.4445 +
                   (-4.7750 * gram + 2.0315 * gram.matmul(gram)).matmul(matrix);
        }
        if (transposed) matrix = matrix.transpose(0, 1);
        const auto scale = std::sqrt(
            (std::max)(1., static_cast<double>(grad.size(-2)) / grad.size(-1)));
        binding.parameter.add_(matrix.reshape_as(binding.parameter),
                               -s.rates[gi] * s.options.muon * scale);
      }
  s.sgd->step();
  return loss;
}
void MuSgdOptimizer::zero_grad(bool none) { impl_->sgd->zero_grad(none); }
void MuSgdOptimizer::synchronize_parameter_placement() {
  auto& s = *impl_;
  s.direction_graph.clear();
  s.sgd->synchronize_parameter_placement();
  std::size_t index = 0;
  for (const auto& g : s.groups)
    for (const auto& p : g.parameters) {
      auto& buffer = s.buffers[index++];
      if (buffer.defined() && buffer.device() != p.parameter.device())
        throw InvalidArgument(
            "Place MuSGD parameters before optimizer construction");
    }
}
std::vector<optim::OptimizerParameterBinding>
MuSgdOptimizer::parameter_bindings() const {
  return impl_->sgd->parameter_bindings();
}
std::size_t MuSgdOptimizer::parameter_count() const noexcept {
  return impl_->sgd->parameter_count();
}
std::uint64_t MuSgdOptimizer::completed_steps() const noexcept {
  return impl_->sgd->completed_steps();
}
const std::string& MuSgdOptimizer::optimizer_id() const noexcept {
  return impl_->id;
}
const std::vector<std::string>& MuSgdOptimizer::parameter_group_ids()
    const noexcept {
  return impl_->ids;
}
std::vector<double> MuSgdOptimizer::learning_rates() const {
  return impl_->rates;
}

std::uint64_t MuSgdOptimizer::direction_graph_replays() const noexcept {
  return impl_->direction_graph.replays();
}
std::vector<double> MuSgdOptimizer::momentums() const {
  std::vector<double> values;
  values.reserve(impl_->groups.size());
  for (const auto& group : impl_->groups)
    values.push_back(group.options.momentum);
  return values;
}

void MuSgdOptimizer::set_momentums(const std::vector<double>& momentums) {
  auto& s = *impl_;
  if (momentums.size() != s.groups.size())
    throw InvalidArgument("MuSGD momentum group count mismatch");
  s.sgd->set_momentums(momentums);
  for (std::size_t index = 0; index < momentums.size(); ++index)
    s.groups[index].options.momentum = momentums[index];
}

void MuSgdOptimizer::set_learning_rates(const std::vector<double>& rates) {
  auto& s = *impl_;
  if (rates.size() != s.groups.size())
    throw InvalidArgument("MuSGD LR group count mismatch");
  auto native = rates;
  for (std::size_t i = 0; i < rates.size(); ++i) {
    if (!std::isfinite(rates[i]) || rates[i] < 0)
      throw InvalidArgument("Invalid MuSGD LR");
    if (s.groups[i].group_id.ends_with(".muon")) native[i] *= s.options.sgd;
  }
  s.sgd->set_learning_rates(native);
  s.rates = rates;
}
std::string MuSgdOptimizer::participant_id() const { return impl_->id; }
StateManifest MuSgdOptimizer::describe_state() const {
  const auto& s = *impl_;
  StateManifest m{.participant_id = s.id,
                  .schema_version = 2,
                  .fields = {{"recipe", "application/json", 65536},
                             {"learning_rates", "application/octet-stream",
                              8 + 8 * s.rates.size()}}};
  for (auto [participant, prefix] :
       std::vector<std::pair<const CheckpointParticipant*, std::string>>{
           {s.sgd_checkpoint.get(), "sgd_"},
           {s.momentum_checkpoint.get(), "muon_"}})
    for (auto field : participant->describe_state().fields) {
      field.name = prefix + field.name;
      m.fields.push_back(std::move(field));
    }
  return m;
}
void MuSgdOptimizer::save_state(StateWriter& writer) const {
  auto& s = *impl_;
  writer.write_blob("recipe", std::as_bytes(std::span(s.recipe)));
  std::vector<std::byte> rates;
  state::Append(rates, s.rates.size());
  for (const auto rate : s.rates)
    state::Append(rates, std::bit_cast<std::uint64_t>(rate));
  writer.write_blob("learning_rates", rates);
  PrefixWriter a(writer, "sgd_"), b(writer, "muon_");
  s.sgd_checkpoint->save_state(a);
  s.momentum_checkpoint->save_state(b);
}
void MuSgdOptimizer::load_state(const StateReader& reader,
                                RestorePolicy policy) {
  auto& s = *impl_;
  s.direction_graph.clear();
  state::VerifyManifest(reader.manifest(), describe_state(), policy);
  state::VerifyText(reader, "recipe", s.recipe, 65536);
  const auto encoded_rates =
      reader.read_blob("learning_rates", 8 + 8 * s.rates.size());
  std::size_t offset = 0;
  if (state::Read(encoded_rates, offset) != s.rates.size())
    throw CompatibilityError("MuSGD learning-rate group count differs");
  std::vector<double> rates;
  rates.reserve(s.rates.size());
  for (std::size_t i = 0; i < s.rates.size(); ++i) {
    const auto rate = std::bit_cast<double>(state::Read(encoded_rates, offset));
    if (!std::isfinite(rate) || rate < 0)
      throw SerializationError("Invalid MuSGD checkpoint learning rate");
    rates.push_back(rate);
  }
  if (offset != encoded_rates.size())
    throw SerializationError("Trailing MuSGD checkpoint learning-rate bytes");
  Snapshot old_sgd(s.sgd_checkpoint->describe_state()),
      old_momentum(s.momentum_checkpoint->describe_state());
  s.sgd_checkpoint->save_state(old_sgd);
  s.momentum_checkpoint->save_state(old_momentum);
  PrefixReader a(reader, old_sgd.descriptor, "sgd_"),
      b(reader, old_momentum.descriptor, "muon_");
  try {
    s.sgd_checkpoint->load_state(a, policy);
    s.momentum_checkpoint->load_state(b, policy);
    const auto delegated_rates = s.sgd->learning_rates();
    for (std::size_t i = 0; i < rates.size(); ++i) {
      const auto expected = s.groups[i].group_id.ends_with(".muon")
                                ? rates[i] * s.options.sgd
                                : rates[i];
      if (std::bit_cast<std::uint64_t>(expected) !=
          std::bit_cast<std::uint64_t>(delegated_rates[i]))
        throw CompatibilityError(
            "MuSGD learning rates disagree with delegated SGD state");
    }
  } catch (...) {
    s.sgd_checkpoint->load_state(old_sgd, RestorePolicy::exact_only);
    s.momentum_checkpoint->load_state(old_momentum, RestorePolicy::exact_only);
    throw;
  }
  const auto momentums = s.sgd->momentums();
  for (std::size_t i = 0; i < rates.size(); ++i) {
    s.groups[i].options.momentum = momentums[i];
  }
  s.rates = std::move(rates);
}
}  // namespace jyppx::liuding::vision::tasks
