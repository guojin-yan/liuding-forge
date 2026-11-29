// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_TRAINING_MUSGD_HPP
#define JYPPX_LIUDING_VISION_TASKS_TRAINING_MUSGD_HPP
/** @file musgd.hpp @brief Native momentum/orthogonalization plus delegated SGD.
 */
#include <jyppx/liuding/optim/sgd_adapter.hpp>
namespace jyppx::liuding::vision::tasks {
enum class MuSgdMath {
  fp32_native,
  bf16_batched,
  bf16_separate  ///< Per-matrix lerp and separately rounded BF16 operations.
};
struct MuSgdOptions {
  double muon = .5;
  double sgd = .5;
  std::uint32_t newton_schulz_steps = 5;
  std::int64_t max_gram_elements = 16777216;
  MuSgdMath math = MuSgdMath::fp32_native;
  /** @brief Reuse a direction graph for the separate BF16 profile; default off.
   * Currently qualified on the declared ROCm 2.14 development backend. Direct
   * callers must use a nondefault current GPU stream; the vision workflow owns
   * this stream when its corresponding recipe option is enabled. The stream
   * must be exclusive to this optimizer's capture lifetime. Starting an update
   * inside another capture is rejected before state changes; destroy that
   * outer graph before resuming. Unsupported backends, layouts and aliases use
   * the original arithmetic.
   * One topology is retained per optimizer, with a 512 MiB preparation estimate
   * and retained-reservation guard; this is not a total device-memory cap.
   * Preparation errors propagate before momentum/parameters change. Graphs and
   * their owner stream are synchronized before replacement or destruction.
   */
  bool capture_directions = false;
};
/** @brief Explicit FP32 Newton-Schulz MuSGD profile, with exact native state.
 * Rank>=2 parameters receive orthogonalized EMA momentum followed by weighted
 * SGD; vectors receive standard SGD. SGD decay sees post-Muon parameters.
 * Nesterov and momentum follow each frozen parameter group's recipe. This
 * native FP32 arithmetic profile is distinct from both opt-in BF16 profiles.
 * bf16_batched retains fused batched arithmetic; bf16_separate uses per-matrix
 * BF16 products, sums and scaling with separate rounding. Missing gradients
 * are skipped in every profile. Their checkpoint recipes cannot be
 * interchanged. Checkpoint schema 2 stores unscaled group learning rates
 * exactly; schema 1 omitted them and cannot provide exact continuation.
 */
class MuSgdOptimizer final : public optim::OptimizerAdapter,
                             public CheckpointParticipant {
 public:
  MuSgdOptimizer(std::string id, std::vector<optim::SgdParameterGroup> groups,
                 MuSgdOptions options = {});
  ~MuSgdOptimizer() override;
  Tensor step(LossClosure closure = {}) override;
  void zero_grad(bool set_to_none = true) override;
  void synchronize_parameter_placement() override;
  std::vector<optim::OptimizerParameterBinding> parameter_bindings()
      const override;
  std::size_t parameter_count() const noexcept override;
  std::uint64_t completed_steps() const noexcept override;
  /** @brief Number of direction graph launches by this instance; diagnostic.
   * This counter is not checkpoint state and does not count delegated SGD
   * completion. Optimizer calls and parameter/state changes require external
   * serialization, as does destruction while a call is active.
   */
  std::uint64_t direction_graph_replays() const noexcept;
  const std::string& optimizer_id() const noexcept override;
  const std::vector<std::string>& parameter_group_ids() const noexcept override;
  std::vector<double> learning_rates() const override;
  void set_learning_rates(const std::vector<double>& rates) override;
  /** @brief Returns current SGD/Muon momentum in stable group order. */
  std::vector<double> momentums() const;
  /** @brief Updates both MuSGD momentum paths and its delegated SGD state. */
  void set_momentums(const std::vector<double>& momentums);
  std::string participant_id() const override;
  StateManifest describe_state() const override;
  void save_state(StateWriter& writer) const override;
  void load_state(const StateReader& reader, RestorePolicy policy) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace jyppx::liuding::vision::tasks
#endif  // JYPPX_LIUDING_VISION_TASKS_TRAINING_MUSGD_HPP
