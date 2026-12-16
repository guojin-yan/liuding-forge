// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_PRIVATE_UPDATE_PLAN_HPP
#define JYPPX_LIUDING_VISION_TASKS_PRIVATE_UPDATE_PLAN_HPP

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/training/trainer.hpp>

#include <cstdint>
#include <limits>

namespace jyppx::liuding::vision::tasks::detail {
inline std::uint64_t planned_fixed_updates(
    std::uint64_t batches, std::uint64_t accumulation, std::uint64_t epochs,
    training::AccumulationTailPolicy tail) {
  if (!batches || !accumulation || !epochs)
    throw InvalidArgument(
        "Fixed update planning requires positive batch, accumulation, and epoch counts");
  constexpr auto maximum =
      static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)());
  auto per_epoch = batches / accumulation;
  const auto remainder = batches % accumulation;
  std::uint64_t carried = 0;
  switch (tail) {
    case training::AccumulationTailPolicy::flush:
      per_epoch += remainder != 0;
      break;
    case training::AccumulationTailPolicy::drop:
      break;
    case training::AccumulationTailPolicy::carry:
      if (remainder &&
          epochs > (std::numeric_limits<std::uint64_t>::max)() / remainder)
        throw ResourceExhausted("Planned accumulation remainder exceeds uint64");
      carried = epochs * remainder / accumulation;
      break;
    default:
      throw InvalidArgument("Unknown fixed accumulation tail policy");
  }
  if (carried > maximum || per_epoch > (maximum - carried) / epochs)
    throw ResourceExhausted("Planned optimizer update count exceeds int64");
  const auto updates = per_epoch * epochs + carried;
  if (!updates)
    throw InvalidArgument(
        "Accumulation tail policy plans no optimizer updates; increase batches or epochs, reduce accumulate_steps, or choose flush");
  return updates;
}
}  // namespace jyppx::liuding::vision::tasks::detail

#endif  // JYPPX_LIUDING_VISION_TASKS_PRIVATE_UPDATE_PLAN_HPP
