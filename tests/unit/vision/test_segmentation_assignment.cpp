// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/training/amp/autocast.hpp>
#include <jyppx/liuding/vision/tasks/task.hpp>

#include <torch/torch.h>

#include <array>
#include <gtest/gtest.h>
#include <memory>

namespace jyppx::liuding::vision::tests {
namespace {
namespace t = tasks;
using I = std::int64_t;

Tensor Bce(const Tensor& logits, const Tensor& labels) {
  return torch::nn::functional::binary_cross_entropy_with_logits(
      logits, labels,
      torch::nn::functional::BinaryCrossEntropyWithLogitsFuncOptions()
          .reduction(torch::kNone));
}

// Compose the existing public primitives independently. In particular, mask
// matching uses the standalone ATen assigner rather than the detection loss's
// private, optionally accelerated assignment. This pins the rich-head behavior
// when the latter is shared, including soft-label normalization and row IDs.
t::TaskLoss SeparateBranch(const Tensor& raw, const Tensor& prototypes,
                           const Tensor& semantic, const t::TaskTargets& target,
                           const t::YoloTaskOptions& options, bool single) {
  auto policy = options.detection;
  if (single) {
    policy.assignment_topk = options.one_to_one_topk;
    policy.assignment_topk2 = 1;
  }
  const I base = 4 * policy.reg_max + policy.num_classes;
  const auto head = raw.slice(1, 0, base).to(torch::kFloat32);
  const auto prediction = t::decode_yolo_detection(head, {64, 64}, policy);
  const auto detection =
      t::yolo_detection_loss(head, target.boxes, {64, 64}, policy);
  const auto assignment =
      t::assign_yolo_targets(prediction, target.boxes, policy);
  const auto positive = assignment.foreground.nonzero();
  const auto norm = assignment.scores.sum().clamp_min(1.);
  const auto proto = single ? prototypes.detach() : prototypes;
  auto mask_loss = prototypes.sum() * 0;
  for (I n = 0; n < positive.size(0); ++n) {
    const I b = positive[n][0].item<I>(), a = positive[n][1].item<I>();
    const I row = assignment.target_indices[b][a].item<I>();
    const auto coefficients =
        raw[b].slice(0, base).select(1, a).to(torch::kFloat32);
    const auto logits =
        coefficients.matmul(proto[b].to(torch::kFloat32).flatten(1))
            .view({16, 16});
    const auto box = target.boxes[row].slice(0, 2).to(torch::kFloat32);
    const auto x = torch::arange(16, logits.options()).view({1, 16});
    const auto y = torch::arange(16, logits.options()).view({16, 1});
    const auto inside = (x >= box[0] * 16 / 64) & (x < box[2] * 16 / 64) &
                        (y >= box[1] * 16 / 64) & (y < box[3] * 16 / 64);
    mask_loss = mask_loss + (Bce(logits, target.masks[row]) * inside).sum() /
                                inside.sum().clamp_min(1).to(torch::kFloat32) *
                                assignment.scores[b][a].sum();
  }
  t::TaskLoss result;
  result.components = {{"box", detection.box},
                       {"classification", detection.classification},
                       {"distribution", detection.distribution},
                       {"mask", mask_loss / norm}};
  if (!single) {
    auto labels = torch::zeros_like(semantic);
    for (I row = 0; row < target.boxes.size(0); ++row) {
      const I b = target.boxes[row][0].item<I>();
      const I c = target.boxes[row][1].item<I>();
      labels[b][c].copy_(torch::maximum(labels[b][c], target.masks[row]));
    }
    result.components["semantic"] =
        Bce(semantic.to(torch::kFloat32), labels).mean();
  }
  auto total = raw.to(torch::kFloat32).sum() * 0;
  total = total + detection.box * policy.box_gain;
  total = total + detection.classification * policy.class_gain;
  total = total + detection.distribution * policy.dfl_gain;
  total = total + result.components.at("mask") * options.mask_gain;
  if (!single)
    total = total + result.components.at("semantic") * options.semantic_gain;
  result.total = total * raw.size(0);
  return result;
}

void CheckSharedSegmentation(const Device& device, torch::ScalarType dtype,
                             bool empty, bool autocast, bool second_order) {
  torch::set_num_threads(1);
  t::YoloTaskOptions options;
  options.task = t::TaskKind::instance_segment;
  options.generation26 = options.end_to_end = true;
  options.one_to_many_initial = .8;
  options.mask_channels = 4;
  options.detection.num_classes = 3;
  options.detection.reg_max = 1;
  options.detection.assignment_minimum_side = 16;
  options.detection.class_weights = {.5, 2., 1.};
  const auto arithmetic = [&](std::vector<I> shape, I factor) {
    I count = 1;
    for (const auto size : shape) count *= size;
    return ((torch::arange(count, torch::kInt64) * factor % 251 - 125)
                .to(torch::kFloat32) /
            64)
        .reshape(shape)
        .to(device, dtype);
  };
  const auto raw = [&](I factor) {
    auto result = arithmetic({3, 11, 84}, factor);
    result.slice(1, 0, 4).abs_().add_(.5);
    // A leaf with a legal noncontiguous anchor/channel layout.
    return result.transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
        .detach()
        .requires_grad_(true);
  };
  std::array<Tensor, 4> inputs{
      raw(37), raw(19), arithmetic({3, 4, 16, 16}, 13).requires_grad_(true),
      arithmetic({3, 3, 16, 16}, 7).requires_grad_(true)};
  std::array<Tensor, 4> copies;
  std::array<Tensor, 4> saved;
  std::array<std::uint32_t, 4> versions;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    copies[i] = inputs[i].detach().clone().requires_grad_(true);
    saved[i] = inputs[i].detach().clone();
    versions[i] = inputs[i]._version();
  }
  auto boxes =
      torch::tensor({1., 2., 10., 8.,  50., 55., 0., 0., 8.,  8.,  30., 30.,
                     1., 1., 20., 20., 46., 48., 0., 2., 31., 31., 34., 35.})
          .reshape({4, 6})
          .to(device);
  auto masks =
      (arithmetic({4, 16, 16}, 3).to(torch::kFloat32) > 0).to(torch::kFloat32);
  if (empty) {
    boxes = boxes.slice(0, 0, 0);
    masks = masks.slice(0, 0, 0);
  }
  const auto saved_boxes = boxes.clone(), saved_masks = masks.clone();
  const t::TaskTargets targets{.boxes = boxes, .masks = masks};
  std::unique_ptr<training::amp::AutocastGuard> guard;
  if (autocast)
    guard = std::make_unique<training::amp::AutocastGuard>(
        device.type(), device.is_cpu() ? torch::kBFloat16 : dtype);
  const auto actual = t::yolo_task_loss(inputs, targets, {64, 64}, options);
  const auto many =
      SeparateBranch(copies[0], copies[2], copies[3], targets, options, false);
  const auto one =
      SeparateBranch(copies[1], copies[2], copies[3], targets, options, true);
  const auto expected = many.total * options.one_to_many_initial +
                        one.total * (1. - options.one_to_many_initial);
  EXPECT_TRUE(torch::allclose(actual.total, expected, 2e-4, 2e-5));
  for (const auto& [name, value] : many.components)
    EXPECT_TRUE(torch::allclose(actual.components.at("one_to_many." + name),
                                value, 2e-4, 2e-5))
        << name;
  for (const auto& [name, value] : one.components)
    EXPECT_TRUE(torch::allclose(actual.components.at("one_to_one." + name),
                                value, 2e-4, 2e-5))
        << name;
  const std::vector<Tensor> left(inputs.begin(), inputs.end()),
      right(copies.begin(), copies.end());
  const auto a =
      torch::autograd::grad({actual.total}, left, {}, true, second_order);
  const auto b =
      torch::autograd::grad({expected}, right, {}, true, second_order);
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_TRUE(torch::allclose(a[i], b[i], 2e-4, 2e-5)) << i;
    EXPECT_TRUE(torch::equal(inputs[i], saved[i]));
    EXPECT_EQ(inputs[i]._version(), versions[i]);
  }
  EXPECT_TRUE(torch::equal(boxes, saved_boxes));
  EXPECT_TRUE(torch::equal(masks, saved_masks));
  if (second_order) {
    // Restrict to the smooth mask/prototype subgraph: CIoU uses detached
    // matching and a piecewise direct-distance loss.
    const auto aa = torch::autograd::grad({a[2].square().sum()}, left, {},
                                          false, false, true);
    const auto bb = torch::autograd::grad({b[2].square().sum()}, right, {},
                                          false, false, true);
    for (std::size_t i = 0; i < aa.size(); ++i) {
      ASSERT_EQ(aa[i].defined(), bb[i].defined());
      if (aa[i].defined())
        EXPECT_TRUE(torch::allclose(aa[i], bb[i], 2e-4, 2e-5)) << i;
    }
  }
  // Reuse must retain ordinary ATen saved-version protection.
  if (!empty && dtype == torch::kFloat32 && !second_order) {
    {
      torch::NoGradGuard no_grad;
      inputs[2].add_(1);
      copies[2].add_(1);
    }
    const auto rejects_mutation = [](const Tensor& loss) {
      try {
        loss.backward();
        return false;
      } catch (const c10::Error&) {
        return true;
      }
    };
    const bool actual_rejects = rejects_mutation(actual.total);
    EXPECT_EQ(actual_rejects, rejects_mutation(expected));
    if (!autocast) EXPECT_TRUE(actual_rejects);
  }
}

TEST(VisionSegmentationAssignment, CpuPreservesSeparateMatchingAndAdjoints) {
  CheckSharedSegmentation(Device(torch::kCPU), torch::kFloat32, false, false,
                          false);
  for (const auto dtype : {torch::kFloat32, torch::kFloat16, torch::kBFloat16})
    for (const bool empty : {false, true})
      CheckSharedSegmentation(Device(torch::kCPU), dtype, empty, true, false);
}

TEST(VisionSegmentationAssignment, CpuPreservesMaskHigherDerivatives) {
  CheckSharedSegmentation(Device(torch::kCPU), torch::kFloat32, false, false,
                          true);
}

TEST(VisionSegmentationAssignment, CudaPreservesSeparateMatchingAndAdjoints) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  for (const auto dtype : {torch::kFloat32, torch::kFloat16, torch::kBFloat16})
    for (const bool empty : {false, true})
      CheckSharedSegmentation(Device(torch::kCUDA, 0), dtype, empty,
                              dtype != torch::kFloat32, false);
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
