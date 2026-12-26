// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.

#include "../../../src/jyppx/liuding/vision/ops/target_grouping.hpp"
#include "../../../src/jyppx/liuding/vision/tasks/workflow/selection_metrics.hpp"

#include <jyppx/liuding/foundation/error.hpp>
#include <jyppx/liuding/models/dino.hpp>
#include <jyppx/liuding/models/efficientnetv2.hpp>
#include <jyppx/liuding/nn/recompute.hpp>
#include <jyppx/liuding/training/callbacks/early_stopping_callback.hpp>
#include <jyppx/liuding/vision/models/extended/rtdetr.hpp>
#include <jyppx/liuding/vision/ops/assignment.hpp>
#include <jyppx/liuding/vision/ops/boxes.hpp>
#include <jyppx/liuding/vision/ops/deformable.hpp>
#include <jyppx/liuding/vision/ops/roi.hpp>
#include <jyppx/liuding/vision/ops/rotated.hpp>
#include <jyppx/liuding/vision/tasks/advanced_metrics.hpp>
#include <jyppx/liuding/vision/tasks/data/augmentation.hpp>
#include <jyppx/liuding/vision/tasks/data/composition.hpp>
#include <jyppx/liuding/vision/tasks/data/preparation.hpp>
#include <jyppx/liuding/vision/tasks/rtdetr.hpp>
#include <jyppx/liuding/vision/tasks/tracking/metrics.hpp>
#include <jyppx/liuding/vision/tasks/tracking/tracker.hpp>
#include <jyppx/liuding/vision/tasks/training/advanced.hpp>
#include <jyppx/liuding/vision/tasks/training/model_selection.hpp>
#include <jyppx/liuding/vision/tasks/training/strategy.hpp>
#include <jyppx/liuding/vision/tasks/workflow/binding.hpp>
#include <jyppx/liuding/vision/tasks/workflow/search.hpp>
#include <jyppx/liuding/vision/tasks/workflow/suite.hpp>

#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <set>
#include <stop_token>

namespace jyppx::liuding::vision::tests {
namespace {
namespace ops = vision_ops;
namespace t = tasks;
namespace tr = tasks::tracking;
using I = std::int64_t;

class VisionContracts : public ::testing::Test {
 protected:
  void SetUp() override { torch::set_num_threads(1); }
};

TEST_F(VisionContracts, AutomaticSelectionKeepsTaskDirections) {
  const std::pair<t::TaskKind, std::string_view> tasks[]{
      {t::TaskKind::detect, "validation.map"},
      {t::TaskKind::instance_segment, "validation.map"},
      {t::TaskKind::pose, "validation.map"},
      {t::TaskKind::obb, "validation.map"},
      {t::TaskKind::classify, "validation.top1"},
      {t::TaskKind::classify_multilabel, "validation.map"},
      {t::TaskKind::semantic_segment, "validation.miou"},
      {t::TaskKind::depth, "validation.rmse"},
      {t::TaskKind::reid, "validation.rank1"},
      {t::TaskKind::pretrain_simmim, "validation.loss"}};
  t::RecipeSpec recipe;
  for (const auto& [task, metric] : tasks) {
    SCOPED_TRACE(metric);
    recipe.model.task = task;
    recipe.full_validation_metrics = true;
    EXPECT_EQ(t::detail::resolve_selection_direction(recipe).metric, metric);
    EXPECT_EQ(t::detail::resolve_selection_direction(recipe).maximize,
              task != t::TaskKind::depth && task != t::TaskKind::pretrain_simmim);
    recipe.full_validation_metrics = false;
    EXPECT_EQ(t::detail::resolve_selection_direction(recipe).metric,
              "validation.loss");
    EXPECT_FALSE(t::detail::resolve_selection_direction(recipe).maximize);
  }
  for (const auto* metric : {"validation.loss", "validation.rmse",
                             "validation.mae", "validation.absrel"})
    EXPECT_FALSE(t::detail::recommended_selection_maximize(metric));
}

TEST_F(VisionContracts, ReidSearchRejectsPlaceholderObjectiveBeforeExecution) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "reid_resnet50";
  recipe.model.task = t::TaskKind::reid;
  recipe.model.num_classes = 2;
  recipe.extension.training_manifest = "train.json";
  recipe.extension.validation_manifest = "validation.json";
  ASSERT_NO_THROW(t::check_recipe(recipe));
  EXPECT_FALSE(t::detail::selection_metric_available(recipe, "validation.loss"));

  const auto root = std::filesystem::temp_directory_path() /
                    ("liuding-reid-search-" +
                     std::to_string(std::chrono::steady_clock::now()
                                        .time_since_epoch().count()));
  ASSERT_FALSE(std::filesystem::exists(root));
  struct Cleanup {
    std::filesystem::path path;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove_all(path, error);
    }
  } cleanup{root};
  const t::SearchOptions options{
      .space = {{.field = "learning_rate", .lower = .001, .upper = .001}},
      .trials = 1,
      .objective = "validation.loss"};
  auto reject = [&](auto&& action) {
    try {
      action();
      ADD_FAILURE() << "Expected early rejection of the ReID search objective";
    } catch (const InvalidArgument& error) {
      EXPECT_NE(std::string_view(error.what()).find("ReID search objective"),
                std::string_view::npos);
    }
  };
  bool executed = false;
  reject([&] {
    t::search_vision(recipe, options, root / "search",
                     [&](const auto&, const auto&, auto) {
                       executed = true;
                       return t::SearchObservation{};
                     });
  });
  reject([&] {
    t::execute_vision_trial(recipe, root / "trial", options.objective,
                            [&](const auto&) { executed = true; });
  });
  EXPECT_FALSE(executed);
  EXPECT_FALSE(std::filesystem::exists(root));
}

TEST_F(VisionContracts, SelectionAndEarlyStoppingUseTheSameDirection) {
  namespace tc = training::callbacks;
  auto run = [](bool maximize, double min_delta, std::span<const double> losses,
                std::uint64_t expected_best, std::uint64_t expected_stop) {
    t::RecipeSpec recipe;
    recipe.full_validation_metrics = false;
    if (maximize) {
      recipe.selection_metric = "validation.loss";
      recipe.selection_maximize = true;
    }
    const auto direction = t::detail::resolve_selection_direction(recipe);
    ASSERT_EQ(direction.maximize, maximize);
    t::ModelSelectionCallback selection({.monitor = std::string(direction.metric),
                                         .maximize = direction.maximize,
                                         .min_delta = min_delta,
                                         .save_interval_epochs = 0});
    tc::EarlyStoppingCallback stopping({
        .monitor = std::string(direction.metric),
        .patience = 1,
        .min_delta = min_delta,
        .mode = direction.maximize ? tc::EarlyStoppingMode::maximize
                                   : tc::EarlyStoppingMode::minimize});
    for (std::uint64_t epoch = 0; epoch < losses.size(); ++epoch) {
      const training::CallbackEvent event{
          .kind = training::CallbackEventKind::epoch_finished,
          .phase = training::CallbackPhase::training,
          .epoch = epoch,
          .global_step = epoch + 1,
          .metrics = {{"validation.loss", losses[epoch]}}};
      selection.handle(event);
      const auto stop = stopping.handle(event);
      EXPECT_EQ(stop.kind == training::CallbackCommandKind::stop,
                epoch == expected_stop);
    }
    EXPECT_EQ(selection.state().best_epoch, expected_best);
    EXPECT_DOUBLE_EQ(selection.state().best_value, losses[expected_best]);
  };
  const double losses[]{0.40, 0.30, 0.35};
  const double losses_with_tie[]{0.40, 0.30, 0.35, 0.30};
  const double exact_delta[]{0.50, 0.375, 0.375};
  run(false, 0, losses_with_tie, 1, 3);
  run(true, 0, losses, 0, 2);
  run(false, 0.125, exact_delta, 0, 2);
}

TEST_F(VisionContracts,
       DisabledCompositionPreservesDenseTargetsAndChecksLimits) {
  namespace im = data::image;
  im::VisionSample sample;
  sample.image = torch::full({3, 4, 4}, 17, torch::kUInt8);
  sample.width = sample.height = 4;
  sample.mask_target.emplace();
  sample.mask_target->ids = torch::arange(16, torch::kInt64).view({4, 4});
  sample.mask_target->width = sample.mask_target->height = 4;
  const im::SampleRandom random({.dataset_id = "dense/v1",
                                 .sample_id = "sample",
                                 .transform_id = "composition/v1"});
  t::MultiSourceOptions options;
  const auto apply = [&](std::stop_token stop = {}) {
    return t::augment_multisource(sample, 0, {}, options, {}, random, 0, stop);
  };
  for (bool paired : {false, true}) {
    if (paired) sample.paired_target = torch::ones({3, 4, 4}, torch::kUInt8);
    for (bool closed : {false, true}) {
      options.mosaic_probability = closed ? 1 : 0;
      options.close_epochs = closed ? options.total_epochs : 0;
      const auto result = apply();
      EXPECT_EQ(result.image.data_ptr(), sample.image.data_ptr());
      ASSERT_TRUE(result.mask_target);
      EXPECT_TRUE(
          torch::equal(result.mask_target->ids, sample.mask_target->ids));
      if (paired) {
        ASSERT_TRUE(result.paired_target);
        EXPECT_TRUE(torch::equal(*result.paired_target, *sample.paired_target));
      }
    }
  }
  options.close_epochs = 0;
  EXPECT_THROW(apply(),
               InvalidArgument);  // Active mixing rejects dense targets.
  options.mosaic_probability = 0;
  options.max_pixels = 15;
  EXPECT_THROW(apply(), ResourceExhausted);
  options.max_pixels = 16;
  options.total_epochs = 0;
  EXPECT_THROW(apply(), InvalidArgument);
  options.total_epochs = 1;
  std::stop_source stopped;
  stopped.request_stop();
  EXPECT_THROW(apply(stopped.get_token()), Cancelled);
}

// Enumerate every injective row/column selection. This intentionally shares
// neither the Hungarian algorithm nor its padding with the implementation.
double BruteAssignment(const Tensor& costs, std::optional<double> limit) {
  const auto rows = costs.size(0), cols = costs.size(1);
  double best = std::numeric_limits<double>::infinity();
  std::vector<bool> used(cols);
  std::function<void(I, I, double)> visit = [&](I row, I matched, double sum) {
    if (row == rows) {
      if (limit)
        sum += (rows + cols - 2 * matched) * *limit / 2;
      else if (matched != (std::min)(rows, cols))
        return;
      best = (std::min)(best, sum);
      return;
    }
    visit(row + 1, matched, sum);
    for (I col = 0; col < cols; ++col) {
      const auto cost = costs[row][col].item<double>();
      if (used[col] || (limit && cost > *limit)) continue;
      used[col] = true;
      visit(row + 1, matched + 1, sum + cost);
      used[col] = false;
    }
  };
  visit(0, 0, 0);
  return best;
}

TEST_F(VisionContracts, AssignmentMatchesExhaustiveRectangularOptima) {
  for (I rows = 1; rows <= 4; ++rows) {
    for (I cols = 1; cols <= 4; ++cols) {
      for (I seed = 0; seed < 4; ++seed) {
        std::vector<double> values;
        for (I i = 0; i < rows * cols; ++i)
          values.push_back(((i * 13 + seed * 7 + i * i) % 19 - 7) / 8.);
        const auto costs =
            torch::tensor(values, torch::kFloat64).view({rows, cols});
        const auto original = costs.clone();
        for (const auto limit :
             {std::optional<double>{}, std::optional<double>{.5}}) {
          const auto matched =
              ops::linear_assignment(costs, {.cost_limit = limit});
          std::set<I> seen_rows, seen_cols;
          double actual = 0;
          for (I i = 0; i < matched.rows.numel(); ++i) {
            const auto row = matched.rows[i].item<I>();
            const auto col = matched.columns[i].item<I>();
            ASSERT_TRUE(seen_rows.insert(row).second);
            ASSERT_TRUE(seen_cols.insert(col).second);
            const auto cost = costs[row][col].item<double>();
            if (limit) EXPECT_LE(cost, *limit);
            actual += cost;
          }
          if (limit)
            actual += (rows + cols - 2 * matched.rows.numel()) * *limit / 2;
          EXPECT_NEAR(actual, BruteAssignment(costs, limit), 1e-12)
              << "rows=" << rows << " cols=" << cols << " seed=" << seed;
        }
        EXPECT_TRUE(torch::equal(costs, original));
      }
    }
  }
}

TEST_F(VisionContracts, AssignmentEnforcesCancellationAndWorkspaceBudgets) {
  auto costs = torch::zeros({2, 3}, torch::kFloat64);
  EXPECT_THROW(ops::linear_assignment(costs, {.max_pairs = 5}),
               ResourceExhausted);
  EXPECT_THROW(ops::linear_assignment(costs, {.max_work = 1}),
               ResourceExhausted);
  std::stop_source stop;
  stop.request_stop();
  EXPECT_THROW(ops::linear_assignment(costs, {}, stop.get_token()), Cancelled);
  EXPECT_EQ(ops::linear_assignment(torch::empty({0, 3})).rows.numel(), 0);
  costs[0][0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(ops::linear_assignment(costs), InvalidArgument);
}

TEST_F(VisionContracts, NmsUsesContinuousAreaAndStableTies) {
  const auto boxes = torch::tensor({0., 0., 2., 2., 0., 0., 2., 2., 1., 1., 3.,
                                    3., 5., 5., 5., 5.})
                         .view({4, 4});
  const auto keep = ops::nms(boxes, torch::ones({4}), {.iou_threshold = .5});
  EXPECT_TRUE(torch::equal(keep, torch::tensor({0, 2, 3}, torch::kInt64)));
  EXPECT_NEAR(ops::pairwise_box_iou(boxes, boxes)[0][2].item<double>(), 1. / 7,
              1e-7);
  EXPECT_THROW(ops::pairwise_box_iou(boxes, boxes, {.max_pairs = 15}),
               ResourceExhausted);
  auto centers =
      ops::convert_boxes(boxes, ops::BoxFormat::xyxy, ops::BoxFormat::cxcywh);
  EXPECT_TRUE(torch::equal(
      ops::convert_boxes(centers, ops::BoxFormat::cxcywh, ops::BoxFormat::xyxy),
      boxes));
}

TEST_F(VisionContracts, RotatedIntersectionMatchesAnalyticCross) {
  const auto a =
      torch::tensor({0., 0., 4., 2., 0.}, torch::kFloat64).view({1, 5});
  const auto b =
      torch::tensor({0., 0., 4., 2., std::acos(-1.) / 2}, torch::kFloat64)
          .view({1, 5});
  EXPECT_NEAR(ops::pairwise_rotated_iou(a, b).item<double>(), 1. / 3, 1e-12);
  EXPECT_NEAR(ops::pairwise_rotated_iou(a, a).item<double>(), 1., 1e-12);
}

TEST_F(VisionContracts, DeformableSamplingHasAnalyticValueAndGradients) {
  auto value = torch::tensor({1., 2., 3., 4.}, torch::kFloat64)
                   .view({1, 4, 1, 1})
                   .requires_grad_(true);
  auto locations =
      torch::full({1, 1, 1, 1, 1, 2}, .5, torch::kFloat64).requires_grad_(true);
  auto weights =
      torch::ones({1, 1, 1, 1, 1}, torch::kFloat64).requires_grad_(true);
  const std::array<std::array<I, 2>, 1> shapes{{{2, 2}}};
  auto result =
      ops::multiscale_deformable_attention(value, shapes, locations, weights);
  EXPECT_DOUBLE_EQ(result.item<double>(), 2.5);
  result.sum().backward();
  EXPECT_TRUE(
      torch::allclose(value.grad(), torch::full_like(value, .25), 0, 1e-12));
  EXPECT_TRUE(torch::allclose(locations.grad().reshape({2}),
                              torch::tensor({2., 4.}, torch::kFloat64), 0,
                              1e-12));
  EXPECT_DOUBLE_EQ(weights.grad().item<double>(), 2.5);
  EXPECT_THROW(ops::multiscale_deformable_attention(value, shapes, locations,
                                                    weights, 1),
               ResourceExhausted);
}

void CheckMultiscaleSampling(const Device& device) {
  // Independent scalar bilinear oracle with different planes per batch,
  // scale, head and channel. All coordinates stay inside the pixel centers.
  const std::array<std::array<I, 2>, 3> shapes{{{2, 3}, {3, 2}, {4, 4}}};
  auto value = torch::empty({2, 28, 2, 3}, torch::kFloat64);
  auto locations = torch::empty({2, 3, 2, 3, 2, 2}, torch::kFloat64);
  auto weights = torch::empty({2, 3, 2, 3, 2}, torch::kFloat64);
  auto expected = torch::zeros({2, 3, 6}, torch::kFloat64);
  auto upstream = torch::empty_like(expected);
  auto dv = torch::zeros_like(value), dl = torch::zeros_like(locations),
       dw = torch::zeros_like(weights);
  auto v = value.accessor<double, 4>(), ev = dv.accessor<double, 4>();
  auto l = locations.accessor<double, 6>(), el = dl.accessor<double, 6>();
  auto w = weights.accessor<double, 5>(), ew = dw.accessor<double, 5>();
  auto e = expected.accessor<double, 3>(), u = upstream.accessor<double, 3>();
  for (I b = 0; b < 2; ++b) {
    I offset = 0;
    for (I level = 0; level < 3; ++level) {
      const auto [height, width] = shapes[level];
      for (I y = 0; y < height; ++y)
        for (I x = 0; x < width; ++x)
          for (I head = 0; head < 2; ++head)
            for (I channel = 0; channel < 3; ++channel)
              v[b][offset + y * width + x][head][channel] =
                  31 * b + 11 * level + 5 * head + channel + 3 * x + 2 * y;
      for (I q = 0; q < 3; ++q)
        for (I head = 0; head < 2; ++head)
          for (I p = 0; p < 2; ++p) {
            const auto nx = .375 + .125 * ((q + p) % 3),
                       ny = .4375 + .125 * ((q + head + p) % 2);
            const auto px = nx * width - .5, py = ny * height - .5;
            const auto x = static_cast<I>(std::floor(px)),
                       y = static_cast<I>(std::floor(py));
            const auto dx = px - x, dy = py - y;
            const auto factor = .25 + .125 * (b + q + head + level + p);
            l[b][q][head][level][p][0] = nx;
            l[b][q][head][level][p][1] = ny;
            w[b][q][head][level][p] = factor;
            for (I c = 0; c < 3; ++c) {
              const auto adjoint = .125 * (1 + b + q + head + c);
              u[b][q][head * 3 + c] = adjoint;
              const auto sampled =
                  31 * b + 11 * level + 5 * head + c + 3 * px + 2 * py;
              e[b][q][head * 3 + c] += sampled * factor;
              ew[b][q][head][level][p] += sampled * adjoint;
              el[b][q][head][level][p][0] += 3 * width * factor * adjoint;
              el[b][q][head][level][p][1] += 2 * height * factor * adjoint;
              for (I j = 0; j < 2; ++j)
                for (I i = 0; i < 2; ++i)
                  ev[b][offset + (y + j) * width + x + i][head][c] +=
                      (i ? dx : 1 - dx) * (j ? dy : 1 - dy) * factor * adjoint;
            }
          }
      offset += height * width;
    }
  }
  const auto strided = [&](const Tensor& x) {
    return x.to(device)
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
        .detach()
        .requires_grad_(true);
  };
  auto a = strided(value), b = strided(locations), c = strided(weights);
  ASSERT_FALSE(a.is_contiguous());
  ASSERT_FALSE(b.is_contiguous());
  ASSERT_FALSE(c.is_contiguous());
  auto result = ops::multiscale_deformable_attention(a, shapes, b, c);
  EXPECT_TRUE(torch::allclose(result.cpu(), expected, 0, 1e-10));
  (result * upstream.to(device)).sum().backward();
  EXPECT_TRUE(torch::allclose(a.grad().cpu(), dv, 0, 1e-10));
  EXPECT_TRUE(torch::allclose(b.grad().cpu(), dl, 0, 1e-10));
  EXPECT_TRUE(torch::allclose(c.grad().cpu(), dw, 0, 1e-10));
  EXPECT_TRUE(torch::equal(a.detach().cpu(), value));
  EXPECT_TRUE(torch::equal(b.detach().cpu(), locations));
  EXPECT_TRUE(torch::equal(c.detach().cpu(), weights));
}

TEST_F(VisionContracts, MultiscaleSamplingPreservesAllPlaneAdjointsCpu) {
  CheckMultiscaleSampling(Device(torch::kCPU));
}

TEST_F(VisionContracts, MultiscaleSamplingPreservesAllPlaneAdjointsCuda) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckMultiscaleSampling(Device(torch::kCUDA, 0));
}

TEST_F(VisionContracts, RoiOperatorsMatchPlaneAndDiscreteMaxima) {
  auto feature = torch::arange(16, torch::kFloat64)
                     .view({1, 1, 4, 4})
                     .requires_grad_(true);
  const auto rois =
      torch::tensor({0., 0., 0., 3., 3.}, torch::kFloat64).view({1, 5});
  auto aligned = ops::roi_align(feature, rois, {.output_size = {1, 1}});
  EXPECT_NEAR(aligned.item<double>(), 7.5, 1e-12);
  aligned.sum().backward();
  EXPECT_NEAR(feature.grad().sum().item<double>(), 1., 1e-12);
  const auto pooled = ops::roi_pool(feature.detach(), rois, {2, 2});
  EXPECT_TRUE(torch::equal(pooled.reshape({4}),
                           torch::tensor({5., 7., 13., 15.}, torch::kFloat64)));
}

void CheckRoiSampling(const Device& device) {
  const auto host_rois = torch::tensor({{2., -1.8, -.6, 8.3, 6.1},
                                        {0., .2, .3, 5.7, 4.2},
                                        {2., 1.1, 2.2, 1.1, 2.2},
                                        {1., 6.1, 4.3, 9.1, 7.2},
                                        {0., -4., -3., -1.5, -.2}},
                                       torch::kFloat64);
  const auto rois = host_rois.to(device).requires_grad_(true);
  const auto source =
      torch::arange(3 * 2 * 5 * 14, torch::kFloat64).view({3, 2, 5, 14});
  for (const bool aligned : {false, true})
    for (const I ratio : {I{1}, I{2}, I{3}}) {
      auto input =
          source.to(device).slice(3, 0, 14, 2).detach().requires_grad_(true);
      auto upstream = torch::linspace(-.7, .9, 5 * 2 * 2 * 3, torch::kFloat64)
                          .view({5, 2, 2, 3});
      auto expected = torch::zeros_like(upstream);
      auto gradient = torch::zeros({3, 2, 5, 7}, torch::kFloat64);
      const auto host_features = source.slice(3, 0, 14, 2);
      const auto values = host_features.accessor<double, 4>();
      const auto boxes = host_rois.accessor<double, 2>();
      auto result = expected.accessor<double, 4>();
      auto grad = gradient.accessor<double, 4>();
      const auto adjoint = upstream.accessor<double, 4>();
      for (I n = 0; n < 5; ++n) {
        const auto batch = static_cast<I>(boxes[n][0]);
        const double offset = aligned ? .5 : 0.;
        const double x1 = boxes[n][1] * .75 - offset;
        const double y1 = boxes[n][2] * .75 - offset;
        const double width =
            (std::max)(boxes[n][3] * .75 - offset - x1, aligned ? 0. : 1.);
        const double height =
            (std::max)(boxes[n][4] * .75 - offset - y1, aligned ? 0. : 1.);
        for (I c = 0; c < 2; ++c)
          for (I h = 0; h < 2; ++h)
            for (I w = 0; w < 3; ++w)
              for (I sy = 0; sy < ratio; ++sy)
                for (I sx = 0; sx < ratio; ++sx) {
                  double x = x1 + (w * ratio + sx + .5) * width / (3 * ratio);
                  double y = y1 + (h * ratio + sy + .5) * height / (2 * ratio);
                  if (x < -1 || x > 7 || y < -1 || y > 5) continue;
                  x = std::clamp(x, 0., 6.);
                  y = std::clamp(y, 0., 4.);
                  const I lo_x = static_cast<I>(x), lo_y = static_cast<I>(y);
                  const I hi_x = (std::min)(lo_x + 1, I{6});
                  const I hi_y = (std::min)(lo_y + 1, I{4});
                  for (I dy = 0; dy < 2; ++dy)
                    for (I dx = 0; dx < 2; ++dx) {
                      const auto yy = dy ? hi_y : lo_y;
                      const auto xx = dx ? hi_x : lo_x;
                      const double weight = (dy ? y - lo_y : 1 - (y - lo_y)) *
                                            (dx ? x - lo_x : 1 - (x - lo_x)) /
                                            (ratio * ratio);
                      result[n][c][h][w] += values[batch][c][yy][xx] * weight;
                      grad[batch][c][yy][xx] += adjoint[n][c][h][w] * weight;
                    }
                }
      }
      const auto output = ops::roi_align(input, rois,
                                         {.output_size = {2, 3},
                                          .spatial_scale = .75,
                                          .sampling_ratio = ratio,
                                          .aligned = aligned});
      EXPECT_TRUE(torch::allclose(output.cpu(), expected, 0, 1e-10));
      (output * upstream.to(device)).sum().backward();
      EXPECT_TRUE(torch::allclose(input.grad().cpu(), gradient, 0, 1e-10));
      EXPECT_FALSE(rois.grad().defined());
    }
  auto input = source.to(device).detach().requires_grad_(true);
  auto empty = ops::roi_align(input, rois.narrow(0, 0, 0));
  EXPECT_EQ(empty.numel(), 0);
  empty.sum().backward();
  EXPECT_TRUE(torch::equal(input.grad(), torch::zeros_like(input)));
  EXPECT_THROW(ops::roi_align(input, rois, {.max_rois = 4}), ResourceExhausted);
  EXPECT_THROW(ops::roi_align(input, rois, {.max_output_elements = 8}),
               ResourceExhausted);
  auto invalid = torch::tensor({1e300, 0., 0., 1., 1.}, torch::kFloat64)
                     .view({1, 5})
                     .to(device);
  EXPECT_THROW(ops::roi_align(input, invalid), InvalidArgument);
}

TEST_F(VisionContracts, RoiPackedSamplingMatchesScalarOracleCpu) {
  CheckRoiSampling(Device(torch::kCPU));
}

TEST_F(VisionContracts, RoiPackedSamplingMatchesScalarOracleGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckRoiSampling(Device(torch::kCUDA, 0));
}

TEST_F(VisionContracts, BoxCoderRoundTripsNonUnitWeights) {
  const auto anchors =
      torch::tensor({1., 2., 6., 10., 0., 1., 2., 3.}).view({2, 4});
  const auto targets =
      torch::tensor({2., 4., 10., 13., 1., 0., 5., 7.}).view({2, 4});
  const std::array<double, 4> weights{10, 10, 5, 5};
  const auto encoded = ops::encode_box_deltas(anchors, targets, weights);
  EXPECT_TRUE(torch::allclose(ops::decode_box_deltas(anchors, encoded, weights),
                              targets, 1e-6, 1e-6));
}

TEST_F(VisionContracts, MultilabelUnknownsHaveNoLossOrGradient) {
  auto logits = torch::tensor({0., 0., 100.}).view({1, 3}).requires_grad_(true);
  const auto labels = torch::tensor({1., 0., 1.}).view({1, 3});
  const auto known =
      torch::tensor({true, true, false}, torch::kBool).view({1, 3});
  auto loss = t::multilabel_loss(logits, labels, known);
  EXPECT_NEAR(loss.item<double>(), std::log(2.), 1e-7);
  loss.backward();
  EXPECT_TRUE(
      torch::equal(logits.grad().reshape({3}), torch::tensor({-.25, .25, 0.})));
  EXPECT_THROW(t::multilabel_loss(logits, labels, torch::zeros_like(known)),
               InvalidArgument);
}

TEST_F(VisionContracts, AsymmetricZeroFocusingReducesToBce) {
  const auto logits = torch::tensor({-2., 1., .5, 3.}).view({2, 2});
  const auto labels = torch::tensor({1., 0., 0., 1.}).view({2, 2});
  const auto known = torch::ones({2, 2}, torch::kBool);
  EXPECT_NEAR(t::multilabel_loss(logits, labels, known).item<double>(),
              t::multilabel_loss(
                  logits, labels, known,
                  {.asymmetric = true, .gamma_negative = 0, .negative_clip = 0})
                  .item<double>(),
              1e-6);
}

TEST_F(VisionContracts, DistillationDetachesTeacherAndUsesTemperatureSquared) {
  auto student = torch::zeros({1, 2}).requires_grad_(true);
  auto teacher =
      torch::tensor({0., std::log(3.) * 2}).view({1, 2}).requires_grad_(true);
  auto loss = t::logits_distillation_loss(student, teacher, 2.);
  const auto expected = 4 * (.25 * std::log(.5) + .75 * std::log(1.5));
  EXPECT_NEAR(loss.item<double>(), expected, 1e-6);
  loss.backward();
  EXPECT_TRUE(torch::allclose(
      student.grad(), torch::tensor({.5, -.5}).view({1, 2}), 1e-6, 1e-6));
  EXPECT_FALSE(teacher.grad().defined());
}

TEST_F(VisionContracts, SemanticIgnorePixelsHaveZeroGradient) {
  auto logits = torch::zeros({1, 2, 1, 2}).requires_grad_(true);
  const auto labels = torch::tensor({0, 255}, torch::kInt64).view({1, 1, 2});
  auto loss = t::semantic_segmentation_loss(logits, labels);
  EXPECT_NEAR(loss.item<double>(), std::log(2.), 1e-7);
  loss.backward();
  EXPECT_DOUBLE_EQ(logits.grad().select(3, 1).abs().sum().item<double>(), 0);
  EXPECT_THROW(
      t::semantic_segmentation_loss(logits, torch::full_like(labels, 255)),
      InvalidArgument);
}

TEST_F(VisionContracts, DepthMasksExcludeNanBeforeArithmetic) {
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  auto prediction =
      torch::tensor({2.f, nan}).view({1, 1, 1, 2}).requires_grad_(true);
  const auto target = torch::tensor({1.f, nan}).view({1, 1, 1, 2});
  const auto valid =
      torch::tensor({true, false}, torch::kBool).view({1, 1, 1, 2});
  auto loss = t::depth_loss(prediction, target, valid);
  EXPECT_NEAR(loss.item<double>(), std::log(2.), 1e-7);
  loss.backward();
  EXPECT_TRUE(torch::isfinite(prediction.grad()).all().item<bool>());
  EXPECT_DOUBLE_EQ(prediction.grad()[0][0][0][0].item<double>(), .5);
  EXPECT_DOUBLE_EQ(prediction.grad()[0][0][0][1].item<double>(), 0);
}

TEST_F(VisionContracts, RelativeDepthRemovesScaleAndShift) {
  const auto prediction = torch::tensor({1., 2., 3.}).view({1, 1, 1, 3});
  const auto target = torch::tensor({5., 7., 9.}).view({1, 1, 1, 3});
  EXPECT_NEAR(
      t::depth_loss(prediction, target, torch::ones_like(target, torch::kBool),
                    {.scale_shift_invariant = true})
          .item<double>(),
      0., 1e-6);
}

TEST_F(VisionContracts, SimmimMaskPreservesBlockCountAndReplay) {
  const auto mask = t::simmim_mask({64, 64}, 4, 32, .5, 17);
  EXPECT_EQ(mask.sum().item<I>(), 128);
  EXPECT_TRUE(torch::equal(mask, t::simmim_mask({64, 64}, 4, 32, .5, 17)));
  for (I y = 0; y < 16; y += 8)
    for (I x = 0; x < 16; x += 8) {
      const auto block = mask.slice(0, y, y + 8).slice(1, x, x + 8);
      EXPECT_TRUE(block.eq(block[0][0]).all().item<bool>());
    }
  EXPECT_THROW(t::simmim_mask({63, 64}, 4, 32, .5, 17), InvalidArgument);
}

TEST_F(VisionContracts, SimmimReconstructionOnlySupervisesMaskedPixels) {
  auto reconstructed = torch::tensor({1., 100., 3., 100.})
                           .view({1, 1, 2, 2})
                           .requires_grad_(true);
  const auto target = torch::zeros_like(reconstructed);
  const auto mask =
      torch::tensor({true, false, true, false}, torch::kBool).view({1, 2, 2});
  auto loss = t::simmim_reconstruction_loss(reconstructed, target, mask, 1);
  EXPECT_DOUBLE_EQ(loss.item<double>(), 2.);
  loss.backward();
  EXPECT_TRUE(torch::equal(reconstructed.grad().reshape({4}),
                           torch::tensor({.5, 0., .5, 0.})));
}

TEST_F(VisionContracts, MultilabelApGroupsTiesAndIgnoresUnknowns) {
  const auto scores = torch::tensor({.5, .9, .5, .8, .1, .99}).view({3, 2});
  const auto labels = torch::tensor({1., 0., 0., 1., 1., 1.}).view({3, 2});
  const auto known =
      torch::tensor({true, true, true, true, true, false}, torch::kBool)
          .view({3, 2});
  const auto result = t::multilabel_metrics(scores, labels, known);
  // Class 0 AP = .5/2 + (2/3)/2 = 7/12; class 1 AP = 1/2.
  EXPECT_NEAR(result.at("map"), 13. / 24, 1e-12);
  EXPECT_NEAR(result.at("micro_f1"), 4. / 7, 1e-12);
  EXPECT_NEAR(result.at("macro_f1"), 7. / 12, 1e-12);
  EXPECT_THROW(t::calibrate_multilabel_thresholds(scores, labels, known, ""),
               InvalidArgument);
}

TEST_F(VisionContracts, RetrievalExcludesSelfAndSameCameraPositives) {
  const auto features =
      torch::tensor({1., 0., 1., 0., 0., 1., 0., 1.}).view({4, 2});
  const auto ids = torch::tensor({0, 0, 1, 1}, torch::kInt64);
  const auto result =
      t::reid_retrieval_metrics(features, ids, {"a", "b", "a", "b"});
  EXPECT_DOUBLE_EQ(result.at("map"), 1.);
  EXPECT_DOUBLE_EQ(result.at("rank1"), 1.);
  EXPECT_DOUBLE_EQ(result.at("queries"), 4.);
  EXPECT_THROW(t::reid_retrieval_metrics(features, ids, {"a", "a", "a", "a"}),
               InvalidArgument);
}

t::ImageResult Detection(double score = .9) {
  t::ImageResult result;
  result.boxes = torch::tensor({0., 0., 20., 20.}).view({1, 4});
  result.scores = torch::tensor({score}, torch::kFloat32);
  result.classes = torch::zeros({1}, torch::kInt64);
  return result;
}

TEST_F(VisionContracts, ByteTrackRetainsIdentityThroughLowConfidenceAndResume) {
  tr::Tracker tracker;
  tracker.reset("sequence");
  const auto first = tracker.step(Detection(), 0);
  ASSERT_EQ(first.size(), 1);
  const auto low = tracker.step(Detection(.2), 1);
  ASSERT_EQ(low.size(), 1);
  EXPECT_EQ(low.front().track_id, first.front().track_id);
  const auto snapshot = tracker.snapshot();
  tr::Tracker restored;
  restored.restore(snapshot);
  const auto a = tracker.step(Detection(), 2),
             b = restored.step(Detection(), 2);
  ASSERT_EQ(a.size(), 1);
  ASSERT_EQ(b.size(), 1);
  EXPECT_EQ(a.front().track_id, b.front().track_id);
  EXPECT_EQ(tracker.snapshot(), restored.snapshot());
}

TEST_F(VisionContracts, TrackerFailedFrameAndRestoreAreTransactional) {
  tr::Tracker tracker;
  tracker.reset("sequence");
  tracker.step(Detection(), 0);
  const auto before = tracker.snapshot();
  EXPECT_THROW(tracker.step(Detection(), 0), InvalidArgument);
  EXPECT_THROW(tracker.step(Detection(1.1), 1), InvalidArgument);
  EXPECT_EQ(tracker.snapshot(), before);
  tr::Tracker other({.track_buffer = 1});
  other.reset("other");
  const auto other_before = other.snapshot();
  EXPECT_THROW(other.restore(before), CompatibilityError);
  EXPECT_EQ(other.snapshot(), other_before);
}

TEST_F(VisionContracts, TrackingMetricsMeasureIdentitySwitch) {
  tr::TrackResult gt{.track_id = 1, .box = {0, 0, 10, 10}, .confidence = 1};
  auto p1 = gt, p2 = gt;
  p1.track_id = 10;
  p2.track_id = 20;
  const std::array<tr::TrackingFrame, 2> frames{
      {{0, {gt}, {p1}}, {1, {gt}, {p2}}}};
  const auto metrics = tr::evaluate_tracking(frames);
  EXPECT_DOUBLE_EQ(metrics.at("mota"), .5);
  EXPECT_DOUBLE_EQ(metrics.at("idf1"), .5);
  EXPECT_DOUBLE_EQ(metrics.at("id_switches"), 1.);
  EXPECT_NEAR(metrics.at("hota"), std::sqrt(.5), 1e-12);
}

TEST_F(VisionContracts, RecomputePreservesDropoutGradientsAndCallerRng) {
  torch::manual_seed(29);
  auto region = std::make_shared<torch::nn::SequentialImpl>();
  region->push_back(torch::nn::Linear(4, 5));
  region->push_back(torch::nn::Dropout(.4));
  region->push_back(torch::nn::Linear(5, 2));
  const auto x = torch::randn({3, 4});
  torch::manual_seed(73);
  auto expected = region->forward(x);
  expected.square().mean().backward();
  std::vector<Tensor> gradients;
  for (auto& parameter : region->parameters()) {
    gradients.push_back(parameter.grad().clone());
    parameter.mutable_grad() = Tensor{};
  }
  const auto next = torch::randn({4});
  torch::manual_seed(73);
  auto actual =
      nn::recompute(x, region, [](torch::nn::Module& m, const Tensor& input) {
        return dynamic_cast<torch::nn::SequentialImpl&>(m).forward(input);
      });
  actual.square().mean().backward();
  EXPECT_TRUE(torch::equal(expected, actual));
  EXPECT_TRUE(torch::equal(next, torch::randn({4})));
  std::size_t index = 0;
  for (const auto& parameter : region->parameters())
    EXPECT_TRUE(
        torch::allclose(parameter.grad(), gradients[index++], 1e-5, 1e-6));
}

TEST_F(VisionContracts, WarmupCosineUsesSuccessfulUpdateBoundaries) {
  const t::WarmupCosineOptions options{.total_updates = 10,
                                       .warmup_updates = 2,
                                       .warmup_start_factor = .1,
                                       .final_factor = .01};
  EXPECT_DOUBLE_EQ(t::warmup_cosine_factor(options, 0), .1);
  EXPECT_DOUBLE_EQ(t::warmup_cosine_factor(options, 1), .55);
  EXPECT_DOUBLE_EQ(t::warmup_cosine_factor(options, 2), 1.);
  EXPECT_NEAR(t::warmup_cosine_factor(options, 6), .505, 1e-12);
  EXPECT_DOUBLE_EQ(t::warmup_cosine_factor(options, 10), .01);
  EXPECT_DOUBLE_EQ(t::warmup_cosine_factor(options, 100), .01);
}

data::image::VisionSample ColorBars() {
  data::image::VisionSample sample;
  sample.width = 3;
  sample.height = 1;
  sample.image_path = "color-bars";
  sample.image = torch::tensor({255, 0, 0, 0, 255, 0, 0, 0, 255}, torch::kUInt8)
                     .view({3, 1, 3});
  return sample;
}

data::image::SampleRandom PhotoRandom(const t::PhotometricOptions& options,
                                      std::uint64_t epoch = 0) {
  return data::image::SampleRandom(
      {.dataset_id = "fixture",
       .sample_id = "color-bars",
       .transform_id = t::photometric_identity(options),
       .seed = 31,
       .epoch = epoch});
}

TEST_F(VisionContracts, PhotometricGrayscaleMatchesBt601AndPreservesSource) {
  const auto sample = ColorBars();
  const auto before = sample.image.clone();
  const t::PhotometricOptions options{.grayscale_probability = 1};
  const auto result =
      t::augment_photometric(sample, options, PhotoRandom(options));
  const auto expected = torch::tensor({76, 150, 29}, torch::kUInt8)
                            .view({1, 1, 3})
                            .expand({3, 1, 3});
  EXPECT_TRUE(torch::equal(result.image, expected));
  EXPECT_TRUE(torch::equal(sample.image, before));
}

TEST_F(VisionContracts,
       YoloBgrAugmentationReversesChannelsAndEvaluationDisablesIt) {
  namespace im = data::image;
  auto sample = ColorBars();
  sample.pixels = {.layout = im::ImageLayout::chw,
                   .color = im::PixelColorModel::rgb};
  t::YoloDataOptions options;
  options.num_classes = 1;
  options.allow_unannotated_negatives = true;
  options.size_divisor = 1;
  options.letterbox.canvas = {3, 1};
  options.augmentation.dataset_id = "fixture";
  options.augmentation.bgr_probability = 1;
  const std::array samples{sample};
  const std::array keys{im::ImageBatchKey{.id = "color-bars"}};
  const auto batch = t::prepare_yolo_batch(samples, keys, options);
  const auto expected =
      torch::tensor({0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f, 0.f, 0.f})
          .view({1, 3, 1, 3});
  EXPECT_TRUE(torch::equal(batch.images, expected));
  EXPECT_DOUBLE_EQ(
      t::yolo_evaluation_options(options).augmentation.bgr_probability, 0);
}

TEST_F(VisionContracts, PhotometricReplayDoesNotConsumeGlobalTorchRng) {
  const auto sample = ColorBars();
  const t::PhotometricOptions options{
      .hue_shift = .2, .saturation_gain = .4, .value_gain = .4};
  torch::manual_seed(37);
  const auto expected_rng = torch::randn({8});
  torch::manual_seed(37);
  const auto a = t::augment_photometric(sample, options, PhotoRandom(options));
  const auto b = t::augment_photometric(sample, options, PhotoRandom(options));
  EXPECT_TRUE(torch::equal(a.image, b.image));
  EXPECT_TRUE(torch::equal(expected_rng, torch::randn({8})));
  EXPECT_NE(PhotoRandom(options).identity(),
            PhotoRandom(options, 1).identity());
}

TEST_F(VisionContracts, PhotometricEnforcesCancellationAndWorkLimits) {
  const auto sample = ColorBars();
  t::PhotometricOptions options{.blur_probability = 1};
  std::stop_source stop;
  stop.request_stop();
  EXPECT_THROW(t::augment_photometric(sample, options, PhotoRandom(options),
                                      stop.get_token()),
               Cancelled);
  options.max_filter_operations = 1;
  EXPECT_THROW(t::augment_photometric(sample, options, PhotoRandom(options)),
               ResourceExhausted);
}

TEST_F(VisionContracts, CatalogResolvesEveryEntryWithoutImplicitAliases) {
  std::set<std::string> names;
  for (const auto& entry : t::vision_catalog()) {
    const auto identity = entry.architecture + "/" +
                          std::string(t::task_name(entry.task)) + "/" +
                          entry.variant;
    ASSERT_TRUE(names.insert(identity).second) << identity;
    t::ModelSpec spec;
    spec.architecture = entry.architecture;
    spec.task = entry.task;
    spec.variant = entry.variant;
    EXPECT_EQ(t::describe_binding(spec).revision, entry.revision);
    EXPECT_FALSE(entry.revision.empty());
    EXPECT_EQ(t::parse_task(t::task_name(entry.task)), entry.task);
    EXPECT_FALSE(entry.architecture.starts_with("yolov6"));
    EXPECT_FALSE(entry.architecture.starts_with("yolov7"));
    EXPECT_FALSE(entry.architecture.starts_with("yolov9"));
    EXPECT_FALSE(entry.architecture.starts_with("yolov10"));
  }
  EXPECT_GE(names.size(), 200);
}

TEST_F(VisionContracts, SelectionMetricsFollowTaskAndDepthAlignment) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.extension.training_manifest = "__fixture__";
  recipe.extension.validation_manifest = "__validation__";
  recipe.full_validation_metrics = true;
  const std::vector<std::pair<t::TaskKind, std::vector<std::string>>> cases{
      {t::TaskKind::classify, {"validation.top1", "validation.top5"}},
      {t::TaskKind::classify_multilabel,
       {"validation.map", "validation.micro_f1", "validation.macro_f1"}},
      {t::TaskKind::detect, {"validation.map", "validation.ap50"}},
      {t::TaskKind::semantic_segment,
       {"validation.miou", "validation.pixel_accuracy"}},
      {t::TaskKind::depth,
       {"validation.rmse", "validation.mae", "validation.absrel",
        "validation.delta1"}},
      {t::TaskKind::reid, {"validation.rank1", "validation.map"}},
      {t::TaskKind::pretrain_simmim, {"validation.loss"}}};
  for (const auto& [task, metrics] : cases) {
    recipe.model.task = task;
    for (const auto& metric : metrics) {
      recipe.selection_metric = metric;
      EXPECT_NO_THROW(t::check_recipe(recipe)) << metric;
    }
    if (task != t::TaskKind::reid) {
      recipe.full_validation_metrics = false;
      recipe.selection_metric = "validation.loss";
      EXPECT_NO_THROW(t::check_recipe(recipe));
      recipe.full_validation_metrics = true;
    }
    recipe.selection_metric = "validation.unknown";
    EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  }
  recipe.model.task = t::TaskKind::semantic_segment;
  recipe.selection_metric = "validation.top1";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.model.task = t::TaskKind::depth;
  recipe.extension.relative_inverse_depth = true;
  recipe.selection_metric = "validation.absrel";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.selection_metric = "validation.rmse";
  EXPECT_NO_THROW(t::check_recipe(recipe));
  recipe.full_validation_metrics = false;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

void CheckTargetGrouping(const Device& device) {
  const auto inf = std::numeric_limits<double>::infinity();
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  for (const std::vector<double>& ids :
       {std::vector<double>{0, 0, 2, 2, 3}, std::vector<double>{3, 2, 0, 3, 2},
        std::vector<double>{-1, 2, .5, 0, inf, 2, nan, 4, 3},
        std::vector<double>{-1, .5, inf, nan, 4}, std::vector<double>{}}) {
    const auto count = static_cast<I>(ids.size());
    auto source = torch::arange(count * 12, torch::kFloat64).view({count, 12});
    if (count) source.select(1, 0).copy_(torch::tensor(ids, torch::kFloat64));
    auto input =
        source.to(device).slice(1, 0, 12, 2).detach().requires_grad_(true);
    auto expected_input = input.detach().clone().requires_grad_(true);
    auto grouped = vision::detail::group_targets_by_image(input, 4);
    ASSERT_EQ(grouped.size(), 4U);
    // Independent old equality selections, with nonuniform image/row/column
    // adjoints to detect any changed within-image order or lost target
    // gradient.
    Tensor actual, expected;
    for (I b = 0; b < 4; ++b) {
      auto reference = expected_input.index({expected_input.select(1, 0) == b});
      EXPECT_TRUE(torch::equal(grouped[b], reference));
      auto weights =
          (torch::arange(reference.numel(), reference.options()) + 1 + b * 13)
              .view_as(reference);
      auto a = (grouped[b].square() * weights).sum();
      auto e = (reference.square() * weights).sum();
      actual = actual.defined() ? actual + a : a;
      expected = expected.defined() ? expected + e : e;
    }
    EXPECT_TRUE(torch::equal(actual, expected));
    actual.backward();
    expected.backward();
    ASSERT_TRUE(input.grad().defined());
    EXPECT_TRUE(torch::equal(input.grad(), expected_input.grad()));
  }
  for (I batch : {I{1}, I{32}, I{33}}) {
    auto targets =
        torch::tensor({{0., 0., 2., 3., 4., 5.},
                       {static_cast<double>(batch - 1), 1., 2., 3., 4., 5.}},
                      torch::kFloat64)
            .to(device);
    auto groups = vision::detail::group_targets_by_image(targets, batch);
    ASSERT_EQ(groups.size(), static_cast<std::size_t>(batch));
    for (I b = 0; b < batch; ++b)
      EXPECT_TRUE(
          torch::equal(groups[b], targets.index({targets.select(1, 0) == b})));
  }
}

TEST_F(VisionContracts, TargetGroupingPreservesRowOrderAndFullGradientCpu) {
  CheckTargetGrouping(Device(torch::kCPU));
}

TEST_F(VisionContracts, TargetGroupingPreservesRowOrderAndFullGradientGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckTargetGrouping(Device(torch::kCUDA, 0));
}

TEST_F(VisionContracts,
       RtDetrPaddingNegativesAreExplicitAndHaveExpectedGradient) {
  auto main = torch::zeros({1, 1, 1, 1}, torch::requires_grad());
  auto dn = torch::zeros({1, 1, 2, 1}, torch::requires_grad());
  auto box = torch::tensor({.5f, .5f, .25f, .25f}).view({1, 1, 1, 4});
  std::vector<Tensor> raw{main,
                          box,
                          main[0],
                          box[0],
                          dn,
                          box.expand({1, 1, 2, 4}),
                          torch::tensor({0, -1}, torch::kInt64).view({1, 2}),
                          torch::tensor({true, false}).view({1, 2})};
  const auto targets =
      torch::tensor({0.f, 0.f, 6.f, 6.f, 10.f, 10.f}).view({1, 6});
  const auto legacy = t::rtdetr_loss(raw, targets, {16, 16}, 1);
  const auto coco = t::rtdetr_loss(raw, targets, {16, 16}, 1, true);
  EXPECT_NEAR((coco.total - legacy.total).item<double>(), .1875 * std::log(2.),
              1e-6);
  coco.total.backward();
  EXPECT_NEAR(dn.grad()[0][0][1][0].item<double>(), .09375, 1e-7);
}

namespace {
void CheckRtDetrIndependentImageGradients(const Device& device) {
  torch::manual_seed(26);
  // Image 0 is empty, image 1 has two classes, image 2 has one target.
  auto targets = torch::tensor({1.f, 0.f, 2.f, 3.f, 9.f, 11.f, 1.f, 1.f, 8.f,
                                7.f, 14.f, 15.f, 2.f, 1.f, 1.f, 4.f, 7.f, 12.f})
                     .view({3, 6})
                     .to(device);
  targets = targets.t().contiguous().t();
  for (bool padding : {false, true}) {
    std::vector<Tensor> raw{
        torch::randn({2, 3, 4, 2}),
        torch::rand({2, 3, 4, 4}) * .6 + .2,
        torch::randn({3, 4, 2}),
        torch::rand({3, 4, 4}) * .6 + .2,
        torch::randn({2, 3, 8, 2}),
        torch::rand({2, 3, 8, 4}) * .6 + .2,
        torch::tensor({-1, -1, -1, -1, -1, -1, -1, -1, 0, 1,  0, 1,
                       0,  1,  0,  1,  0,  -1, 0,  -1, 0, -1, 0, -1},
                      torch::kInt64)
            .view({3, 8}),
        torch::tensor({false, false, false, false, false, false, false, false,
                       true,  true,  false, false, true,  true,  false, false,
                       true,  false, false, false, true,  false, false, false})
            .view({3, 8})};
    for (auto& value : raw) value = value.to(device);
    auto reference = raw;
    auto current_targets = targets.detach().clone().requires_grad_(true);
    auto reference_targets = targets.detach().clone().requires_grad_(true);
    for (I i = 0; i < 6; ++i) {
      raw[i].requires_grad_(true);
      reference[i] = raw[i].detach().clone().requires_grad_(true);
    }
    const auto batched =
        t::rtdetr_loss(raw, current_targets, {16, 16}, 2, padding);
    auto expected = reference[0].sum() * 0;
    for (I b = 0; b < 3; ++b) {
      auto gt = reference_targets.index({reference_targets.select(1, 0) == b})
                    .clone();
      gt.select(1, 0).zero_();
      std::vector<Tensor> image;
      for (I i = 0; i < 8; ++i)
        image.push_back(
            reference[i].narrow(i < 2 || i == 4 || i == 5 ? 1 : 0, b, 1));
      const auto full = t::rtdetr_loss(image, gt, {16, 16}, 2, padding);
      auto ordinary = image;
      ordinary[6] = ordinary[6].narrow(1, 0, 0);
      const auto main = t::rtdetr_loss(ordinary, gt, {16, 16}, 2, padding);
      const double count = static_cast<double>((std::max)(I{1}, gt.size(0)));
      const double groups = gt.size(0) ? 2. : 1.;
      expected = expected + main.total * (count / 3.) +
                 (full.total - main.total) * (count * groups / 6.);
    }
    EXPECT_TRUE(torch::allclose(batched.total, expected, 2e-5, 2e-6));
    batched.total.backward();
    expected.backward();
    ASSERT_TRUE(current_targets.grad().defined());
    ASSERT_TRUE(reference_targets.grad().defined());
    EXPECT_TRUE(torch::allclose(current_targets.grad(),
                                reference_targets.grad(), 2e-5, 2e-6));
    for (I i = 0; i < 6; ++i) {
      ASSERT_TRUE(raw[i].grad().defined());
      ASSERT_TRUE(reference[i].grad().defined());
      EXPECT_TRUE(
          torch::allclose(raw[i].grad(), reference[i].grad(), 2e-5, 2e-6))
          << "output " << i;
    }
  }
}

}  // namespace
TEST_F(VisionContracts, RtDetrBatchedLossPreservesIndependentImageGradients) {
  CheckRtDetrIndependentImageGradients(Device(torch::kCPU));
}
TEST_F(VisionContracts,
       RtDetrBatchedMatchingPreservesIndependentImageGradientsGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckRtDetrIndependentImageGradients(Device(torch::kCUDA, 0));
}

TEST_F(VisionContracts, RtDetrEmptyBatchTargetsKeepClassificationGraph) {
  auto logits = torch::zeros({1, 3, 4, 2}, torch::requires_grad());
  auto boxes = torch::full({1, 3, 4, 4}, .5, torch::requires_grad());
  const std::vector<Tensor> raw{logits,
                                boxes,
                                logits[0],
                                boxes[0],
                                logits.narrow(2, 0, 0),
                                boxes.narrow(2, 0, 0),
                                torch::empty({3, 0}, torch::kInt64),
                                torch::empty({3, 0}, torch::kBool)};
  const auto loss = t::rtdetr_loss(raw, torch::empty({0, 6}), {16, 16}, 2);
  EXPECT_NEAR(loss.total.item<double>(), 9. * std::log(2.), 2e-6);
  loss.total.backward();
  EXPECT_TRUE(torch::allclose(logits.grad(), torch::full_like(logits, .1875)));
  EXPECT_TRUE(torch::equal(boxes.grad(), torch::zeros_like(boxes)));
}

namespace {
void CheckRtDetrMatchingBudget(const Device& device) {
  auto logits = torch::zeros({1, 2, 1025, 1});
  auto boxes = torch::full({1, 2, 1025, 4}, .5);
  std::vector<Tensor> raw{logits,
                          boxes,
                          logits[0],
                          boxes[0],
                          logits.narrow(2, 0, 0),
                          boxes.narrow(2, 0, 0),
                          torch::empty({2, 0}, torch::kInt64),
                          torch::empty({2, 0}, torch::kBool)};
  for (auto& value : raw) value = value.to(device);
  auto targets = torch::zeros({1024, 6}, torch::TensorOptions().device(device));
  targets.select(1, 4).fill_(4);
  targets.select(1, 5).fill_(4);
  EXPECT_THROW(t::rtdetr_loss(raw, targets, {16, 16}, 1), ResourceExhausted);
  raw[3][0][0][0] = std::numeric_limits<float>::infinity();
  EXPECT_THROW(
      t::rtdetr_loss(
          raw, torch::empty({0, 6}, torch::TensorOptions().device(device)),
          {16, 16}, 1),
      InvalidArgument);
}

}  // namespace
TEST_F(VisionContracts,
       RtDetrMatchingRetainsPerImagePairBudgetAndFiniteChecks) {
  CheckRtDetrMatchingBudget(Device(torch::kCPU));
}
TEST_F(VisionContracts,
       RtDetrBatchedMatchingRetainsPerImageBudgetAndFiniteChecksGpu) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "No CUDA-compatible GPU";
  CheckRtDetrMatchingBudget(Device(torch::kCUDA, 0));
}

TEST_F(VisionContracts, ExecutionPolicyRoundTripsAndChangesResumeIdentity) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.extension.training_manifest =
      std::filesystem::absolute("fixture.json");
  ASSERT_TRUE(recipe.deterministic);
  EXPECT_DOUBLE_EQ(recipe.initial_loss_scale, 65536.);
  const auto identity = t::recipe_identity(recipe);
  recipe.deterministic = false;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto non_deterministic = t::recipe_identity(recipe);
  recipe.initial_loss_scale = 1.;
  EXPECT_NE(t::recipe_identity(recipe), non_deterministic);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_FALSE(restored.deterministic);
  EXPECT_DOUBLE_EQ(restored.initial_loss_scale, 1.);
  for (double invalid : {0., -1., std::numeric_limits<double>::infinity()}) {
    recipe.initial_loss_scale = invalid;
    EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  }
}

TEST_F(VisionContracts, DinoAttentionRecomputationRoundTripAndBinding) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "vit_small_patch14_dinov2";
  recipe.model.task = t::TaskKind::classify;
  recipe.model.num_classes = 3;
  recipe.classification_root = std::filesystem::absolute("classification");
  recipe.data.letterbox.canvas = {224, 224};
  const auto identity = t::recipe_identity(recipe);
  for (bool enabled : {false, true}) {
    recipe.extension.activation_recomputation = enabled;
    const auto restored = t::parse_recipe(t::recipe_json(recipe),
                                          std::filesystem::current_path());
    EXPECT_EQ(restored.extension.activation_recomputation, enabled);
    EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
    EXPECT_EQ(t::recipe_identity(restored) == identity, !enabled);
    auto binding = t::bind_task(restored);
    EXPECT_EQ(binding.capability.input_divisor, 14);
    auto model = std::dynamic_pointer_cast<models::DinoV2Impl>(
        binding.model->state().shared_module());
    ASSERT_TRUE(model);
    EXPECT_EQ(model->options().attention_recomputation, enabled);
    EXPECT_EQ(model->options().num_classes, 3);
  }
  recipe.data.letterbox.canvas = {225, 224};
  EXPECT_THROW(t::bind_task(recipe), InvalidArgument);
}

TEST_F(VisionContracts,
       EfficientNetRecomputationRoundTripBindingAndCpuUpdates) {
  for (const auto task :
       {t::TaskKind::classify, t::TaskKind::classify_multilabel}) {
    t::RecipeSpec recipe;
    recipe.schema_version = 2;
    recipe.model.architecture = "tf_efficientnetv2_s";
    recipe.model.task = task;
    recipe.model.num_classes = 3;
    recipe.classification_root = std::filesystem::absolute("classification");
    recipe.data.letterbox.canvas = {64, 64};
    if (task == t::TaskKind::classify_multilabel) {
      recipe.extension.training_manifest =
          std::filesystem::absolute("__fixture__");
      recipe.extension.validation_manifest =
          std::filesystem::absolute("__validation__");
    }
    const auto identity = t::recipe_identity(recipe);
    for (bool enabled : {false, true}) {
      recipe.extension.activation_recomputation = enabled;
      const auto restored = t::parse_recipe(t::recipe_json(recipe),
                                            std::filesystem::current_path());
      EXPECT_EQ(restored.extension.activation_recomputation, enabled);
      EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
      EXPECT_EQ(t::recipe_identity(restored) == identity, !enabled);
      auto binding = t::bind_task(restored);
      auto model = std::dynamic_pointer_cast<models::EfficientNetV2Impl>(
          binding.model->state().shared_module());
      ASSERT_TRUE(model);
      EXPECT_EQ(model->options().activation_recomputation, enabled);
      EXPECT_EQ(model->options().num_classes, 3);
      model->train();
      const nn::Invocation invocation{
          .positional = {torch::randn({2, 3, 64, 64})}};
      const std::optional<c10::IValue> target =
          task == t::TaskKind::classify
              ? c10::IValue(torch::tensor({0, 2}, torch::kInt64))
              : c10::IValue(c10::ivalue::Tuple::create(
                    {torch::tensor({1.f, 0.f, 1.f, 0.f, 1.f, 0.f}).view({2, 3}),
                     torch::ones({2, 3}, torch::kBool)}));
      const data::BatchEnvelope envelope;
      const training::StepContext context;
      const auto output =
          binding.step({*binding.model, envelope, invocation, target, context});
      ASSERT_EQ(output.sample_count, 2);
      ASSERT_TRUE(torch::isfinite(output.loss).item<bool>());
      output.loss.backward();
      const auto weight = model->named_parameters()["classifier.weight"];
      ASSERT_TRUE(weight.grad().defined());
      EXPECT_TRUE(torch::isfinite(weight.grad()).all().item<bool>());
      const auto before = weight.detach().clone();
      torch::optim::SGD optimizer(model->parameters(),
                                  torch::optim::SGDOptions(.001));
      optimizer.step();
      EXPECT_FALSE(torch::equal(before, weight));
    }
    recipe.schema_version = 1;
    EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  }
}

TEST_F(VisionContracts, RtDetrEncoderBudgetRoundTripAndBinding) {
  t::RecipeSpec recipe;
  recipe.model.architecture = "rtdetr_resnet18_vd_coco72";
  recipe.training.source = std::filesystem::absolute("annotations.json");
  const auto original = t::recipe_json(recipe);
  EXPECT_EQ(original.find("rtdetr_max_encoder_elements"), std::string::npos);
  const auto identity = t::recipe_identity(recipe);
  recipe.model.rtdetr_max_encoder_elements = 1024;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_EQ(restored.model.rtdetr_max_encoder_elements, 1024);
  auto binding = t::bind_task(restored);
  binding.model->state().module().eval();
  torch::NoGradGuard no_grad;
  EXPECT_THROW(binding.model->invoke(
                   nn::Invocation{.positional = {torch::zeros({2, 3, 256, 256}),
                                                 torch::empty({0, 6})}}),
               ResourceExhausted);
  recipe.model.architecture = "yolo26n";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  for (const auto invalid : {"0", "-1", "1.5", "true", "\"1024\"", "null",
                             "1073741825", "18446744073709551615"}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"rtdetr_resnet18_vd_coco72","rtdetr_max_encoder_elements":)") +
        invalid + R"(},"dataset":{"format":"coco","source":"a.json"}})";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument)
        << invalid;
  }
}

TEST_F(VisionContracts, RtDetrEncoderRecomputationRoundTripAndBinding) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "rtdetr_resnet18_vd_coco72";
  recipe.training.source = std::filesystem::absolute("annotations.json");
  const auto original_identity = t::recipe_identity(recipe);
  for (bool enabled : {false, true}) {
    recipe.extension.activation_recomputation = enabled;
    const auto restored = t::parse_recipe(t::recipe_json(recipe),
                                          std::filesystem::current_path());
    EXPECT_EQ(restored.extension.activation_recomputation, enabled);
    EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
    EXPECT_EQ(t::recipe_identity(restored) == original_identity, !enabled);
    auto binding = t::bind_task(restored);
    auto model = std::dynamic_pointer_cast<models::extended::RtDetrImpl>(
        binding.model->state().shared_module());
    ASSERT_TRUE(model);
    EXPECT_EQ(model->options().encoder_recomputation, enabled);
    EXPECT_EQ(model->options().profile,
              models::extended::RtDetrProfile::r18_coco72);
  }
  recipe.schema_version = 1;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

TEST_F(VisionContracts, RtDetrBatchedStemGradientIdentityBindingAndUpdate) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "rtdetr_resnet18_vd_coco72";
  recipe.model.num_classes = 3;
  recipe.training.source = std::filesystem::absolute("annotations.json");
  recipe.data.letterbox.canvas = {256, 256};
  recipe.batch_size = 2;
  const auto original = t::recipe_identity(recipe);
  EXPECT_EQ(t::recipe_json(recipe).find("batched_stem_gradient"),
            std::string::npos);
  for (bool enabled : {false, true}) {
    recipe.extension.batched_stem_gradient = enabled;
    const auto restored = t::parse_recipe(t::recipe_json(recipe),
                                          std::filesystem::current_path());
    EXPECT_EQ(restored.extension.batched_stem_gradient, enabled);
    EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
    EXPECT_EQ(t::recipe_identity(restored) == original, !enabled);
    auto binding = t::bind_task(restored);
    auto model = std::dynamic_pointer_cast<models::extended::RtDetrImpl>(
        binding.model->state().shared_module());
    ASSERT_TRUE(model);
    EXPECT_EQ(model->options().batched_stem_gradient, enabled);
    EXPECT_FALSE(model->options().encoder_recomputation);
    auto images = torch::randn({2, 3, 256, 256});
    auto target = torch::tensor({{0.f, 1.f, 5.f, 6.f, 30.f, 32.f}});
    model->train();
    const nn::Invocation invocation{{images, target}, {}};
    const std::optional<c10::IValue> mapped_target = target;
    const data::BatchEnvelope envelope;
    const training::StepContext context;
    const auto step = binding.step(
        {*binding.model, envelope, invocation, mapped_target, context});
    ASSERT_EQ(step.sample_count, 2);
    ASSERT_TRUE(torch::isfinite(step.loss).item<bool>());
    step.loss.backward();
    auto weight =
        model->named_parameters()["model.backbone.stem.0.conv.weight"];
    ASSERT_TRUE(weight.grad().defined());
    ASSERT_TRUE(torch::isfinite(weight.grad()).all().item<bool>());
    auto before = weight.detach().clone();
    torch::optim::SGD optimizer(model->parameters(),
                                torch::optim::SGDOptions(.001));
    optimizer.step();
    EXPECT_FALSE(torch::equal(before, weight));
  }
  recipe.schema_version = 1;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.schema_version = 2;
  recipe.model.architecture = "yolo26n";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.model.architecture = "rtdetr_resnet18_vd_coco72";
  recipe.model.task = t::TaskKind::classify;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

TEST_F(VisionContracts, Yolo26OfficialWarmupRoundTripAndRecipeIdentity) {
  namespace tr = jyppx::liuding::training;
  t::RecipeSpec recipe;
  recipe.model.architecture = "yolo26n";
  recipe.training.source = std::filesystem::absolute("annotations.json");
  recipe.optimizer_name = "musgd_bf16";
  recipe.accumulation_tail = tr::AccumulationTailPolicy::carry;
  recipe.accumulation_reduction = tr::AccumulationReduction::sum;
  recipe.yolo26_warmup.enabled = true;
  recipe.data.augmentation.bgr_probability = .10567;
  recipe.data.augmentation.projective.scale_gain = .56232;
  recipe.data.augmentation.projective.translate_fraction = .07105;
  recipe.scheduler.final_factor = .04952;
  ASSERT_NO_THROW(t::check_recipe(recipe));

  const auto identity = t::recipe_identity(recipe);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_TRUE(restored.yolo26_warmup.enabled);
  EXPECT_DOUBLE_EQ(restored.yolo26_warmup.warmup_epochs, .98124);
  EXPECT_DOUBLE_EQ(restored.yolo26_warmup.warmup_bias_lr, .08114);
  EXPECT_DOUBLE_EQ(restored.yolo26_warmup.warmup_momentum, .6576);
  EXPECT_FALSE(restored.yolo26_warmup.cosine);
  EXPECT_DOUBLE_EQ(restored.data.augmentation.bgr_probability, .10567);
  EXPECT_DOUBLE_EQ(restored.data.augmentation.projective.scale_gain, .56232);
  EXPECT_DOUBLE_EQ(restored.data.augmentation.projective.translate_fraction,
                   .07105);
  EXPECT_EQ(t::recipe_identity(restored), identity);

  recipe.optimizer_name = "musgd_bf16_separate";
  ASSERT_NO_THROW(t::check_recipe(recipe));
  const auto separate =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_EQ(separate.optimizer_name, "musgd_bf16_separate");
  EXPECT_EQ(t::recipe_identity(separate), t::recipe_identity(recipe));
  EXPECT_NE(t::recipe_identity(separate), identity);
  recipe.optimizer_name = "musgd_bf16";
  recipe.yolo26_warmup.warmup_momentum = .7;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  recipe.data.augmentation.bgr_probability = 1.1;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.data.augmentation.bgr_probability = .10567;
  recipe.accumulation_tail = tr::AccumulationTailPolicy::flush;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

TEST_F(VisionContracts, ParameterDecayOverridesApplyToActualUpdates) {
  auto model = std::make_shared<torch::nn::Module>();
  model->register_module(
      "block", torch::nn::Sequential(
                   torch::nn::Linear(2, 2),
                   torch::nn::LayerNorm(std::vector<std::int64_t>{2})));
  model->register_module("blocks", torch::nn::Linear(2, 2));
  t::DetectionSgdOptions options;
  options.learning_rate = .1;
  options.momentum = 0;
  options.weight_decay = .1;
  options.effective_batch = 128;
  options.weight_decay_overrides = {{"block", .2}, {"block.1.weight", .3}};
  auto groups = t::make_detection_sgd_groups(*model, options);
  EXPECT_DOUBLE_EQ(groups.effective_weight_decay, .2);
  const auto parameters = model->named_parameters();
  std::set<std::string> grouped;
  {
    torch::NoGradGuard no_grad;
    for (const auto& parameter : parameters) {
      parameter.value().fill_(1);
      parameter.value().mutable_grad() = torch::zeros_like(parameter.value());
    }
  }
  for (const auto& group : groups.groups)
    for (const auto& parameter : group.parameters)
      EXPECT_TRUE(grouped.insert(parameter.parameter_id).second);
  ASSERT_EQ(grouped.size(), parameters.size());
  optim::SgdOptimizerAdapter optimizer("decay-test", std::move(groups.groups));
  optimizer.step();
  for (const auto& parameter : parameters) {
    const auto decay = parameter.key() == "block.1.weight" ? .3
                       : parameter.key() == "blocks.bias"  ? 0.
                                                           : .2;
    EXPECT_TRUE(
        torch::allclose(parameter.value(),
                        torch::full_like(parameter.value(), 1 - .1 * decay)));
  }
  for (const auto& rules : std::vector<std::vector<t::ParameterDecayRule>>{
           {{"bloc", .1}},
           {{"block", .1}, {"block", .2}},
           {{"", .1}},
           {{"block", -1}},
           {{"block", std::numeric_limits<double>::infinity()}}}) {
    options.weight_decay_overrides = rules;
    EXPECT_THROW(t::make_detection_sgd_groups(*model, options),
                 InvalidArgument);
  }
}

TEST_F(VisionContracts, ParameterDecayOverridesRoundTripAndBindResumeIdentity) {
  t::RecipeSpec recipe;
  recipe.training.source = std::filesystem::absolute("a.json");
  const auto original = t::recipe_json(recipe);
  EXPECT_EQ(original.find("weight_decay_overrides"), std::string::npos);
  const auto identity = t::recipe_identity(recipe);
  recipe.optimizer.weight_decay_overrides = {
      {"model.encoder.input0.norm.weight", .0001}};
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  ASSERT_EQ(restored.optimizer.weight_decay_overrides.size(), 1U);
  EXPECT_EQ(restored.optimizer.weight_decay_overrides[0].prefix,
            recipe.optimizer.weight_decay_overrides[0].prefix);
  EXPECT_DOUBLE_EQ(restored.optimizer.weight_decay_overrides[0].weight_decay,
                   .0001);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  for (
      const auto* invalid :
      {"null", "{}", R"([{"prefix":"x","weight_decay":true}])",
       R"([{"prefix":"x","weight_decay":-1}])",
       R"([{"prefix":"","weight_decay":0}])",
       R"([{"prefix":"x","weight_decay":0,"unknown":1}])",
       R"([{"prefix":"x","weight_decay":0},{"prefix":"x","weight_decay":1}])"}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"yolo26n"},"dataset":{"format":"coco","source":"a.json"},"optimizer":{"weight_decay_overrides":)") +
        invalid + "}}";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument)
        << invalid;
  }
}

TEST_F(VisionContracts, AccumulationPolicyRoundTripAndResumeIdentity) {
  namespace tr = jyppx::liuding::training;
  t::RecipeSpec recipe;
  recipe.training.source = std::filesystem::absolute("a.json");
  const auto original = t::recipe_json(recipe);
  EXPECT_EQ(original.find("\"accumulation\""), std::string::npos);
  const auto identity = t::recipe_identity(recipe);
  recipe.accumulation_tail = tr::AccumulationTailPolicy::carry;
  recipe.accumulation_reduction = tr::AccumulationReduction::sum;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_EQ(restored.accumulation_tail, tr::AccumulationTailPolicy::carry);
  EXPECT_EQ(restored.accumulation_reduction, tr::AccumulationReduction::sum);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  for (const auto* invalid :
       {"null", "[]", R"({"tail":"unknown"})", R"({"reduction":"unknown"})",
        R"({"tail":true})", R"({"reduction":1})", R"({"unknown":1})"}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"yolo26n"},"dataset":{"format":"coco","source":"a.json"},"accumulation":)") +
        invalid + "}";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument)
        << invalid;
  }
  recipe.accumulation_tail = tr::AccumulationTailPolicy::flush;
  recipe.accumulation_reduction = tr::AccumulationReduction::mean;
  EXPECT_EQ(t::recipe_json(recipe), original);
  recipe.accumulation_reduction = static_cast<tr::AccumulationReduction>(0);
  EXPECT_THROW(t::recipe_identity(recipe), InvalidArgument);
}

TEST_F(VisionContracts, TrainingTailPolicyRoundTripsAndBindsResumeIdentity) {
  t::RecipeSpec recipe;
  recipe.training.source = std::filesystem::absolute("a.json");
  const auto original = t::recipe_json(recipe);
  const auto identity = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("drop_last_training_batch"), std::string::npos);
  recipe.drop_last_training_batch = true;
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_TRUE(restored.drop_last_training_batch);
  EXPECT_EQ(t::recipe_identity(recipe), t::recipe_identity(restored));
  EXPECT_NE(identity, t::recipe_identity(recipe));
  recipe.drop_last_training_batch = false;
  EXPECT_EQ(original, t::recipe_json(recipe));
  for (const auto* invalid : {"null", "1", "\"true\"", "[]", "{}"}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"yolo26n"},"dataset":{"format":"coco","source":"a.json"},"drop_last_training_batch":)") +
        invalid + "}";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument);
  }
}

TEST_F(VisionContracts, Yolo26AssignmentBudgetSupportsDenseTargets) {
  t::RecipeSpec recipe;
  recipe.model.architecture = "yolo26n";
  recipe.model.num_classes = 2;
  recipe.training.source = std::filesystem::absolute("a.json");
  recipe.yolo26_loss.emplace();
  const auto original = t::recipe_json(recipe);
  EXPECT_EQ(original.find("max_assignment_pairs"), std::string::npos);
  const auto identity = t::recipe_identity(recipe);
  const auto baseline =
      t::parse_recipe(original, std::filesystem::current_path());
  EXPECT_EQ(baseline.yolo26_loss->max_assignment_pairs, 1048576);
  EXPECT_EQ(t::recipe_identity(baseline), identity);

  recipe.yolo26_loss->max_assignment_pairs = 16777216;
  recipe.data.max_targets = 16384;
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_NE(t::recipe_identity(restored), identity);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  const auto binding = t::bind_task(restored);
  auto options = binding.yolo.detection;
  ASSERT_EQ(options.max_assignment_pairs, 16777216);
  EXPECT_EQ(options.max_targets, 16384);
  // At 640 pixels the 8,400 anchors exceed the default bound at 125 GTs.
  auto raw = torch::zeros({1, 6, 8400}, torch::requires_grad());
  const auto targets = torch::tensor({0.f, 0.f, 100.f, 100.f, 400.f, 400.f})
                           .view({1, 6})
                           .repeat({125, 1});
  auto limited = options;
  limited.max_assignment_pairs = 1048576;
  EXPECT_THROW(t::yolo_detection_loss(raw, targets, {640, 640}, limited),
               ResourceExhausted);
  const auto loss = t::yolo_detection_loss(raw, targets, {640, 640}, options);
  EXPECT_TRUE(torch::isfinite(loss.total).item<bool>());
  loss.total.backward();
  ASSERT_TRUE(raw.grad().defined());
  EXPECT_TRUE(torch::isfinite(raw.grad()).all().item<bool>());
  limited.max_assignment_pairs = 125 * 8400;
  const auto exact =
      t::yolo_detection_loss(raw.detach(), targets, {640, 640}, limited);
  EXPECT_TRUE(torch::equal(loss.total.detach(), exact.total));
  limited.max_assignment_pairs -= 1;
  EXPECT_THROW(t::yolo_detection_loss(raw, targets, {640, 640}, limited),
               ResourceExhausted);
}

TEST_F(VisionContracts, Yolo26AssignmentBudgetRejectsInvalidValues) {
  for (const auto* invalid : {"0", "-1", "1.5", "true", "\"1024\"", "null",
                              "1073741825", "18446744073709551615"}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"yolo26n"},"dataset":{"format":"coco","source":"a.json"},"yolo26_loss":{"max_assignment_pairs":)") +
        invalid + "}}";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument)
        << invalid;
  }
  t::RecipeSpec recipe;
  recipe.model.architecture = "yolo26n";
  recipe.training.source = std::filesystem::absolute("a.json");
  recipe.yolo26_loss.emplace();
  for (const auto value : std::array<std::int64_t, 3>{0, -1, (1LL << 30) + 1}) {
    recipe.yolo26_loss->max_assignment_pairs = value;
    EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  }
  recipe.yolo26_loss->max_assignment_pairs = 1LL << 30;
  EXPECT_NO_THROW(t::check_recipe(recipe));
}

TEST_F(VisionContracts, Yolo26ExplicitLossRecipeRoundTripAndBinding) {
  t::RecipeSpec recipe;
  recipe.model.architecture = "yolo26n";
  recipe.training.source = std::filesystem::absolute("a.json");
  const auto identity = t::recipe_identity(recipe);
  EXPECT_EQ(t::recipe_json(recipe).find("yolo26_loss"), std::string::npos);
  recipe.yolo26_loss = t::Yolo26LossRecipe{.box_gain = 5.62767,
                                           .class_gain = .56099,
                                           .dfl_gain = 9.03871,
                                           .one_to_one_topk = 8,
                                           .fixed_branch_gains = true};
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  ASSERT_TRUE(restored.yolo26_loss);
  EXPECT_EQ(t::recipe_identity(recipe), t::recipe_identity(restored));
  const auto binding = t::bind_task(restored);
  EXPECT_DOUBLE_EQ(binding.yolo.detection.box_gain, 5.62767);
  EXPECT_DOUBLE_EQ(binding.yolo.detection.class_gain, .56099);
  EXPECT_DOUBLE_EQ(binding.yolo.detection.dfl_gain, 9.03871);
  EXPECT_DOUBLE_EQ(binding.yolo.detection.assignment_minimum_side, 16.);
  EXPECT_DOUBLE_EQ(binding.yolo.detection.assignment_small_side_threshold, 0.);
  EXPECT_EQ(binding.yolo.one_to_one_topk, 8);
  EXPECT_TRUE(binding.yolo.fixed_branch_gains);
  EXPECT_DOUBLE_EQ(binding.yolo.fixed_many_gain, 1.);
  EXPECT_DOUBLE_EQ(binding.yolo.fixed_one_gain, 1.);
  recipe.model.architecture = "yolov8n";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.model.architecture = "yolo26n";
  recipe.model.task = t::TaskKind::pose;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  for (const auto* invalid :
       {"null", R"({"one_to_one_topk":true})", R"({"one_to_one_topk":0})",
        R"({"one_to_one_topk":10001})", R"({"one_to_one_topk":1.5})",
        R"({"box_gain":-1})", R"({"class_gain":true})", R"({"dfl_gain":"1"})",
        R"({"fixed_branch_gains":1})", R"({"fixed_one_gain":2})",
        R"({"candidate_side_policy":true})",
        R"({"candidate_side_policy":"unknown"})", R"({"unknown":1})"}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"yolo26n"},"dataset":{"format":"coco","source":"a.json"},"yolo26_loss":)") +
        invalid + "}";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument)
        << invalid;
  }
  recipe.model.task = t::TaskKind::detect;
  recipe.yolo26_loss->candidate_side_policy =
      static_cast<t::YoloCandidateSidePolicy>(0);
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

TEST_F(VisionContracts, YoloQueryScalingBindsGraphAndResumeIdentity) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "yolo26n";
  recipe.training.source = std::filesystem::absolute("a.json");
  const auto original = t::recipe_json(recipe);
  const auto identity = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("scale_yolo_attention_queries"), std::string::npos);
  recipe.model.scale_yolo_attention_queries = true;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_TRUE(restored.model.scale_yolo_attention_queries);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  const auto binding = t::bind_task(restored);
  EXPECT_EQ(binding.capability.revision,
            t::describe_binding(restored.model).revision);
  EXPECT_TRUE(binding.capability.revision.starts_with("native-yolo-graph/v5/"));
  recipe.schema_version = 1;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.schema_version = 2;
  recipe.model.architecture = "yolov8n";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  EXPECT_THROW(t::describe_binding(recipe.model), InvalidArgument);
  recipe.model.architecture = "resnet18";
  EXPECT_THROW(t::describe_binding(recipe.model), InvalidArgument);
  recipe.model.architecture = "yolo26n";
  recipe.model.scale_yolo_attention_queries = false;
  EXPECT_EQ(t::recipe_json(recipe), original);
  EXPECT_EQ(t::recipe_identity(recipe), identity);
  const auto explicit_default = t::parse_recipe(
      R"({"schema_version":2,"model":{"architecture":"yolo26n","scale_yolo_attention_queries":false},"dataset":{"format":"coco","source":"a.json"}})",
      std::filesystem::current_path());
  EXPECT_EQ(t::recipe_identity(explicit_default), identity);
  for (const auto* value : {"null", "1", "\"true\""}) {
    const auto json =
        std::string(
            R"({"schema_version":2,"model":{"architecture":"yolo26n","scale_yolo_attention_queries":)") +
        value + R"(},"dataset":{"format":"coco","source":"a.json"}})";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument);
  }
}

TEST_F(VisionContracts, Yolo12AreaPositionalBiasBindsGraphAndResumeIdentity) {
  t::RecipeSpec recipe;
  recipe.schema_version = 2;
  recipe.model.architecture = "yolo12n";
  recipe.training.source = std::filesystem::absolute("train.json");
  const auto original = t::recipe_json(recipe);
  const auto identity = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("yolo12_area_attention_positional_bias"),
            std::string::npos);

  recipe.model.yolo12_area_attention_positional_bias = true;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_TRUE(restored.model.yolo12_area_attention_positional_bias);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  const auto binding = t::bind_task(restored);
  EXPECT_TRUE(binding.capability.revision.starts_with(
      "native-yolo-graph/v6/"));

  recipe.schema_version = 1;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.schema_version = 2;
  recipe.model.architecture = "yolo11n";
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  EXPECT_THROW(t::describe_binding(recipe.model), InvalidArgument);
  recipe.model.architecture = "yolo12n";
  recipe.model.yolo12_area_attention_positional_bias = false;
  EXPECT_EQ(t::recipe_json(recipe), original);
  EXPECT_EQ(t::recipe_identity(recipe), identity);
  for (const auto* value : {"null", "1", "\"true\""}) {
    const auto json =
        std::string(R"({"schema_version":2,"model":{"architecture":"yolo12n","yolo12_area_attention_positional_bias":)") +
        value + R"(},"dataset":{"format":"coco","source":"a.json"}})";
    EXPECT_THROW(t::parse_recipe(json, std::filesystem::current_path()),
                 InvalidArgument)
        << value;
  }
}

TEST_F(VisionContracts, AnnotationBudgetsRoundTripAndBindResumeIdentity) {
  t::RecipeSpec recipe;
  recipe.training.source = std::filesystem::absolute("annotations.json");
  recipe.validation = recipe.training;
  const auto original = t::recipe_json(recipe);
  const auto identity = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("\"limits\""), std::string::npos);
  recipe.training.limits.max_input_bytes = 600ULL << 20;
  recipe.training.limits.max_points = 100000000;
  recipe.training.limits.max_nodes = 100000000;
  recipe.validation->limits.max_images = 5000;
  recipe.training.coco_detection_boxes = true;
  EXPECT_NE(t::recipe_identity(recipe), identity);
  const auto restored =
      t::parse_recipe(t::recipe_json(recipe), std::filesystem::current_path());
  EXPECT_EQ(restored.training.limits.max_input_bytes, 600ULL << 20);
  EXPECT_EQ(restored.training.limits.max_points, 100000000U);
  EXPECT_EQ(restored.training.limits.max_nodes, 100000000U);
  EXPECT_TRUE(restored.training.coco_detection_boxes);
  ASSERT_TRUE(restored.validation);
  EXPECT_EQ(restored.validation->limits.max_images, 5000U);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  recipe.training.limits = {};
  recipe.validation->limits = {};
  recipe.training.coco_detection_boxes = false;
  EXPECT_EQ(t::recipe_json(recipe), original);
  EXPECT_EQ(t::recipe_identity(recipe), identity);
  recipe.training.limits.max_input_bytes = 0;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

TEST_F(VisionContracts, CocoDetectionBoxPolicyRejectsOtherTasksAndFormats) {
  t::RecipeSpec recipe;
  recipe.training.source = "annotations.json";
  recipe.training.coco_detection_boxes = true;
  EXPECT_NO_THROW(t::check_recipe(recipe));
  recipe.model.task = t::TaskKind::instance_segment;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
  recipe.model.task = t::TaskKind::detect;
  recipe.training.format = t::DetectionDatasetFormat::yolo;
  EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
}

TEST_F(VisionContracts,
       CocoBoxPolicyBindsDataIdentityWithoutChangingRawDigest) {
  const auto root =
      std::filesystem::temp_directory_path() /
      ("liuding-coco-policy-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directory(root);
  struct Cleanup {
    std::filesystem::path root;
    ~Cleanup() {
      std::error_code error;
      std::filesystem::remove_all(root, error);
    }
  } cleanup{root};
  const auto source = root / "annotations.json";
  std::ofstream(source)
      << R"({"images":[{"id":1,"file_name":"image.jpg","width":10,"height":10}],"categories":[{"id":1,"name":"a"}],"annotations":[{"id":2,"image_id":1,"category_id":1,"bbox":[1,1,4,4],"segmentation":[[1,1,5,1,5,5,1,5]]}]})";
  t::DetectionDatasetOptions options;
  options.source = source;
  options.image_root = root;
  const auto strict = t::read_detection_dataset(options);
  options.coco_detection_boxes = true;
  const auto detection = t::read_detection_dataset(options);
  EXPECT_NE(strict.metadata_identity, detection.metadata_identity);
  EXPECT_EQ(strict.annotations.source_sha256,
            detection.annotations.source_sha256);
  ASSERT_EQ(detection.annotations.images[0].objects.size(), 1U);
  EXPECT_TRUE(detection.annotations.images[0].objects[0].polygons.empty());
  EXPECT_EQ(t::read_detection_dataset(options).metadata_identity,
            detection.metadata_identity);
  options.task = t::DatasetAnnotationTask::instance_segment;
  EXPECT_THROW(t::read_detection_dataset(options), InvalidArgument);
}

TEST_F(VisionContracts, DataPhaseObservationReportsIncompleteImportAndCanFail) {
  t::RecipeSpec recipe;
  recipe.training.source = "missing-observation-fixture.json";
  recipe.training.image_root = std::filesystem::current_path();
  std::vector<std::string> phases;
  EXPECT_THROW(t::load_vision_data(
                   recipe, {},
                   [&](std::string_view name) { phases.emplace_back(name); }),
               IoError);
  EXPECT_EQ(phases, (std::vector<std::string>{"data.read.started",
                                              "data.training_import.started"}));
  EXPECT_THROW(
      t::load_vision_data(recipe, {},
                          [](std::string_view) {
                            throw std::runtime_error("observer failed");
                          }),
      std::runtime_error);
}

TEST_F(VisionContracts,
       AnnotationBudgetsRejectUnknownAndUnrepresentableValues) {
  const auto base = std::filesystem::current_path();
  for (const auto invalid : {"0", "-1", "1.5", "true", "\"1024\"", "null"}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"yolov8n"},"dataset":{"format":"coco","source":"annotations.json","limits":{"max_input_bytes":)") +
        invalid + "}}}";
    EXPECT_THROW(t::parse_recipe(json, base), InvalidArgument) << invalid;
  }
  EXPECT_THROW(
      t::parse_recipe(
          R"({"model":{"architecture":"yolov8n"},"dataset":{"format":"coco","source":"a.json","limits":{"max_dimension":4294967296}}})",
          base),
      InvalidArgument);
  EXPECT_THROW(
      t::parse_recipe(
          R"({"model":{"architecture":"yolov8n"},"dataset":{"format":"coco","source":"a.json","limits":{"unlimited":1}}})",
          base),
      InvalidArgument);
  const auto defaults = t::parse_recipe(
      R"({"model":{"architecture":"yolov8n"},"dataset":{"format":"coco","source":"a.json","limits":{"max_input_bytes":67108864}}})",
      base);
  EXPECT_EQ(t::recipe_json(defaults).find("\"limits\""), std::string::npos);
}

}  // namespace
}  // namespace jyppx::liuding::vision::tests
