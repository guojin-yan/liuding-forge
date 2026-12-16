// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/tasks/workflow/update_plan.hpp"

#include <jyppx/liuding/data_image/image_encoder.hpp>
#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/interop/safetensors.hpp>
#include <jyppx/liuding/training/file_checkpoint_store.hpp>
#include <jyppx/liuding/training/scheduler_adapter.hpp>
#include <jyppx/liuding/vision/tasks/data/inspection.hpp>
#include <jyppx/liuding/vision/tasks/data/sampling.hpp>
#include <jyppx/liuding/vision/tasks/workflow/preflight.hpp>
#include <jyppx/liuding/vision/tasks/workflow/suite.hpp>

#include <torch/cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <limits>
#include <nlohmann/json.hpp>

namespace jyppx::liuding::vision::tests {
namespace {
namespace t = tasks;
namespace im = data::image;
using J = nlohmann::json;
class VisionTrainingTail : public ::testing::Test {
 protected:
  std::filesystem::path root;
  void SetUp() override {
    torch::set_num_threads(1);
    root = std::filesystem::temp_directory_path() /
           ("liuding-training-tail-" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(root);
    for (const auto* split : {"train", "val"}) {
      const int count = std::string_view(split) == "train" ? 5 : 3;
      auto directory = root / split;
      std::filesystem::create_directory(directory);
      J annotations{{"images", J::array()},
                    {"annotations", J::array()},
                    {"categories", {{{"id", 1}, {"name", "object"}}}}};
      for (int i = 0; i < count; ++i) {
        const auto file = std::to_string(i) + ".png";
        const auto pixels = torch::full({3, 64, 64}, 70 + i, torch::kUInt8);
        im::ImageEncodeOptions options;
        options.format = im::ImageEncodeFormat::png;
        im::write_image_file(directory / file, pixels, {}, options);
        annotations["images"].push_back({{"id", i + 1},
                                         {"file_name", file},
                                         {"width", 64},
                                         {"height", 64}});
        annotations["annotations"].push_back({{"id", i + 1},
                                              {"image_id", i + 1},
                                              {"category_id", 1},
                                              {"bbox", {8, 8, 32, 32}},
                                              {"area", 1024},
                                              {"iscrowd", 0}});
      }
      std::ofstream(root / (std::string(split) + ".json")) << annotations;
    }
  }
  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(root, error);
  }
  t::RecipeSpec Recipe() {
    t::RecipeSpec r;
    r.model.architecture = "yolov8n";
    r.model.num_classes = r.data.num_classes = 1;
    r.training.source = root / "train.json";
    r.training.image_root = root / "train";
    r.validation = r.training;
    r.validation->source = root / "val.json";
    r.validation->image_root = root / "val";
    r.validation->split = t::DatasetSplit::validation;
    r.epochs = 1;
    r.batch_size = 2;
    r.data.letterbox.canvas = {64, 64};
    r.ema = false;
    r.full_validation_metrics = false;
    r.verify_image_contents = false;
    r.scheduler.warmup_updates = 0;
    r.scheduler.final_factor = 1;
    r.early_stopping_patience = 0;
    r.save_interval_epochs = 0;
    return r;
  }
};
TEST_F(VisionTrainingTail, SeparateMuSgdPreflightAndTrainerUpdate) {
  auto recipe = Recipe();
  recipe.model.architecture = "yolo26n";
  recipe.optimizer_name = "musgd_bf16_separate";
  recipe.optimizer.learning_rate = .0001;
  recipe.gradient_clip_norm = 10;
  recipe.validation.reset();
  auto splits = t::load_vision_data(recipe);
  const std::array samples{splits.training->get(0), splits.training->get(1)};
  const auto probe = J::parse(t::preflight_vision(
      recipe, samples, {.batch_candidates = {2}, .maximum_probes = 1}));
  ASSERT_EQ(probe["probes"].size(), 1);
  EXPECT_TRUE(probe["probes"][0]["success"].get<bool>()) << probe.dump();
  t::TrainRequest request;
  request.recipe = recipe;
  request.output = root / "separate-musgd";
  request.pause_after_updates = 1;
  const auto result = t::train_vision(request);
  EXPECT_EQ(result.fit.global_step, 1);
  EXPECT_TRUE(std::filesystem::is_regular_file(result.last_checkpoint));
}
TEST_F(VisionTrainingTail, CapturedMuSgdUpdateResumeAndRecipeBoundary) {
  auto recipe = Recipe();
  recipe.schema_version = 2;
  recipe.model.architecture = "yolo26n";
  recipe.optimizer_name = "musgd_bf16_separate";
  recipe.musgd_capture_directions = true;
  recipe.optimizer.learning_rate = .0001;
  recipe.validation.reset();
  if (torch::cuda::is_available()) recipe.device = Device(torch::kCUDA, 0);
  t::TrainRequest request;
  request.recipe = recipe;
  request.output = root / "captured-musgd";
  request.pause_after_updates = 1;
  const auto first = t::train_vision(request);
  ASSERT_EQ(first.fit.global_step, 1U);
  request.resume = first.last_checkpoint;
  request.output = root / "captured-resume";
  request.pause_after_updates = 2;
  const auto resumed = t::train_vision(request);
  EXPECT_EQ(resumed.fit.global_step, 2U);
  request.recipe.musgd_capture_directions = false;
  request.output = root / "different-capture-policy";
  EXPECT_THROW(t::train_vision(request), std::exception);
}
TEST_F(VisionTrainingTail, DropsOnlyTrainingTailAndKeepsValidationTail) {
  for (const auto drop : {false, true}) {
    SCOPED_TRACE(drop);
    auto recipe = Recipe();
    recipe.drop_last_training_batch = drop;
    std::size_t training = 0, validation = 0;
    t::TrainRequest request;
    request.recipe = recipe;
    request.output = root / (drop ? "drop" : "keep");
    request.event_observer = [&](const training::CallbackEvent& event) {
      if (event.kind != training::CallbackEventKind::batch_finished) return;
      if (event.phase == training::CallbackPhase::training) ++training;
      if (event.phase == training::CallbackPhase::validation) ++validation;
    };
    auto result = t::train_vision(request);
    EXPECT_EQ(result.fit.completed_epochs, 1U);
    EXPECT_EQ(result.fit.global_step, drop ? 2U : 3U);
    EXPECT_EQ(training, drop ? 2U : 3U);
    EXPECT_EQ(validation, 2U);
  }
}
TEST_F(VisionTrainingTail, RejectsDroppingTheEntireTrainingDataset) {
  auto recipe = Recipe();
  recipe.batch_size = 6;
  recipe.drop_last_training_batch = true;
  t::TrainRequest request;
  request.recipe = recipe;
  request.output = root / "empty";
  EXPECT_THROW(t::train_vision(request), InvalidArgument);
  EXPECT_FALSE(std::filesystem::exists(request.output));
}
std::shared_ptr<optim::SgdOptimizerAdapter> ScheduleOptimizer(double rate) {
  std::vector<optim::SgdParameterGroup> groups;
  for (const auto* id : {"decay.base", "no_decay.base", "bias.base"}) {
    optim::SgdParameterGroup group;
    group.group_id = id;
    group.options.learning_rate = rate;
    group.parameters.push_back(
        {.parameter_id = id,
         .parameter = torch::zeros({1}).set_requires_grad(true)});
    groups.push_back(std::move(group));
  }
  return std::make_shared<optim::SgdOptimizerAdapter>("optimizer.vision",
                                                       std::move(groups));
}
training::FileCheckpointStoreOptions ScheduleStoreOptions() {
  training::FileCheckpointStoreOptions result;
  result.manifest_limits.max_manifest_bytes = 8U * 1024U * 1024U;
  result.manifest_limits.max_nodes = 262144U;
  result.manifest_limits.max_total_string_bytes = 8U * 1024U * 1024U;
  return result;
}
void ExpectSavedSchedule(const std::filesystem::path& checkpoint,
                         const t::RecipeSpec& recipe, std::uint64_t updates,
                         std::uint64_t completed, double expected_factor) {
  auto options = recipe.scheduler;
  options.total_updates = updates;
  auto scheduler = std::make_shared<t::WarmupCosineLrScheduler>(
      ScheduleOptimizer(recipe.optimizer.learning_rate), options);
  training::FileCheckpointStore store(checkpoint, ScheduleStoreOptions());
  training::SchedulerAdapter adapter(scheduler);
  ASSERT_NO_THROW(adapter.load_state(
      store.reader_for(adapter.participant_id()), RestorePolicy::exact_only));
  EXPECT_EQ(scheduler->completed_steps(), completed);
  const auto rates = scheduler->learning_rates();
  ASSERT_EQ(rates.size(), 3U);
  for (const auto rate : rates)
    EXPECT_NEAR(rate, recipe.optimizer.learning_rate * expected_factor, 1e-14);
}
TEST_F(VisionTrainingTail, SchedulerMatchesActualAccumulationPolicy) {
  using Tail = training::AccumulationTailPolicy;
  const std::pair<Tail, std::uint64_t> cases[]{
      {Tail::flush, 6}, {Tail::drop, 4}, {Tail::carry, 5}};
  t::TrainRequest request;
  request.recipe = Recipe();
  request.recipe.validation.reset();
  request.recipe.batch_size = 1;
  request.recipe.epochs = 2;
  request.recipe.accumulate_steps = 2;
  request.recipe.scheduler.warmup_updates = 1;
  request.recipe.scheduler.warmup_start_factor = 0.25;
  request.recipe.scheduler.final_factor = 0.2;
  for (const auto [tail, updates] : cases) {
    SCOPED_TRACE(updates);
    request.recipe.accumulation_tail = tail;
    request.output = root / ("update-plan-" + std::to_string(updates));
    const auto outcome = t::train_vision(request);
    ASSERT_EQ(outcome.fit.global_step, updates);
    ExpectSavedSchedule(outcome.last_checkpoint, request.recipe, updates,
                        updates, 0.2);
  }
  request.recipe.batch_size = 2;
  request.recipe.drop_last_training_batch = true;
  for (const auto tail : {Tail::flush, Tail::drop, Tail::carry}) {
    request.recipe.accumulation_tail = tail;
    request.output = root / ("divisible-plan-" +
                             std::to_string(static_cast<int>(tail)));
    const auto outcome = t::train_vision(request);
    ASSERT_EQ(outcome.fit.global_step, 2U);
    ExpectSavedSchedule(outcome.last_checkpoint, request.recipe, 2, 2, 0.2);
  }
}
TEST(VisionUpdatePlan, MatchesIndependentMicroBatchSimulation) {
  using Tail = training::AccumulationTailPolicy;
  for (std::uint64_t batches = 1; batches <= 12; ++batches) {
    for (std::uint64_t accumulation = 1; accumulation <= 8; ++accumulation) {
      for (std::uint64_t epochs = 1; epochs <= 5; ++epochs) {
        for (const auto tail : {Tail::flush, Tail::drop, Tail::carry}) {
          SCOPED_TRACE(::testing::Message()
                       << batches << '/' << accumulation << '/' << epochs
                       << '/' << static_cast<int>(tail));
          std::uint64_t pending = 0, updates = 0;
          for (std::uint64_t epoch = 0; epoch < epochs; ++epoch) {
            for (std::uint64_t batch = 0; batch < batches; ++batch) {
              if (++pending == accumulation) {
                ++updates;
                pending = 0;
              }
            }
            if (tail == Tail::flush && pending) ++updates;
            if (tail != Tail::carry) pending = 0;
          }
          if (updates)
            EXPECT_EQ(t::detail::planned_fixed_updates(batches, accumulation,
                                                       epochs, tail),
                      updates);
          else
            EXPECT_THROW(t::detail::planned_fixed_updates(batches, accumulation,
                                                           epochs, tail),
                         InvalidArgument);
        }
      }
    }
  }
}
TEST(VisionUpdatePlan, BoundsArithmeticAndUsesSamplerLengthWithoutDrawing) {
  using Tail = training::AccumulationTailPolicy;
  using t::detail::planned_fixed_updates;
  constexpr auto maximum = (std::numeric_limits<std::uint64_t>::max)();
  EXPECT_EQ(planned_fixed_updates(maximum, 2, 1, Tail::carry), maximum / 2);
  EXPECT_THROW(planned_fixed_updates(maximum, 2, 1, Tail::flush),
               ResourceExhausted);
  EXPECT_THROW(planned_fixed_updates(maximum / 2, 1, 2, Tail::drop),
               ResourceExhausted);
  EXPECT_THROW(planned_fixed_updates(2, 3, maximum, Tail::carry),
               ResourceExhausted);
  auto sampler = t::make_identity_sampler({0, 0, 0, 1, 1, 1}, 4, 2, 42);
  auto reference = t::make_identity_sampler({0, 0, 0, 1, 1, 1}, 4, 2, 42);
  EXPECT_EQ(sampler->size(), 8U);
  EXPECT_EQ(planned_fixed_updates(sampler->size() / 4, 1, 1, Tail::drop), 2U);
  EXPECT_EQ(sampler->save_state(), reference->save_state());
  EXPECT_EQ(sampler->indices(), reference->indices());
}
TEST_F(VisionTrainingTail, RejectsEmptyScheduleAndWarmupAtUpdateCount) {
  using Tail = training::AccumulationTailPolicy;
  t::TrainRequest request;
  request.recipe = Recipe();
  request.recipe.batch_size = 5;
  request.recipe.epochs = 2;
  request.recipe.accumulate_steps = 3;
  request.output = root / "invalid-schedule";
  bool model_started = false;
  request.phase_observer = [&](std::string_view phase) {
    model_started |= phase == "model.started";
  };
  for (const auto tail : {Tail::drop, Tail::carry}) {
    request.recipe.accumulation_tail = tail;
    EXPECT_THROW(t::train_vision(request), InvalidArgument);
  }
  request.recipe.accumulation_tail = Tail::flush;
  request.recipe.scheduler.warmup_updates = 2;
  EXPECT_THROW(t::train_vision(request), InvalidArgument);
  EXPECT_FALSE(model_started);
  EXPECT_FALSE(std::filesystem::exists(request.output));
  request.recipe.accumulation_tail = Tail::carry;
  request.recipe.epochs = 3;
  request.recipe.scheduler.warmup_updates = 0;
  EXPECT_EQ(t::train_vision(request).fit.global_step, 1U);
}
TEST_F(VisionTrainingTail, JpegBackendBindsRecipeDatasetAndDecodeCache) {
  auto recipe = Recipe();
  recipe.data.augmentation.multi_source.total_epochs = recipe.epochs;
  recipe.data.augmentation.multi_source.close_epochs = 0;
  const auto original = t::recipe_json(recipe);
  const auto identity = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("jpeg_backend"), std::string::npos);
  recipe.jpeg_backend = im::JpegDecodeBackend::libjpeg_turbo;
  if (!im::jpeg_decode_backend_available(recipe.jpeg_backend)) {
    EXPECT_THROW(t::check_recipe(recipe), InvalidArgument);
    return;
  }
  const auto roundtrip = t::parse_recipe(t::recipe_json(recipe), root);
  EXPECT_EQ(roundtrip.jpeg_backend, recipe.jpeg_backend);
  EXPECT_EQ(t::recipe_identity(roundtrip), t::recipe_identity(recipe));
  EXPECT_NE(identity, t::recipe_identity(recipe));
  const auto accelerated = t::load_vision_data(recipe);
  recipe.jpeg_backend = im::JpegDecodeBackend::stb;
  EXPECT_EQ(t::recipe_json(recipe), original);
  const auto standard = t::load_vision_data(recipe);
  EXPECT_NE(standard.training_identity, accelerated.training_identity);
  EXPECT_NE(standard.validation_identity, accelerated.validation_identity);
  // PNG still uses the same decoder under both explicit JPEG policies.
  EXPECT_TRUE(torch::equal(standard.training->get(0).image,
                           accelerated.training->get(0).image));
  const auto jpeg = std::filesystem::path(JYPPX_LIUDING_TEST_FIXTURE_ROOT) /
                    "data_image/jpeg_reference/baseline.jpg";
  t::ImageDecodeCache cache({.ram_bytes = 1U << 20U});
  im::ImageDecodeOptions o;
  o.channels = im::ImageChannels::rgb;
  const auto stb = cache.read(jpeg, o);
  o.jpeg_backend = im::JpegDecodeBackend::libjpeg_turbo;
  const auto turbo = cache.read(jpeg, o);
  EXPECT_EQ(cache.stats().misses, 2U);
  EXPECT_EQ(cache.stats().ram_hits, 0U);
  EXPECT_TRUE(torch::equal(turbo.tensor, cache.read(jpeg, o).tensor));
  EXPECT_EQ(cache.stats().ram_hits, 1U);
  EXPECT_EQ(stb.tensor.sizes(), turbo.tensor.sizes());
}
TEST_F(VisionTrainingTail, RejectsUnknownJpegBackendValues) {
  for (const auto* value : {"null", "1", "true", "[]", "\"auto\""}) {
    const auto json =
        std::string(
            R"({"model":{"architecture":"yolov8n"},"dataset":{"format":"coco","source":"a.json"},"jpeg_backend":)") +
        value + "}";
    EXPECT_THROW(t::parse_recipe(json, root), InvalidArgument);
  }
}
TEST_F(VisionTrainingTail,
       RtDetrInferenceValidationPublishesMetricsWithoutLoss) {
  auto recipe = Recipe();
  recipe.model.architecture = "rtdetr_resnet18_vd_coco72";
  recipe.data.letterbox.canvas = {256, 256};
  recipe.data.rtdetr.enabled = true;
  recipe.data.rtdetr.photometric_probability = 0;
  recipe.data.rtdetr.zoom_out_probability = 0;
  recipe.data.rtdetr.iou_crop_probability = 0;
  recipe.data.rtdetr.horizontal_flip_probability = 0;
  recipe.rtdetr_inference_validation = true;
  recipe.full_validation_metrics = true;
  recipe.evaluation = {
      .confidence = 0, .multi_label = true, .clip_boxes = false};
  recipe.epochs = 2;
  recipe.ema = true;
  recipe.drop_last_training_batch = true;
  std::size_t batches = 0, completed = 0;
  t::TrainRequest request;
  request.recipe = recipe;
  request.output = root / "rtdetr-inference";
  request.event_observer = [&](const training::CallbackEvent& event) {
    if (event.phase != training::CallbackPhase::validation) return;
    EXPECT_FALSE(event.metrics.contains("validation.loss"));
    if (event.kind == training::CallbackEventKind::batch_finished) ++batches;
    if (event.kind == training::CallbackEventKind::validation_finished) {
      ++completed;
      EXPECT_TRUE(event.metrics.contains("validation.map"));
      EXPECT_TRUE(event.metrics.contains("validation.ap50"));
    }
  };
  const auto result = t::train_vision(request);
  EXPECT_EQ(result.fit.completed_epochs, 2U);
  EXPECT_EQ(result.fit.global_step, 4U);
  EXPECT_EQ(batches, 4U);
  EXPECT_EQ(completed, 2U);
  J report;
  std::ifstream(request.output / "validation.json") >> report;
  EXPECT_EQ(report["execution"], "rtdetr.batched_inference/v1");
  EXPECT_EQ(report["images"], 3);
  EXPECT_EQ(report["metric_max_detections_per_image_class"], 100);
}
TEST_F(VisionTrainingTail,
       BestArtifactPolicyPreservesPeriodicAndLastCheckpoints) {
  auto recipe = Recipe();
  recipe.accumulate_steps = 2;
  recipe.accumulation_tail = training::AccumulationTailPolicy::flush;
  recipe.save_interval_epochs = 1;
  recipe.data.augmentation.multi_source.total_epochs = recipe.epochs;
  recipe.data.augmentation.multi_source.close_epochs = 0;
  const auto original = t::recipe_json(recipe), id = t::recipe_identity(recipe);
  EXPECT_EQ(original.find("save_best_checkpoint"), std::string::npos);
  recipe.save_best_checkpoint = false;
  const auto restored = t::parse_recipe(t::recipe_json(recipe), root);
  EXPECT_FALSE(restored.save_best_checkpoint);
  EXPECT_EQ(t::recipe_identity(restored), t::recipe_identity(recipe));
  EXPECT_NE(id, t::recipe_identity(recipe));
  for (bool best : {false, true}) {
    recipe.save_best_checkpoint = best;
    t::TrainRequest request;
    request.recipe = recipe;
    request.output = root / (best ? "with-best" : "without-best");
    const auto result = t::train_vision(request);
    EXPECT_EQ(result.fit.completed_epochs, 1U);
    EXPECT_EQ(result.fit.global_step, 2U);
    EXPECT_TRUE(
        std::filesystem::is_regular_file(request.output / "last.checkpoint"));
    EXPECT_TRUE(std::filesystem::is_regular_file(request.output /
                                                 "epoch-1.checkpoint"));
    EXPECT_EQ(std::filesystem::exists(request.output / "best.checkpoint"),
              best);
    EXPECT_EQ(std::filesystem::exists(request.output / "best.safetensors"),
              best);
    EXPECT_EQ(std::filesystem::exists(request.output / "best.json"), best);
    if (best) {
      J selection;
      std::ifstream(request.output / "best.json") >> selection;
      EXPECT_EQ(selection["evaluation_step"], result.fit.global_step);
      EXPECT_EQ(selection["checkpoint"]["resume_step"], result.fit.global_step);
    }
  }
  auto malformed = J::parse(original);
  malformed["save_best_checkpoint"] = 0;
  EXPECT_THROW(t::parse_recipe(malformed.dump(), root), InvalidArgument);
}
TEST_F(VisionTrainingTail, NoValidationPublishesOnlyLastWeights) {
  t::TrainRequest request;
  request.recipe = Recipe();
  request.recipe.validation.reset();
  request.recipe.accumulate_steps = 3;
  request.recipe.accumulation_tail = training::AccumulationTailPolicy::carry;
  request.output = root / "train-only";
  const auto result = t::train_vision(request);
  EXPECT_EQ(result.fit.status, training::FitStatus::completed);
  EXPECT_EQ(result.fit.global_step, 1U);
  EXPECT_TRUE(std::filesystem::is_regular_file(result.last_checkpoint));
  EXPECT_TRUE(
      std::filesystem::is_regular_file(request.output / "last.safetensors"));
  for (const auto* name : {"best.safetensors", "best.checkpoint", "best.json"})
    EXPECT_FALSE(std::filesystem::exists(request.output / name));
}
std::vector<char> ReadArtifact(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}
void ExpectSameWeights(const interop::SafeTensorsView& expected,
                       const interop::SafeTensorsView& actual) {
  ASSERT_EQ(expected.directory().tensors.size(),
            actual.directory().tensors.size());
  std::size_t differences = 0;
  std::string first_difference;
  for (std::size_t i = 0; i < expected.directory().tensors.size(); ++i) {
    const auto& left = expected.directory().tensors[i];
    const auto& right = actual.directory().tensors[i];
    ASSERT_EQ(left.name, right.name);
    ASSERT_EQ(left.dtype, right.dtype) << left.name;
    ASSERT_EQ(left.shape, right.shape) << left.name;
    if (!std::ranges::equal(expected.tensor_bytes(left.name),
                            actual.tensor_bytes(right.name))) {
      if (first_difference.empty()) first_difference = left.name;
      ++differences;
    }
  }
  EXPECT_EQ(differences, 0U) << "first different tensor: " << first_difference;
}
TEST_F(VisionTrainingTail, CarryScheduleAndWeightsMatchAcrossResume) {
  t::TrainRequest request;
  request.recipe = Recipe();
  request.recipe.validation.reset();
  request.recipe.batch_size = 1;
  request.recipe.epochs = 2;
  request.recipe.accumulate_steps = 2;
  request.recipe.accumulation_tail = training::AccumulationTailPolicy::carry;
  request.recipe.ema = true;
  request.recipe.scheduler.warmup_updates = 2;
  request.recipe.scheduler.warmup_start_factor = 0.25;
  request.recipe.scheduler.final_factor = 0.2;
  request.output = root / "continuous";
  ASSERT_EQ(t::train_vision(request).fit.global_step, 5U);

  const double next_factors[]{0.625, 1.0, 0.8, 0.4, 0.2};
  for (std::uint64_t step = 1; step <= 5; ++step) {
    SCOPED_TRACE(step);
    request.output = root / ("segment-" + std::to_string(step));
    request.pause_after_updates = step < 5 ? step : 0;
    const auto segment = t::train_vision(request);
    ASSERT_EQ(segment.fit.global_step, step);
    ASSERT_EQ(segment.fit.status, step < 5 ? training::FitStatus::paused
                                          : training::FitStatus::completed);
    ExpectSavedSchedule(segment.last_checkpoint, request.recipe, 5, step,
                        next_factors[step - 1]);
    request.resume = segment.last_checkpoint;
  }
  for (const auto* name : {"last.safetensors", "ema.safetensors"}) {
    const auto continuous = ReadArtifact(root / "continuous" / name);
    const auto segmented = ReadArtifact(request.output / name);
    ExpectSameWeights(
        interop::SafeTensorsView(std::as_bytes(std::span(continuous))),
        interop::SafeTensorsView(std::as_bytes(std::span(segmented))));
  }

  // Reproduce the previous scheduler participant in an otherwise identical
  // archive. The resume must fail at topology validation before processing data.
  const auto prior = root / "segment-2" / "last.checkpoint";
  const auto legacy_path = root / "legacy-schedule.checkpoint";
  {
    training::FileCheckpointStore source(prior, ScheduleStoreOptions());
    training::FileCheckpointStore legacy(legacy_path, ScheduleStoreOptions());
    auto options = request.recipe.scheduler;
    options.total_updates = 6;
    const auto scheduler = std::make_shared<t::WarmupCosineLrScheduler>(
        ScheduleOptimizer(request.recipe.optimizer.learning_rate), options);
    scheduler->step();
    scheduler->step();
    const training::SchedulerAdapter adapter(scheduler);
    legacy.begin(source.descriptor());
    for (const auto& participant : source.descriptor().participants) {
      auto& writer = legacy.writer_for(participant.participant_id);
      if (participant.participant_id == adapter.participant_id()) {
        adapter.save_state(writer);
        continue;
      }
      const auto& reader = source.reader_for(participant.participant_id);
      for (const auto& field : participant.fields)
        if (reader.contains(field.name))
          writer.write_blob(field.name,
                            reader.read_blob(field.name, field.max_bytes));
    }
    legacy.commit();
  }
  request.resume = legacy_path;
  request.output = root / "legacy-resume";
  bool updated = false;
  request.event_observer = [&](const training::CallbackEvent& event) {
    updated |= event.kind == training::CallbackEventKind::optimizer_step_finished;
  };
  try {
    static_cast<void>(t::train_vision(request));
    ADD_FAILURE() << "Legacy schedule resumed despite a changed update count";
  } catch (const CompatibilityError& error) {
    EXPECT_EQ(error.details().component, "optim.lr_scheduler");
    EXPECT_EQ(error.details().operation, "restore.topology");
  }
  EXPECT_FALSE(updated);
  EXPECT_FALSE(std::filesystem::exists(request.output / "last.checkpoint"));
}
TEST_F(VisionTrainingTail, CarryBestWeightsMatchEvaluatedState) {
  for (const bool ema : {false, true}) {
    SCOPED_TRACE(ema);
    const auto path = root / (ema ? "ema-best" : "raw-best");
    auto recipe = Recipe();
    recipe.batch_size = 1;
    recipe.accumulate_steps = 2;
    recipe.accumulation_tail = training::AccumulationTailPolicy::carry;
    recipe.data.augmentation.multi_source.close_epochs = 0;
    recipe.ema = ema;

    t::TrainRequest request;
    request.recipe = recipe;
    request.output = path / "reference";
    request.recipe.save_best_checkpoint = false;
    const auto reference = t::train_vision(request);
    ASSERT_EQ(reference.fit.global_step, 2U);
    const auto role_file = ema ? "ema.safetensors" : "last.safetensors";
    const auto reference_bytes = ReadArtifact(request.output / role_file);
    const interop::SafeTensorsView expected(
        std::as_bytes(std::span(reference_bytes)));

    request.recipe = recipe;
    request.recipe.epochs = 2;
    request.output = path / "paused";
    request.pause_after_updates = 3;
    std::vector<std::uint64_t> evaluation_steps, checkpoint_steps;
    std::vector<double> validation_losses;
    request.event_observer = [&](const training::CallbackEvent& event) {
      if (event.kind == training::CallbackEventKind::validation_finished) {
        evaluation_steps.push_back(event.global_step);
        validation_losses.push_back(event.metrics.at("validation.loss"));
      }
      if (event.kind == training::CallbackEventKind::checkpoint_committed)
        checkpoint_steps.push_back(event.global_step);
    };
    const auto paused = t::train_vision(request);
    ASSERT_EQ(paused.fit.status, training::FitStatus::paused);
    EXPECT_EQ(paused.fit.global_step, 3U);
    EXPECT_EQ(evaluation_steps, std::vector<std::uint64_t>{2U});
    EXPECT_EQ(checkpoint_steps, std::vector<std::uint64_t>{3U});
    ASSERT_EQ(validation_losses.size(), 1U);
    EXPECT_DOUBLE_EQ(validation_losses.front(),
                     reference.fit.validation_metrics.at("validation.loss"));

    const auto best_bytes = ReadArtifact(request.output / "best.safetensors");
    const interop::SafeTensorsView best(std::as_bytes(std::span(best_bytes)));
    const auto later_bytes = ReadArtifact(request.output / role_file);
    const interop::SafeTensorsView later(std::as_bytes(std::span(later_bytes)));
    EXPECT_TRUE(std::ranges::any_of(expected.directory().tensors,
                                    [&](const auto& tensor) {
                                      return !std::ranges::equal(
                                          expected.tensor_bytes(tensor.name),
                                          later.tensor_bytes(tensor.name));
                                    }));
    ExpectSameWeights(expected, best);
    EXPECT_EQ(best.directory().metadata.at("evaluation_step"), "2");
    J selection;
    std::ifstream(request.output / "best.json") >> selection;
    EXPECT_EQ(selection["evaluation_epoch"], 0);
    EXPECT_EQ(selection["evaluation_step"], 2);
    EXPECT_EQ(selection["metric"], "validation.loss");
    EXPECT_DOUBLE_EQ(selection["value"].get<double>(),
                     validation_losses.front());
    EXPECT_EQ(selection["checkpoint"]["resume_step"], 3);
    EXPECT_EQ(selection["weights"]["role"], ema ? "ema" : "raw");
    EXPECT_EQ(selection["weights"]["sha256"],
              sha256_hex(std::as_bytes(std::span(best_bytes))));

    request.event_observer = {};
    request.pause_after_updates = 4;
    request.resume = paused.last_checkpoint;
    request.output = path / "resume-last";
    ASSERT_EQ(t::train_vision(request).fit.global_step, 4U);
    const auto resumed_reference = ReadArtifact(request.output / role_file);
    request.resume = path / "paused" / "best.checkpoint";
    request.output = path / "resume-best";
    ASSERT_EQ(t::train_vision(request).fit.global_step, 4U);
    EXPECT_FALSE(std::filesystem::exists(request.output / "best.json"));
    const auto resumed_best = ReadArtifact(request.output / role_file);
    ExpectSameWeights(
        interop::SafeTensorsView(std::as_bytes(std::span(resumed_reference))),
        interop::SafeTensorsView(std::as_bytes(std::span(resumed_best))));
  }
}
TEST_F(VisionTrainingTail,
       CarryPreservesBestWithNoSafeCheckpointForSeveralEpochs) {
  auto recipe = Recipe();
  recipe.batch_size = 1;
  recipe.accumulate_steps = 16;
  recipe.accumulation_tail = training::AccumulationTailPolicy::carry;
  recipe.epochs = 4;
  recipe.ema = true;

  t::TrainRequest request;
  request.recipe = recipe;
  request.output = root / "deferred-best";
  J deferred_best;
  request.event_observer = [&](const training::CallbackEvent& event) {
    if (event.kind == training::CallbackEventKind::checkpoint_committed &&
        deferred_best.is_null())
      std::ifstream(request.output / "best.json") >> deferred_best;
  };
  ASSERT_EQ(t::train_vision(request).fit.global_step, 1U);
  EXPECT_EQ(deferred_best.at("evaluation_epoch"), 0);
  EXPECT_EQ(deferred_best.at("evaluation_step"), 0);
  EXPECT_EQ(deferred_best.at("checkpoint").at("resume_step"), 1);

  request.output = root / "early-stop";
  request.recipe.early_stopping_patience = 1;
  request.event_observer = {};
  const auto stopped = t::train_vision(request);
  EXPECT_EQ(stopped.fit.status, training::FitStatus::stopped);
  EXPECT_EQ(stopped.fit.global_step, 0U);
  J stopped_best;
  std::ifstream(request.output / "best.json") >> stopped_best;
  EXPECT_EQ(stopped_best.at("evaluation_epoch"), 0);
  EXPECT_EQ(stopped_best.at("evaluation_step"), 0);
  EXPECT_TRUE(stopped_best.at("checkpoint").is_null());
  EXPECT_TRUE(std::filesystem::is_regular_file(stopped.last_checkpoint));
  EXPECT_FALSE(std::filesystem::exists(request.output / "best.checkpoint"));

  request.output = root / "cancelled";
  request.recipe.early_stopping_patience = 0;
  std::stop_source stop;
  request.stop = stop.get_token();
  request.event_observer = [&](const training::CallbackEvent& event) {
    if (event.kind == training::CallbackEventKind::epoch_finished)
      stop.request_stop();
  };
  const auto cancelled = t::train_vision(request);
  EXPECT_EQ(cancelled.fit.status, training::FitStatus::cancelled);
  EXPECT_EQ(cancelled.fit.global_step, 0U);
  J cancelled_best;
  std::ifstream(request.output / "best.json") >> cancelled_best;
  EXPECT_EQ(cancelled_best.at("weights"), stopped_best.at("weights"));
  EXPECT_TRUE(cancelled_best.at("checkpoint").is_null());
  EXPECT_TRUE(std::filesystem::is_regular_file(cancelled.last_checkpoint));
}
TEST_F(VisionTrainingTail, BestArtifactWriteFailuresAreReported) {
  for (const bool block_checkpoint : {false, true}) {
    SCOPED_TRACE(block_checkpoint);
    t::TrainRequest request;
    request.recipe = Recipe();
    request.recipe.accumulate_steps = 3;
    request.recipe.accumulation_tail = training::AccumulationTailPolicy::carry;
    request.output =
        root / (block_checkpoint ? "block-checkpoint" : "block-weights");
    const auto blocked =
        request.output /
        (block_checkpoint ? "best.checkpoint" : "best.safetensors");
    const auto block_event =
        block_checkpoint ? training::CallbackEventKind::checkpoint_started
                         : training::CallbackEventKind::epoch_finished;
    std::size_t failed = 0, committed = 0, blocked_writes = 0;
    request.event_observer = [&](const training::CallbackEvent& event) {
      if (event.kind == block_event) {
        std::filesystem::create_directory(blocked);
        std::ofstream(blocked / "sentinel") << "keep";
        ++blocked_writes;
      }
      if (event.kind == training::CallbackEventKind::checkpoint_failed)
        ++failed;
      if (event.kind == training::CallbackEventKind::checkpoint_committed)
        ++committed;
    };
    EXPECT_THROW(t::train_vision(request), std::exception);
    EXPECT_EQ(blocked_writes, 1U);
    EXPECT_EQ(failed, block_checkpoint ? 1U : 0U);
    EXPECT_EQ(committed, 0U);
    EXPECT_TRUE(std::filesystem::is_regular_file(blocked / "sentinel"));
    for (const auto& entry : std::filesystem::directory_iterator(request.output))
      EXPECT_FALSE(entry.path().filename().string().starts_with(
          "best.safetensors.pending-"));
    if (block_checkpoint) {
      J selection;
      std::ifstream(request.output / "best.json") >> selection;
      EXPECT_EQ(selection.at("evaluation_step"), 1);
      EXPECT_TRUE(selection.at("checkpoint").is_null());
      EXPECT_TRUE(std::filesystem::is_regular_file(request.output /
                                                  "best.safetensors"));
    } else {
      EXPECT_FALSE(std::filesystem::exists(request.output / "best.json"));
      EXPECT_FALSE(std::filesystem::exists(request.output / "best.checkpoint"));
    }
  }
}
TEST_F(VisionTrainingTail, FinalCheckpointFailureStopsArtifactPublication) {
  t::TrainRequest request;
  request.recipe = Recipe();
  request.recipe.validation.reset();
  request.recipe.ema = true;
  request.pause_after_updates = 1;
  request.output = root / "block-final-checkpoint";
  const auto blocked = request.output / "last.checkpoint";
  bool reached_final_save = false;
  request.phase_observer = [&](std::string_view phase) {
    if (phase != "final_artifacts.started") return;
    reached_final_save = true;
    std::filesystem::create_directory(blocked);
    std::ofstream(blocked / "sentinel") << "keep";
  };
  EXPECT_THROW(t::train_vision(request), std::exception);
  ASSERT_TRUE(reached_final_save);
  const auto sentinel = ReadArtifact(blocked / "sentinel");
  EXPECT_EQ(std::string(sentinel.begin(), sentinel.end()), "keep");
  for (const auto* name : {"training.json", "weights.json", "last.safetensors",
                           "ema.safetensors"}) {
    EXPECT_FALSE(std::filesystem::exists(request.output / name)) << name;
  }
}
TEST_F(VisionTrainingTail, YoloDetectionValidationKeepsLossAndMetricsWithEma) {
  auto recipe = Recipe();
  recipe.model.architecture = "yolo26n";
  recipe.yolo_detection_validation = true;
  recipe.full_validation_metrics = true;
  recipe.epochs = 2;
  recipe.ema = true;
  recipe.drop_last_training_batch = true;
  recipe.selection_metric = "validation.loss";
  recipe.selection_maximize = false;
  recipe.data.augmentation.multi_source.total_epochs = 2;
  recipe.data.augmentation.multi_source.close_epochs = 0;
  std::size_t batches = 0, completed = 0;
  t::TrainRequest request;
  request.recipe = recipe;
  request.output = root / "yolo-batched";
  request.event_observer = [&](const training::CallbackEvent& event) {
    if (event.phase != training::CallbackPhase::validation) return;
    if (event.kind == training::CallbackEventKind::batch_finished) ++batches;
    if (event.kind == training::CallbackEventKind::validation_finished) {
      ++completed;
      EXPECT_TRUE(event.metrics.contains("validation.map"));
      EXPECT_TRUE(event.metrics.contains("validation.ap50"));
      ASSERT_TRUE(event.metrics.contains("validation.loss"));
      EXPECT_TRUE(std::isfinite(event.metrics.at("validation.loss")));
    }
  };
  const auto result = t::train_vision(request);
  EXPECT_EQ(result.fit.completed_epochs, 2U);
  EXPECT_EQ(result.fit.global_step, 4U);
  EXPECT_EQ(batches, 4U);
  EXPECT_EQ(completed, 2U);
  J report;
  std::ifstream(request.output / "validation.json") >> report;
  EXPECT_EQ(report["execution"], "yolo.batched_loss_and_inference/v1");
  EXPECT_EQ(report["images"], 3);
  EXPECT_EQ(report["coco_metrics"].size(), 12U);
  EXPECT_TRUE(
      std::filesystem::is_regular_file(request.output / "best.checkpoint"));
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
