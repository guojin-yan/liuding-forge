// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include <jyppx/liuding/foundation/random.hpp>
#include <jyppx/liuding/foundation/sha256.hpp>
#include <jyppx/liuding/vision/tasks/data/preparation.hpp>
#include <jyppx/liuding/vision/tasks/task.hpp>
#include <jyppx/liuding/vision/tasks/workflow/recipe.hpp>

#include <torch/cuda.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <map>
#include <numeric>
#include <tuple>

namespace jyppx::liuding::vision::tests {
namespace {
namespace im = data::image;
namespace t = tasks;

class PipelineState final : public StateReader, public StateWriter {
 public:
  explicit PipelineState(StateManifest manifest)
      : manifest_(std::move(manifest)) {}
  const StateManifest& manifest() const noexcept override { return manifest_; }
  bool contains(std::string_view name) const override {
    return blobs_.contains(std::string(name));
  }
  std::span<const std::byte> read_blob(std::string_view name,
                                       std::uint64_t maximum) const override {
    const auto& bytes = blobs_.at(std::string(name));
    if (bytes.size() > maximum) throw std::runtime_error("state byte limit");
    return bytes;
  }
  void write_blob(std::string_view name,
                  std::span<const std::byte> bytes) override {
    blobs_[std::string(name)] = {bytes.begin(), bytes.end()};
  }

 private:
  StateManifest manifest_;
  std::map<std::string, std::vector<std::byte>> blobs_;
};

class VisionDataPreparation : public ::testing::Test {
 protected:
  std::filesystem::path root;
  std::shared_ptr<im::ImageDataset> dataset;
  void SetUp() override {
    torch::set_num_threads(1);
    root = std::filesystem::temp_directory_path() /
           ("liuding-numeric-" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directory(root);
    im::AnnotationIndex index;
    index.categories = {{.source_id = 1, .name = "object"}};
    for (int i = 0; i < 4; ++i) {
      const auto file = std::to_string(i) + ".png";
      std::ofstream(root / file) << "deterministic-reader-fixture";
      index.images.push_back(
          {.source_image_id = i + 1,
           .image_path = file,
           .width = 32,
           .height = 32,
           .objects = {{.source_id = i + 1,
                        .category = 0,
                        .box = im::ImageBox{1, 2, 12, 20}}}});
    }
    im::ImageDatasetOptions decode;
    decode.image_reader = [](const std::filesystem::path& path,
                             const im::ImageDecodeOptions&, std::stop_token) {
      im::DecodedImage out;
      out.tensor = Pixels(std::stoi(path.stem().string()));
      out.width = out.height = 32;
      out.channels = 3;
      return out;
    };
    dataset =
        std::make_shared<im::ImageDataset>(root, std::move(index), decode);
  }
  void TearDown() override {
    dataset.reset();
    std::error_code error;
    std::filesystem::remove_all(root, error);
  }
  static Tensor Pixels(int index) {
    return (torch::arange(3 * 32 * 32, torch::kInt64) + index)
        .remainder(256)
        .to(torch::kUInt8)
        .view({3, 32, 32});
  }
  t::YoloDataOptions Options(bool deferred) {
    t::YoloDataOptions o;
    o.num_classes = 1;
    o.letterbox.canvas = {32, 32};
    o.numeric_on_consumer = deferred;
    o.normalization_mean = {.1, .2, .3};
    o.normalization_std = {.5, .25, .125};
    return o;
  }
  data::DataPipelineOptions Pipeline(std::size_t workers, Device device) {
    data::DataPipelineOptions p;
    p.pipeline_id = "vision.numeric";
    p.dataset_version = "fixture/v1";
    p.batch_size = 2;
    p.num_workers = workers;
    p.memory.target_device = device;
    p.memory.pin_memory = device.is_cuda();
    p.memory.non_blocking = device.is_cuda();
    return p;
  }
  void CheckDelivery(Device device) {
    for (const auto workers : {0U, 2U}) {
      auto p = Pipeline(workers, device);
      auto original = t::make_yolo_data_pipeline(dataset, p, Options(false));
      auto deferred = t::make_yolo_data_pipeline(dataset, p, Options(true));
      original->set_epoch(3);
      deferred->set_epoch(3);
      auto a = original->next(), b = deferred->next();
      ASSERT_TRUE(a);
      ASSERT_TRUE(b);
      ASSERT_TRUE(b->transformed_memory);
      const auto old = im::image_batch_from_value(a->value);
      const auto batch = im::image_batch_from_value(b->value);
      EXPECT_EQ(batch.images.device().type(), device.type());
      EXPECT_EQ(batch.pixels.dtype, torch::kFloat32);
      EXPECT_TRUE(torch::allclose(batch.images, old.images, 1e-6, 1e-7));
      auto expected =
          torch::stack({Pixels(0), Pixels(1)}).to(device).to(torch::kFloat32) /
          255.;
      const auto mean =
          torch::tensor({.1F, .2F, .3F}, expected.options()).view({1, 3, 1, 1});
      const auto std = torch::tensor({.5F, .25F, .125F}, expected.options())
                           .view({1, 3, 1, 1});
      EXPECT_TRUE(
          torch::allclose(batch.images, (expected - mean) / std, 1e-6, 1e-7));
      EXPECT_EQ(a->memory.tensor_bytes - b->memory.tensor_bytes,
                2U * 3U * 32U * 32U * 3U);
      EXPECT_EQ(b->transformed_memory->tensor_bytes, a->memory.tensor_bytes);
      EXPECT_TRUE(torch::equal(t::build_yolo_targets(batch, Options(true)),
                               t::build_yolo_targets(old, Options(false))));
      ASSERT_EQ(batch.items.size(), 2U);
      EXPECT_EQ(batch.items[1].key.id, "1.png");
      EXPECT_EQ(batch.items[1].annotation->objects[0].box->x_max, 12);
      PipelineState saved(deferred->describe_state());
      deferred->save_state(saved);
      auto resumed = t::make_yolo_data_pipeline(dataset, p, Options(true));
      resumed->load_state(saved, RestorePolicy::exact_only);
      const auto next = deferred->next(), replay = resumed->next();
      ASSERT_TRUE(next);
      ASSERT_TRUE(replay);
      EXPECT_EQ(next->sample_ids, replay->sample_ids);
      EXPECT_TRUE(
          torch::equal(im::image_batch_from_value(next->value).images,
                       im::image_batch_from_value(replay->value).images));
      EXPECT_THROW(original->load_state(saved, RestorePolicy::exact_only),
                   CompatibilityError);
    }
  }
};

TEST_F(VisionDataPreparation, DeferredNumericCpuPreservesTargetsAndResume) {
  CheckDelivery(Device(torch::kCPU));
}
TEST_F(VisionDataPreparation, DeferredNumericCudaPreservesTargetsAndResume) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "CUDA runtime unavailable";
  CheckDelivery(Device(torch::kCUDA, 0));
}
TEST_F(VisionDataPreparation,
       DeferredNumericRejectsConflictingHookAndOutputBudget) {
  auto p = Pipeline(0, Device(torch::kCPU));
  p.consumer_transform = data::BatchConsumerTransform{
      .id = "caller",
      .apply = [](const c10::IValue& v, const data::BatchConsumerContext&,
                  std::stop_token) { return v; }};
  EXPECT_THROW(t::make_yolo_data_pipeline(dataset, p, Options(true)),
               InvalidArgument);
  p.consumer_transform.reset();
  p.memory.max_bytes = 10000;
  auto pipeline = t::make_yolo_data_pipeline(dataset, p, Options(true));
  pipeline->set_epoch(0);
  EXPECT_THROW(pipeline->next(), ResourceExhausted);
  EXPECT_EQ(pipeline->state().next_cursor, 0U);
}
TEST_F(VisionDataPreparation, StandalonePreparationRemainsNormalized) {
  const std::array samples{dataset->get(0)};
  const std::array keys{im::ImageBatchKey{.id = "0.png"}};
  const auto original = t::prepare_yolo_batch(samples, keys, Options(false));
  const auto deferred = t::prepare_yolo_batch(samples, keys, Options(true));
  EXPECT_EQ(deferred.images.scalar_type(), torch::kFloat32);
  EXPECT_TRUE(torch::equal(original.images, deferred.images));
  std::stop_source stopped;
  stopped.request_stop();
  EXPECT_THROW(
      t::prepare_yolo_batch(samples, keys, Options(true), stopped.get_token()),
      Cancelled);
}

TEST(VisionDataPreparationRecipe,
     NumericStageAndTransferRoundTripBindIdentity) {
  t::RecipeSpec r;
  r.training.source = std::filesystem::absolute("annotations.json");
  const auto original = t::recipe_json(r);
  const auto identity = t::recipe_identity(r);
  const auto data_id = t::yolo_data_identity(r.data);
  r.data.numeric_on_consumer = true;
  r.non_blocking_transfer = true;
  auto restored =
      t::parse_recipe(t::recipe_json(r), std::filesystem::current_path());
  EXPECT_TRUE(restored.data.numeric_on_consumer);
  EXPECT_TRUE(restored.non_blocking_transfer);
  EXPECT_NE(identity, t::recipe_identity(r));
  EXPECT_NE(data_id, t::yolo_data_identity(r.data));
  EXPECT_EQ(t::recipe_identity(r), t::recipe_identity(restored));
  r.data.numeric_on_consumer = false;
  r.non_blocking_transfer = false;
  EXPECT_EQ(t::recipe_json(r), original);
  for (const auto* invalid : {"\"other\"", "true", "0", "null"}) {
    EXPECT_THROW(
        t::parse_recipe(
            std::string(
                R"({"model":{"architecture":"yolo26n"},"dataset":{"format":"coco","source":"a.json"},"preprocessing":{"numeric_stage":)") +
                invalid + "}}",
            std::filesystem::current_path()),
        InvalidArgument);
  }
  for (const auto* invalid : {"1", "\"true\"", "null"}) {
    EXPECT_THROW(
        t::parse_recipe(
            std::string(
                R"({"model":{"architecture":"yolo26n"},"dataset":{"format":"coco","source":"a.json"},"non_blocking_transfer":)") +
                invalid + "}",
            std::filesystem::current_path()),
        InvalidArgument);
  }
}

void CheckClassificationMix(Device device) {
  using I = std::int64_t;
  torch::set_num_threads(1);
  const auto categories = std::make_shared<const std::vector<im::VisionCategory>>(
      std::vector<im::VisionCategory>{{.source_id = 1, .name = "a"},
                                      {.source_id = 2, .name = "b"},
                                      {.source_id = 3, .name = "c"}});
  for (const I count : {1, 4}) {
    std::vector<im::VisionSample> samples;
    std::vector<im::ImageBatchKey> keys;
    std::string lineage;
    for (I i = 0; i < count; ++i) {
      im::VisionSample sample;
      sample.image = torch::full({3, 5, 7}, i, torch::kUInt8);
      sample.width = 7;
      sample.height = 5;
      sample.image_path = std::to_string(i) + ".png";
      sample.labels = {static_cast<std::size_t>(i % 3)};
      sample.label_categories = categories;
      keys.push_back({.id = sample.image_path, .occurrence = 9});
      lineage += sample.image_path + ":9;";
      samples.push_back(std::move(sample));
    }
    const auto digest = sha256_hex(std::as_bytes(std::span(lineage)));
    const auto batch = im::collate_images(samples, keys);
    data::BatchEnvelope envelope;
    envelope.value = im::image_batch_value(batch);
    const auto labels = batch.labels.to(device);
    const std::optional<c10::IValue> target{labels};
    const auto original_labels = labels.clone();
    for (bool strided : {false, true}) {
      // Evaluate the task step with an actual non-contiguous invocation.
      auto base = torch::arange(count * 3 * 5 * 7, torch::kFloat32)
                      .view({count, 3, 7, 5})
                      .transpose(2, 3)
                      .to(device) /
                  512;
      if (!strided) base = base.contiguous();
      ASSERT_EQ(base.is_contiguous(), !strided);
      for (const auto& [mixup, cutmix, phase] :
           {std::tuple{0., 0., training::StepPhase::training},
            std::tuple{1., 0., training::StepPhase::training},
            std::tuple{0., 1., training::StepPhase::training},
            std::tuple{1., 1., training::StepPhase::training},
            std::tuple{1., 1., training::StepPhase::validation}}) {
        SCOPED_TRACE(::testing::Message()
                     << count << ' ' << strided << ' ' << mixup << ' ' << cutmix
                     << ' ' << static_cast<int>(phase));
        const t::ClassificationAugmentationOptions options{
            .mixup_probability = mixup, .cutmix_probability = cutmix};
        const auto identity = t::classification_augmentation_identity(options);
        training::StepContext context{.phase = phase, .epoch = 3};
        const auto images = base.detach().clone().requires_grad_(true);
        const auto reference = base.detach().clone().requires_grad_(true);
        auto mixed = reference;
        auto expected_target = labels;
        if (phase == training::StepPhase::training && (mixup || cutmix)) {
          // Reconstruct the original counter-based draw and full-batch gather.
          const auto random_at = [&](std::uint64_t sequence) {
            return im::SampleRandom(
                {.dataset_id = identity,
                 .sample_id = digest,
                 .transform_id = "classification-batch-mix/v1",
                 .seed = 73,
                 .epoch = context.epoch,
                 .occurrence = sequence});
          };
          I x = 0, y = 0, w = 0, h = 0;
          double fraction = 0;
          bool edge = false;
          for (; context.batch_sequence < 64; ++context.batch_sequence) {
            const auto random = random_at(context.batch_sequence);
            fraction = .35 + .3 * random.unit(2);
            w = static_cast<I>(7 * std::sqrt(1 - fraction));
            h = static_cast<I>(5 * std::sqrt(1 - fraction));
            x = random.bounded(7 - w + 1, 3);
            y = random.bounded(5 - h + 1, 4);
            edge = x == 0 || y == 0 || x + w == 7 || y + h == 5;
            if (!cutmix || edge) break;
          }
          ASSERT_TRUE(!cutmix || edge);
          const auto random = random_at(context.batch_sequence);
          std::vector<I> order(static_cast<std::size_t>(count));
          std::iota(order.begin(), order.end(), 0);
          for (I i = count; i > 1; --i)
            std::swap(order[i - 1], order[random.bounded(i, 10 + i)]);
          const auto partners = torch::tensor(order, torch::kInt64).to(device);
          const auto shuffled = reference.index_select(0, partners);
          if (cutmix) {
            mixed = reference.clone();
            mixed.slice(2, y, y + h)
                .slice(3, x, x + w)
                .copy_(shuffled.slice(2, y, y + h).slice(3, x, x + w));
            fraction = 1. - static_cast<double>(w * h) / 35;
          } else {
            mixed = reference * fraction + shuffled * (1 - fraction);
          }
          const auto one_hot = torch::zeros(
              {count, 3}, torch::TensorOptions().device(device).dtype(torch::kFloat32))
                                   .scatter_(1, labels.view({count, 1}), 1.);
          expected_target = one_hot * fraction +
                            one_hot.index_select(0, partners) * (1 - fraction);
        }
        const auto weights = torch::arange(9, torch::kFloat32)
                                 .view({3, 3}).to(device).requires_grad_(true);
        const auto expected_weights = weights.detach().clone().requires_grad_(true);
        Tensor invocation_images;
        auto model = nn::adapt_module(
            std::make_shared<torch::nn::Module>(),
            nn::ModelInvoker([&](const nn::Invocation& invocation) {
              invocation_images = invocation.positional.front().toTensor();
              return invocation_images.mean({2, 3}).matmul(weights);
            }),
            {.positional = {ValueSchema::tensor()}}, ValueSchema::tensor());
        const nn::Invocation invocation{{images}, {}};
        const auto rng_before = core::get_rng_state(device.is_cuda());
        const auto output = t::make_augmented_classification_step(3, options, 73)(
            {model, envelope, invocation, target, context});
        const auto rng_after = core::get_rng_state(device.is_cuda());
        ASSERT_EQ(output.sample_count, count);
        ASSERT_TRUE(output.prediction.has_value());
        const auto expected_logits = mixed.mean({2, 3}).matmul(expected_weights);
        const auto expected_loss = t::classification_loss(expected_logits, expected_target);
        EXPECT_TRUE(torch::equal(invocation_images, mixed));
        EXPECT_TRUE(torch::equal(output.prediction->value.toTensor(), expected_logits));
        EXPECT_TRUE(torch::equal(output.loss, expected_loss));
        output.loss.backward();
        expected_loss.backward();
        EXPECT_TRUE(torch::equal(weights.grad(), expected_weights.grad()));
        EXPECT_TRUE(torch::equal(images.grad(), reference.grad()));
        EXPECT_TRUE(torch::equal(images, base));
        EXPECT_TRUE(torch::equal(labels, original_labels));
        EXPECT_TRUE(torch::equal(rng_before.cpu, rng_after.cpu));
        ASSERT_EQ(rng_before.cuda.size(), rng_after.cuda.size());
        for (std::size_t i = 0; i < rng_before.cuda.size(); ++i)
          EXPECT_TRUE(torch::equal(rng_before.cuda[i], rng_after.cuda[i]));
      }
    }
  }
}

TEST(VisionClassificationMix, CpuMatchesOriginalBatchAndGradients) {
  CheckClassificationMix(torch::kCPU);
}

TEST(VisionClassificationMix, GpuMatchesOriginalBatchAndGradients) {
  if (!torch::cuda::is_available()) GTEST_SKIP() << "GPU runtime unavailable";
  CheckClassificationMix(Device(torch::kCUDA, 0));
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
