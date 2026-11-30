// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#include "../../../src/jyppx/liuding/vision/tasks/workflow/ordered_content_hashes.hpp"

#include <jyppx/liuding/vision/tasks/workflow/suite.hpp>

#include <chrono>
#include <fstream>
#include <gtest/gtest.h>
#include <stop_token>

namespace jyppx::liuding::vision::tests {
namespace {
namespace fs = std::filesystem;
using tasks::detail::OrderedContentHashes;

TEST(VisionContentHash, BoundedWindowsPreserveOrderAndPoolReuse) {
  for (std::size_t workers : {1, 2, 4}) {
    OrderedContentHashes hashes(workers);
    for (std::size_t count : {0, 1, 63, 64, 65, 129, 1025}) {
      std::size_t next = 0;
      hashes.Run(
          count,
          [](auto i) {
            if (i % 7 == 0) std::this_thread::yield();
            return std::to_string(i);
          },
          [&](auto i, const auto& digest) {
            EXPECT_EQ(i, next++);
            EXPECT_EQ(digest, std::to_string(i));
          });
      EXPECT_EQ(next, count);
    }
  }
  EXPECT_THROW(OrderedContentHashes(0), std::invalid_argument);
  EXPECT_THROW(OrderedContentHashes(5), std::invalid_argument);
}

TEST(VisionContentHash, PropagatesFirstOrderedErrorAndJoinsOnConsumerError) {
  for (std::size_t workers : {2, 4}) {
    std::atomic_size_t active = 0;
    std::size_t consumed = 0;
    try {
      OrderedContentHashes hashes(workers);
      hashes.Run(
          256,
          [&](auto i) -> std::string {
            ++active;
            struct End {
              std::atomic_size_t& count;
              ~End() { --count; }
            } end{active};
            if (i == 1) std::this_thread::yield();
            if (i == 1 || i == 62) throw std::runtime_error(std::to_string(i));
            return std::to_string(i);
          },
          [&](auto, const auto&) { ++consumed; });
      FAIL() << "Missing compute error";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string(error.what()), "1");
    }
    EXPECT_EQ(consumed, 1);
    EXPECT_EQ(active, 0);
    try {
      OrderedContentHashes hashes(workers);
      hashes.Run(
          1024, [](auto i) { return std::to_string(i); },
          [](auto, const auto&) { throw std::runtime_error("consumer"); });
      FAIL() << "Missing consumer error";
    } catch (const std::runtime_error& error) {
      EXPECT_EQ(std::string(error.what()), "consumer");
    }
  }
}

class VisionContentIdentity : public ::testing::Test {
 protected:
  fs::path root;
  tasks::RecipeSpec recipe;
  void SetUp() override {
    root = fs::temp_directory_path() /
           ("liuding-content-identity-" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
    for (const auto* split : {"train", "val"})
      for (int c = 0; c < 2; ++c) {
        auto directory = root / split / std::to_string(c);
        fs::create_directories(directory);
        for (int i = 0; i < 70; ++i)
          // This API indexes and hashes source bytes without image decoding.
          std::ofstream(directory / (std::to_string(1000 + i) + ".png"),
                        std::ios::binary)
              << split << c << ':' << i;
      }
    recipe.model.architecture = "resnet18";
    recipe.model.task = tasks::TaskKind::classify;
    recipe.model.num_classes = 2;
    recipe.classification_root = root / "train";
    recipe.classification_validation_root = root / "val";
    recipe.verify_image_contents = true;
  }
  void TearDown() override {
    std::error_code ignored;
    fs::remove_all(root, ignored);
  }
};

TEST_F(VisionContentIdentity, WorkersPreserveBothSplitIdentities) {
  recipe.workers = 0;
  const auto serial = tasks::load_vision_data(recipe);
  for (std::size_t workers : {1, 2, 4, 8}) {
    recipe.workers = workers;
    const auto parallel = tasks::load_vision_data(recipe);
    EXPECT_EQ(parallel.training_identity, serial.training_identity);
    EXPECT_EQ(parallel.validation_identity, serial.validation_identity);
    EXPECT_EQ(parallel.training->size(), 140);
    EXPECT_EQ(parallel.validation->size(), 140);
  }
}

TEST_F(VisionContentIdentity, DuplicateSplitErrorPrecedesLaterReadError) {
  fs::copy_file(root / "train/0/1000.png", root / "val/0/1000.png",
                fs::copy_options::overwrite_existing);
  for (std::size_t workers : {0, 1, 2, 4}) {
    recipe.workers = workers;
    const auto later = root / "val/0/1001.png";
    try {
      tasks::load_vision_data(recipe, {}, [&](std::string_view phase) {
        if (phase == "data.content_hash.started") fs::remove(later);
      });
      FAIL() << "Missing duplicate-content error";
    } catch (const std::exception& error) {
      EXPECT_EQ(std::string(error.what()),
                "[invalid_argument] Training and validation splits share "
                "identical image content");
    }
    std::ofstream(later, std::ios::binary) << "val0:1";
  }
}

TEST_F(VisionContentIdentity, CancellationDuringHashingReturnsAfterJoining) {
  for (std::size_t workers : {0, 1, 2, 4}) {
    recipe.workers = workers;
    std::stop_source stop;
    try {
      tasks::load_vision_data(recipe, stop.get_token(), [&](auto phase) {
        if (phase == "data.content_hash.started") stop.request_stop();
      });
      FAIL() << "Missing cancellation";
    } catch (const std::exception& error) {
      EXPECT_EQ(std::string(error.what()),
                "[cancelled] Vision content indexing cancelled");
    }
  }
}
}  // namespace
}  // namespace jyppx::liuding::vision::tests
