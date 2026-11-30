// Copyright 2026 JYPPX Training Framework Contributors
// Product: 六丁炼算 (Liuding Forge)
// Project alias: JYPPX Training Framework
// Licensed under the Apache License, Version 2.0.
#ifndef JYPPX_LIUDING_VISION_TASKS_ORDERED_CONTENT_HASHES_HPP
#define JYPPX_LIUDING_VISION_TASKS_ORDERED_CONTENT_HASHES_HPP
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace jyppx::liuding::vision::tasks::detail {
class OrderedContentHashes {
 public:
  // At most 64 digest/error slots are retained. Workers only read files; the
  // caller consumes identities and exceptions in original inventory order.
  // Run completes the current bounded window before propagating an exception;
  // destruction and failed construction always join all started workers.
  explicit OrderedContentHashes(std::size_t workers) : worker_count_(workers) {
    if (workers < 1 || workers > 4)
      throw std::invalid_argument(
          "Content hash worker count must be in [1, 4]");
    try {
      for (std::size_t i = 0; i < workers; ++i)
        threads_.emplace_back([this] { Worker(); });
    } catch (...) {
      Close();
      throw;
    }
  }
  ~OrderedContentHashes() { Close(); }
  template <class Compute, class Consume>
  void Run(std::size_t count, Compute compute, Consume consume) {
    compute_ = std::move(compute);
    for (std::size_t begin = 0; begin < count; begin += slots_.size()) {
      {
        std::lock_guard lock(mutex_);
        begin_ = begin;
        count_ = (std::min)(slots_.size(), count - begin);
        next_.store(0);
        for (auto& slot : slots_) {
          slot.value.clear();
          slot.error = nullptr;
        }
        remaining_ = worker_count_;
        ++generation_;
      }
      ready_.notify_all();
      {
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return remaining_ == 0; });
      }
      for (std::size_t i = 0; i < count_; ++i) {
        if (slots_[i].error) std::rethrow_exception(slots_[i].error);
        consume(begin + i, slots_[i].value);
      }
    }
  }

 private:
  void Worker() noexcept {
    std::size_t generation = 0;
    while (true) {
      {
        std::unique_lock lock(mutex_);
        ready_.wait(lock,
                    [&] { return closing_ || generation_ != generation; });
        if (closing_) return;
        generation = generation_;
      }
      for (auto i = next_.fetch_add(1); i < count_; i = next_.fetch_add(1)) {
        try {
          slots_[i].value = compute_(begin_ + i);
        } catch (...) {
          slots_[i].error = std::current_exception();
        }
      }
      {
        std::lock_guard lock(mutex_);
        if (--remaining_ == 0) done_.notify_one();
      }
    }
  }
  void Close() noexcept {
    {
      std::lock_guard lock(mutex_);
      closing_ = true;
    }
    ready_.notify_all();
    for (auto& thread : threads_)
      if (thread.joinable()) thread.join();
    threads_.clear();
  }
  struct Slot {
    std::string value;
    std::exception_ptr error;
  };
  std::array<Slot, 64> slots_;
  std::size_t worker_count_, remaining_ = 0, generation_ = 0, begin_ = 0,
                             count_ = 0;
  bool closing_ = false;
  std::mutex mutex_;
  std::condition_variable ready_, done_;
  std::atomic_size_t next_{0};
  std::function<std::string(std::size_t)> compute_;
  std::vector<std::thread> threads_;
};
}  // namespace jyppx::liuding::vision::tasks::detail

#endif  // JYPPX_LIUDING_VISION_TASKS_ORDERED_CONTENT_HASHES_HPP
