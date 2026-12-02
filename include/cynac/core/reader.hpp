// SPDX-License-Identifier: MIT
#pragma once
#include "types.hpp"
#include <atomic>
#include <vector>
namespace cynac {
// SPSC parameter mailbox. No inference and no position lookup on the audio thread.
// Construct/destroy off the audio thread. No concurrent destruction or multiple readers.
class LockFreeAcousticReader {
  public:
    explicit LockFreeAcousticReader(uint32_t capacity = 128);
    LockFreeAcousticReader(const LockFreeAcousticReader &) = delete;
    LockFreeAcousticReader &operator=(const LockFreeAcousticReader &) = delete;
    // Producer: bounded, returns false if the alternate slot is held by the consumer.
    bool publish(std::span<const NacAcousticParams>, uint64_t generation) noexcept;
    // Consumer: one attempt, leaves output untouched on contention/size mismatch.
    bool read(std::span<NacAcousticParams>, uint64_t &generation) noexcept;
    uint32_t capacity() const noexcept { return capacity_; }

  private:
    struct Slot {
        std::vector<NacAcousticParams> params;
        uint32_t count = 0;
        uint64_t generation = 0;
    };
    Slot slots_[2];
    alignas(64) std::atomic<uint32_t> state_[2]{{0}, {0}};
    alignas(64) std::atomic<uint32_t> active_{0};
    uint32_t capacity_;
};
static_assert(std::atomic<uint32_t>::is_always_lock_free);
} // namespace cynac
