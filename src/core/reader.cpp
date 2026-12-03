// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cynac/core/reader.hpp>
namespace cynac {
LockFreeAcousticReader::LockFreeAcousticReader(uint32_t capacity) : capacity_(capacity) {
    for (auto &slot : slots_)
        slot.params.resize(capacity);
}
// Memory ordering. Each slot is owned through state_[i] (0 free, 1 consumer, 2 producer); both
// sides claim it with a compare-exchange, so ownership is mutually exclusive in the slot's
// modification order whatever the ordering. Claims are acquire and releases are release: the
// previous owner's accesses happen-before the next owner's. active_ is written by the producer
// only (release after the slot is complete) and read with acquire by the consumer.
bool LockFreeAcousticReader::publish(std::span<const NacAcousticParams> params,
                                     uint64_t generation) noexcept {
    if (params.size() > capacity_)
        return false;
    const uint32_t next = 1 - active_.load(std::memory_order_relaxed);
    uint32_t free = 0;
    if (!state_[next].compare_exchange_strong(free, 2, std::memory_order_acquire, std::memory_order_relaxed))
        return false;
    auto &slot = slots_[next];
    for (size_t i = 0; i < params.size(); ++i)
        slot.params[i] = sanitize(params[i]);
    slot.count = static_cast<uint32_t>(params.size());
    slot.generation = generation;
    slot.published = true;
    state_[next].store(0, std::memory_order_release);
    active_.store(next, std::memory_order_release);
    return true;
}
bool LockFreeAcousticReader::readImpl(std::span<NacAcousticParams> out, uint64_t &generation, uint32_t &count,
                                      bool exact) noexcept {
    const uint32_t index = active_.load(std::memory_order_acquire);
    uint32_t free = 0;
    if (!state_[index].compare_exchange_strong(free, 1, std::memory_order_acquire, std::memory_order_relaxed))
        return false;
    // The index may be stale, but claiming the slot pins a complete version.
    // ABA publication is harmless: no producer can write a claimed slot.
    auto &slot = slots_[index];
    bool ok = slot.published;
    if (ok) {
        count = slot.count;
        ok = exact ? out.size() == slot.count : out.size() >= slot.count;
    }
    if (ok) {
        std::copy_n(slot.params.begin(), slot.count, out.begin());
        generation = slot.generation;
    }
    state_[index].store(0, std::memory_order_release);
    return ok;
}
bool LockFreeAcousticReader::read(std::span<NacAcousticParams> out, uint64_t &generation,
                                  uint32_t &count) noexcept {
    return readImpl(out, generation, count, false);
}
bool LockFreeAcousticReader::read(std::span<NacAcousticParams> out, uint64_t &generation) noexcept {
    uint32_t count = 0;
    return readImpl(out, generation, count, true);
}
} // namespace cynac
