// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cynac/core/reader.hpp>
namespace cynac {
LockFreeAcousticReader::LockFreeAcousticReader(uint32_t capacity) : capacity_(capacity) {
    for (auto &slot : slots_)
        slot.params.resize(capacity);
}
bool LockFreeAcousticReader::publish(std::span<const NacAcousticParams> params,
                                     uint64_t generation) noexcept {
    if (params.size() > capacity_)
        return false;
    const uint32_t next = 1 - active_.load(std::memory_order_seq_cst);
    uint32_t free = 0;
    if (!state_[next].compare_exchange_strong(free, 2, std::memory_order_seq_cst))
        return false;
    auto &slot = slots_[next];
    for (size_t i = 0; i < params.size(); ++i)
        slot.params[i] = sanitize(params[i]);
    slot.count = static_cast<uint32_t>(params.size());
    slot.generation = generation;
    state_[next].store(0, std::memory_order_seq_cst);
    active_.store(next, std::memory_order_seq_cst);
    return true;
}
bool LockFreeAcousticReader::read(std::span<NacAcousticParams> out, uint64_t &generation) noexcept {
    const uint32_t index = active_.load(std::memory_order_seq_cst);
    uint32_t free = 0;
    if (!state_[index].compare_exchange_strong(free, 1, std::memory_order_seq_cst))
        return false;
    // The index may be stale, but claiming the slot pins a complete version.
    // ABA publication is harmless: no producer can write a claimed slot.
    auto &slot = slots_[index];
    bool ok = out.size() == slot.count;
    if (ok) {
        std::copy_n(slot.params.begin(), out.size(), out.begin());
        generation = slot.generation;
    }
    state_[index].store(0, std::memory_order_seq_cst);
    return ok;
}
} // namespace cynac
