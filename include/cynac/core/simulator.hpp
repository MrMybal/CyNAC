// SPDX-License-Identifier: MIT
#pragma once
#include "resolve.hpp"
namespace cynac {
class MultiRoomSimulator {
  public:
    float doorOpen = 0;
    Vec3 doorCenter{0, 0, 1.5f};
    // Deterministic analytical diffuse impulse-response sampler. Not wave tracing.
    void sample(const NacQuery &, std::span<NacRaySample>, uint64_t seed = 42) const noexcept;
    NacAcousticParams evaluate(const NacQuery &, uint32_t rays = 1024, uint64_t seed = 42) const;
};
} // namespace cynac
