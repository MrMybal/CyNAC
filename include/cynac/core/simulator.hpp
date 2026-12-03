// SPDX-License-Identifier: MIT
#pragma once
#include "resolve.hpp"
namespace cynac {
// Two rooms split by the plane x = 0 and joined by a door. The same model (door position, room
// RT60) drives the CPU sampler and VkNacSession::recordSimulate.
struct NacRoom {
    float volume = 600, surface = 460; // m^3, m^2 (Sabine RT60 with the material below)
    NacMaterialAbsorption material{NacMaterialAbsorption::concrete()};
};
class MultiRoomSimulator {
  public:
    float doorOpen = 0;
    Vec3 doorCenter{0, 0, 1.5f};
    NacRoom left{600, 460, NacMaterialAbsorption::concrete()}; // x < 0
    NacRoom right{180, 204, NacMaterialAbsorption::carpet()};  // x >= 0
    [[nodiscard]] Bands leftRt60() const noexcept {
        return sabineRt60(left.volume, left.surface, left.material);
    }
    [[nodiscard]] Bands rightRt60() const noexcept {
        return sabineRt60(right.volume, right.surface, right.material);
    }
    // Deterministic analytical diffuse impulse-response sampler. Not wave tracing.
    void sample(const NacQuery &, std::span<NacRaySample>, uint64_t seed = 42) const noexcept;
    NacAcousticParams evaluate(const NacQuery &, uint32_t rays = 1024, uint64_t seed = 42) const;
};
} // namespace cynac
