// SPDX-License-Identifier: MIT
#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cynnl/core/config.hpp>
#include <cynnl/version.hpp>
#include <span>

static_assert(CYNNL_VERSION >= 400 && CYNNL_VERSION < 500, "CyNAC requires CyNNL 0.4.x");

namespace cynac {
inline constexpr std::array<float, 4> bandHz{125, 500, 2000, 8000};
using Bands = std::array<float, 4>;
struct Vec3 {
    float x = 0, y = 0, z = 0;
    bool operator==(const Vec3 &) const = default;
};
inline Vec3 operator+(Vec3 a, Vec3 b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3 operator-(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3 operator*(Vec3 a, float s) noexcept {
    return {a.x * s, a.y * s, a.z * s};
}
inline float dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline float length(Vec3 v) noexcept {
    return std::sqrt(dot(v, v));
}
inline Vec3 normalized(Vec3 v) noexcept {
    float n = length(v);
    return n > 1e-8f && std::isfinite(n) ? v * (1 / n) : Vec3{};
}
struct Aabb {
    Vec3 min{-10, -5, 0}, max{10, 5, 6};
    bool operator==(const Aabb &) const = default;
};
struct NacQuery {
    Vec3 sourcePos, listenerPos;
};
static_assert(sizeof(NacQuery) == 6 * sizeof(float));
// Energies are relative to one reference: the direct sound of the source at 1 m, in the open. The dry signal
// is this reference times transmission, before the host's own distance attenuation (1 / d^2 in energy).
struct NacAcousticParams {
    Bands transmission{1, 1, 1, 1};
    Bands rt60{0.05f, 0.05f, 0.05f, 0.05f};
    Bands wetDb{-80, -80, -80, -80};
    Vec3 portalDir{};
    float earlyDelayMs = 0;
};
static_assert(sizeof(NacAcousticParams) == 16 * sizeof(float));
enum class NacPreset : uint32_t { Desktop, Lite, LiteHash };
struct NacConfig {
    NacPreset preset = NacPreset::Lite;
    Aabb bounds{};
    uint32_t maxSources = 128, maxTrainBatchSize = 256, maxInferBatchSize = 65536;
    float emaDecay = 0.98f, learningRate = 0.003f;
    bool emaEnabled = true;
    uint64_t seed = 42;
};
struct NacMaterialAbsorption {
    Bands absorption{};
    static NacMaterialAbsorption concrete() noexcept { return {{.015f, .025f, .045f, .07f}}; }
    static NacMaterialAbsorption wood() noexcept { return {{.15f, .12f, .1f, .08f}}; }
    static NacMaterialAbsorption carpet() noexcept { return {{.12f, .4f, .7f, .8f}}; }
    static NacMaterialAbsorption glass() noexcept { return {{.18f, .06f, .04f, .03f}}; }
};
// Each ray is an unbiased energy contribution including its Monte Carlo weight, relative to the direct sound
// at 1 m: a source that is 1 there emits 4 pi.
// direct!=0: ballistic/portal transmission. direct==0: reflected impulse response.
struct NacRaySample {
    Bands energy{};
    Vec3 arrivalDir{};
    float delayMs = 0;
    uint32_t direct = 0;
};
static_assert(sizeof(NacRaySample) == 36);
struct ResolveConfig {
    float maxDelayMs = 4000;   // length of the decay histogram, [1,16000]; later sound is not dropped
    float energyCeiling = 100; // per sample and band
};
[[nodiscard]] bool validConfig(const NacConfig &) noexcept;
[[nodiscard]] cynnl::NetworkConfig networkConfig(const NacConfig &);
[[nodiscard]] Bands reflectedEnergy(Bands, const NacMaterialAbsorption &) noexcept;
[[nodiscard]] Bands sabineRt60(float volume, float surface, const NacMaterialAbsorption &) noexcept;
[[nodiscard]] NacAcousticParams sanitize(NacAcousticParams) noexcept;
// Positions outside the bounds are moved to their nearest side: see outOfBounds().
[[nodiscard]] std::array<float, 10> prepareQuery(const NacQuery &, const Aabb &) noexcept;
// True when the source or the listener is outside the learned bounds, or not finite. The network then
// answers for the nearest side of the bounds, which may have nothing to do with the place.
[[nodiscard]] bool outOfBounds(const NacQuery &, const Aabb &) noexcept;
[[nodiscard]] std::array<float, 16> packParams(const NacAcousticParams &) noexcept;
[[nodiscard]] NacAcousticParams unpackParams(std::span<const float, 16>) noexcept;
} // namespace cynac
