// SPDX-License-Identifier: MIT
#pragma once
#include "types.hpp"
namespace cynac {
// Simple portable triangle scene. Energy absorption + transmission <= 1.
// Vertices are world-space; triangles are double-sided, metres.
struct NacTriangle {
    Vec3 a, b, c;
    NacMaterialAbsorption material{NacMaterialAbsorption::concrete()};
    Bands transmission{};
};
static_assert(sizeof(NacTriangle) == 68);
struct TraceConfig {
    uint32_t paths = 256, maxBounces = 4, seed = 42;
};
// Output layout per query: paths*(maxBounces+1) NacRaySamples.
// Slot 0 of path 0 is direct; slot bounce+1 is a next-event reflected path.
// Brute-force reference, diffuse geometric acoustics; no wave diffraction solver.
cynnl::Status traceAcousticRays(const NacQuery &, std::span<const NacTriangle>, std::span<NacRaySample>,
                                TraceConfig = {}) noexcept;
} // namespace cynac
