// SPDX-License-Identifier: MIT
#pragma once
#include <cynac/core/trace.hpp>
#include <vector>
// Closed 12 x 8 x 4 m box split by a transmissive wall at x = 0. Every face is subdivided into
// k x k quads (7 * k * k * 2 triangles) so that the BVH has real work to do.
inline std::vector<cynac::NacTriangle> roomFixture(uint32_t k) {
    using namespace cynac;
    std::vector<NacTriangle> tris;
    const float step = 1.f / float(k);
    auto face = [&](Vec3 o, Vec3 u, Vec3 v, NacMaterialAbsorption m, Bands transmission) {
        for (uint32_t i = 0; i < k; ++i)
            for (uint32_t j = 0; j < k; ++j) {
                Vec3 a = o + u * (float(i) * step) + v * (float(j) * step), b = a + u * step,
                     c = b + v * step, d = a + v * step;
                tris.push_back({a, b, c, m, transmission});
                tris.push_back({a, c, d, m, transmission});
            }
    };
    const Bands opaque{};
    face({-6, -4, 0}, {12, 0, 0}, {0, 8, 0}, NacMaterialAbsorption::carpet(), opaque);
    face({-6, -4, 4}, {12, 0, 0}, {0, 8, 0}, NacMaterialAbsorption::concrete(), opaque);
    face({-6, -4, 0}, {12, 0, 0}, {0, 0, 4}, NacMaterialAbsorption::concrete(), opaque);
    face({-6, 4, 0}, {12, 0, 0}, {0, 0, 4}, NacMaterialAbsorption::glass(), opaque);
    face({-6, -4, 0}, {0, 8, 0}, {0, 0, 4}, NacMaterialAbsorption::concrete(), opaque);
    face({6, -4, 0}, {0, 8, 0}, {0, 0, 4}, NacMaterialAbsorption::concrete(), opaque);
    face({0, -4, 0}, {0, 8, 0}, {0, 0, 4}, NacMaterialAbsorption::wood(), {.2f, .1f, .02f, .005f});
    return tris;
}
// Closed empty box of a single material (12 triangles): the room Sabine's and Eyring's formulas describe.
// A perfect decay, one reflected sample every quarter of a millisecond until `end`.
inline std::vector<cynac::NacRaySample> decayFixture(float rt60, float end) {
    std::vector<cynac::NacRaySample> rays(size_t(end * 4));
    for (size_t i = 0; i < rays.size(); ++i) {
        rays[i].delayMs = (float(i) + .5f) * .25f;
        rays[i].energy.fill(.01f * std::exp(-.01381551056f * rays[i].delayMs / rt60));
    }
    return rays;
}
inline std::vector<cynac::NacTriangle> boxFixture(cynac::Vec3 size, cynac::NacMaterialAbsorption m) {
    using namespace cynac;
    std::vector<NacTriangle> tris;
    auto face = [&](Vec3 o, Vec3 u, Vec3 v) {
        tris.push_back({o, o + u, o + u + v, m, {}});
        tris.push_back({o, o + u + v, o + v, m, {}});
    };
    const Vec3 x{size.x, 0, 0}, y{0, size.y, 0}, z{0, 0, size.z};
    face({}, x, y);
    face(z, x, y);
    face({}, x, z);
    face(y, x, z);
    face({}, y, z);
    face(x, y, z);
    return tris;
}
