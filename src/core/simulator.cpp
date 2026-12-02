// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cynac/core/simulator.hpp>
#include <cynnl/core/types.hpp>
#include <vector>
namespace cynac {
void MultiRoomSimulator::sample(const NacQuery &q, std::span<NacRaySample> rays,
                                uint64_t seed) const noexcept {
    if (rays.empty())
        return;
    cynnl::Rng rng(seed);
    const bool across = (q.sourcePos.x < 0) != (q.listenerPos.x < 0);
    float opening = std::isfinite(doorOpen) ? std::clamp(doorOpen, 0.f, 1.f) : 0;
    Vec3 incoming = normalized((across ? doorCenter : q.sourcePos) - q.listenerPos);
    float path = across ? length(q.sourcePos - doorCenter) + length(q.listenerPos - doorCenter)
                        : length(q.sourcePos - q.listenerPos);
    float delay = std::clamp(path / 343 * 1000, 0.f, 250.f);
    Bands trans{1, 1, 1, 1}, rt{};
    auto concrete = sabineRt60(600, 460, NacMaterialAbsorption::concrete());
    auto carpet = sabineRt60(180, 204, NacMaterialAbsorption::carpet());
    for (size_t b = 0; b < 4; ++b) {
        constexpr Bands wall{.16f, .06f, .015f, .003f};
        trans[b] = across ? wall[b] + opening * (.8f - wall[b]) : 1;
        rt[b] = across ? .5f * (concrete[b] + carpet[b]) : (q.sourcePos.x < 0 ? concrete[b] : carpet[b]);
    }
    const size_t directCount = std::max(size_t(1), rays.size() / 4), reflected = rays.size() - directCount;
    for (size_t i = 0; i < rays.size(); ++i) {
        auto &r = rays[i];
        r = {};
        r.direct = i < directCount ? 1u : 0u;
        if (r.direct) {
            r.arrivalDir = incoming;
            r.delayMs = delay;
            for (size_t b = 0; b < 4; ++b)
                r.energy[b] = trans[b] / float(directCount);
        } else {
            // Stratified uniform-time sampling reduces small-budget EDC variance.
            float t = (float(i - directCount) + rng.nextUniform01()) / float(reflected) * 4;
            r.delayMs = t * 1000;
            r.arrivalDir =
                normalized(Vec3{rng.nextUniform(-1, 1), rng.nextUniform(-1, 1), rng.nextUniform(-1, 1)});
            for (size_t b = 0; b < 4; ++b) {
                float lambda = 13.81551056f / rt[b];
                float wet =
                    (across ? .4f : (q.sourcePos.x < 0 ? .65f : .15f)) * (across ? (.1f + .7f * opening) : 1);
                r.energy[b] = wet * lambda * std::exp(-lambda * t) * 4 / float(reflected);
            }
        }
    }
}
NacAcousticParams MultiRoomSimulator::evaluate(const NacQuery &q, uint32_t count, uint64_t seed) const {
    std::vector<NacRaySample> rays(std::min(count, 1000000u));
    sample(q, rays, seed);
    return resolveAcousticTargets(rays);
}
} // namespace cynac
