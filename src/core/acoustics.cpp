// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cynac/core/resolve.hpp>
#include <limits>
namespace cynac {
namespace {
float finite(float x, float fallback = 0) noexcept {
    return std::isfinite(x) ? x : fallback;
}
float bound(float x, float lo, float hi, float fallback = 0) noexcept {
    return std::clamp(finite(x, fallback), lo, hi);
}
} // namespace
bool validConfig(const NacConfig &c) noexcept {
    auto e = c.bounds.max - c.bounds.min;
    return static_cast<uint32_t>(c.preset) <= 2 && std::isfinite(e.x + e.y + e.z) &&
           std::isfinite(c.bounds.min.x + c.bounds.min.y + c.bounds.min.z) && e.x > 0 && e.y > 0 && e.z > 0 &&
           c.maxSources > 0 && c.maxSources <= 65536 && c.maxTrainBatchSize > 0 &&
           c.maxTrainBatchSize <= 65536 && c.maxInferBatchSize > 0 && c.maxInferBatchSize <= 1048576 &&
           std::isfinite(c.emaDecay) && c.emaDecay >= 0 && c.emaDecay < 1 && std::isfinite(c.learningRate) &&
           c.learningRate > 0 && c.learningRate <= 1;
}
cynnl::NetworkConfig networkConfig(const NacConfig &c) {
    using E = cynnl::EncodingConfig;
    auto spatial = c.preset == NacPreset::Lite
                       ? E::makeTriangleWave(3, 3, true)
                       : E::makeHashGrid3D(c.preset == NacPreset::Desktop ? 8 : 6, 2, 8, 1.5f,
                                           c.preset == NacPreset::Desktop ? 13 : 11);
    cynnl::NetworkConfig n;
    n.encoding = E::makeComposite(
        10, {{0, spatial}, {3, spatial}, {6, E::makeOneBlob(1, 8)}, {7, E::makeSphericalHarmonics(2)}});
    n.mlp.hiddenWidth = c.preset == NacPreset::Desktop ? 64 : 32;
    n.mlp.hiddenLayers = c.preset == NacPreset::Desktop ? 3 : 2;
    n.mlp.outputDim = 16;
    n.mlp.outputActivation = cynnl::Activation::Sigmoid;
    n.loss = cynnl::LossType::L2;
    n.optimizer.learningRate = c.learningRate;
    n.optimizer.encodingLearningRate = c.learningRate;
    n.optimizer.epsilon = 1e-8f;
    n.optimizer.lossScale = 1;
    n.ema.enabled = c.emaEnabled;
    n.ema.decay = c.emaDecay;
    n.ema.biasCorrectedWarmup = false;
    n.seed = c.seed;
    return n;
}
Bands reflectedEnergy(Bands e, const NacMaterialAbsorption &m) noexcept {
    for (size_t b = 0; b < 4; ++b)
        e[b] = bound(e[b], 0, 1e6f) * (1 - bound(m.absorption[b], 0, 1));
    return e;
}
Bands sabineRt60(float volume, float surface, const NacMaterialAbsorption &m) noexcept {
    Bands r{};
    for (size_t b = 0; b < 4; ++b)
        r[b] = bound(
            .161f * bound(volume, 0, 1e6f) /
                (std::max(.001f, bound(surface, 0, 1e6f)) * std::max(.001f, bound(m.absorption[b], 0, 1))),
            .05f, 8, .05f);
    return r;
}
NacAcousticParams sanitize(NacAcousticParams p) noexcept {
    for (size_t b = 0; b < 4; ++b) {
        p.transmission[b] = bound(p.transmission[b], 0, 1);
        p.rt60[b] = bound(p.rt60[b], .05f, 8, .05f);
        p.wetDb[b] = bound(p.wetDb[b], -80, 20, -80);
    }
    p.portalDir = {finite(p.portalDir.x), finite(p.portalDir.y), finite(p.portalDir.z)};
    float n = length(p.portalDir);
    if (!std::isfinite(n))
        p.portalDir = {};
    else if (n > 1)
        p.portalDir = p.portalDir * (1 / n);
    p.earlyDelayMs = bound(p.earlyDelayMs, 0, 250);
    return p;
}
std::array<float, 10> prepareQuery(const NacQuery &q, const Aabb &a) noexcept {
    Vec3 e = a.max - a.min, s = q.sourcePos - a.min, l = q.listenerPos - a.min,
         d = q.listenerPos - q.sourcePos;
    Vec3 v = normalized(d);
    auto unit = [](float x, float extent) { return bound(x / std::max(extent, 1e-8f), 0, 1); };
    return {unit(s.x, e.x),
            unit(s.y, e.y),
            unit(s.z, e.z),
            unit(l.x, e.x),
            unit(l.y, e.y),
            unit(l.z, e.z),
            unit(length(d), length(e)),
            v.x,
            v.y,
            v.z};
}
std::array<float, 16> packParams(const NacAcousticParams &raw) noexcept {
    auto p = sanitize(raw);
    std::array<float, 16> v{};
    for (size_t b = 0; b < 4; ++b) {
        v[b] = p.transmission[b];
        v[b + 4] = std::log(p.rt60[b] / .05f) / std::log(160.f);
        v[b + 8] = (p.wetDb[b] + 80) * .01f;
    }
    v[12] = .5f + .5f * p.portalDir.x;
    v[13] = .5f + .5f * p.portalDir.y;
    v[14] = .5f + .5f * p.portalDir.z;
    v[15] = p.earlyDelayMs / 250;
    return v;
}
NacAcousticParams unpackParams(std::span<const float, 16> v) noexcept {
    NacAcousticParams p;
    for (size_t b = 0; b < 4; ++b) {
        p.transmission[b] = v[b];
        p.rt60[b] = .05f * std::exp(bound(v[b + 4], 0, 1) * std::log(160.f));
        p.wetDb[b] = bound(v[b + 8], 0, 1) * 100 - 80;
    }
    p.portalDir = {2 * bound(v[12], 0, 1, .5f) - 1, 2 * bound(v[13], 0, 1, .5f) - 1,
                   2 * bound(v[14], 0, 1, .5f) - 1};
    p.earlyDelayMs = bound(v[15], 0, 1) * 250;
    return sanitize(p);
}
NacAcousticParams resolveAcousticTargets(std::span<const NacRaySample> rays, ResolveConfig cfg) noexcept {
    NacAcousticParams p;
    p.transmission = {0, 0, 0, 0};
    std::array<Bands, 128> histogram{};
    Bands wet{};
    Vec3 direction{};
    float directWeight = 0, earlySum = 0, earlyWeight = 0;
    float duration = bound(cfg.maxDelayMs, 1, 16000, 4000),
          ceiling = bound(cfg.energyCeiling, .001f, 1e6f, 100);
    for (auto &ray : rays) {
        if (!std::isfinite(ray.delayMs) || ray.delayMs < 0 || ray.delayMs > duration)
            continue;
        float weight = 0;
        size_t bin = std::min(size_t(ray.delayMs / duration * 128), size_t(127));
        for (size_t b = 0; b < 4; ++b) {
            float e = bound(ray.energy[b], 0, ceiling);
            weight += e;
            if (ray.direct)
                p.transmission[b] += e;
            else {
                wet[b] += e;
                histogram[bin][b] += e;
            }
        }
        if (ray.direct || ray.delayMs <= 80) {
            direction = direction + normalized(ray.arrivalDir) * weight;
            directWeight += weight;
        }
        if (!ray.direct && ray.delayMs <= 80) {
            earlySum += weight * ray.delayMs;
            earlyWeight += weight;
        }
    }
    p.portalDir = direction * (1 / std::max(directWeight, 1e-20f));
    p.earlyDelayMs = earlyWeight > 0 ? earlySum / earlyWeight : 0;
    for (size_t b = 0; b < 4; ++b) {
        p.wetDb[b] = 10 * std::log10(std::max(wet[b], 1e-8f));
        float total = wet[b], tail = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, n = 0;
        for (int i = 127; i >= 0; --i) {
            tail += histogram[size_t(i)][b];
            float db = 10 * std::log10(std::max(tail, 1e-30f) / std::max(total, 1e-30f));
            if (db <= -5 && db >= -35 && total > 1e-8f) {
                float t = float(i) * duration / 128000;
                sx += t;
                sy += db;
                sxx += t * t;
                sxy += t * db;
                n += 1;
            }
        }
        float den = n * sxx - sx * sx;
        if (n >= 3 && den > 1e-10f) {
            float slope = (n * sxy - sx * sy) / den;
            if (slope < -.001f)
                p.rt60[b] = -60 / slope;
        }
    }
    return sanitize(p);
}
} // namespace cynac
