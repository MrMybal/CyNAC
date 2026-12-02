// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cynac/core/trace.hpp>
#include <limits>
namespace cynac {
namespace {
Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float random(uint32_t &x) noexcept {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return float(x >> 8) * (1.f / 16777216);
}
Vec3 sphere(uint32_t &state) noexcept {
    float z = random(state) * 2 - 1, theta = random(state) * 6.283185307f,
          r = std::sqrt(std::max(0.f, 1 - z * z));
    return {r * std::cos(theta), r * std::sin(theta), z};
}
struct Hit {
    float t;
    size_t index;
    Vec3 normal;
};
Hit intersect(Vec3 origin, Vec3 dir, std::span<const NacTriangle> mesh, float maxT) noexcept {
    Hit hit{maxT, mesh.size(), {}};
    for (size_t i = 0; i < mesh.size(); ++i) {
        auto &tri = mesh[i];
        Vec3 e1 = tri.b - tri.a, e2 = tri.c - tri.a, p = cross(dir, e2);
        float det = dot(e1, p);
        if (std::fabs(det) < 1e-8f)
            continue;
        float inv = 1 / det;
        Vec3 t = origin - tri.a;
        float u = dot(t, p) * inv;
        if (u < -1e-6f || u > 1 + 1e-6f)
            continue;
        Vec3 v = cross(t, e1);
        float w = dot(dir, v) * inv;
        if (w < -1e-6f || u + w > 1 + 1e-6f)
            continue;
        float d = dot(e2, v) * inv;
        if (d > .001f && d < hit.t) {
            hit = {d, i, normalized(cross(e1, e2))};
            if (dot(hit.normal, dir) > 0)
                hit.normal = hit.normal * (-1);
        }
    }
    return hit;
}
Bands visibility(Vec3 from, Vec3 to, std::span<const NacTriangle> mesh) noexcept {
    Bands result{1, 1, 1, 1};
    Vec3 dir = normalized(to - from);
    float remain = length(to - from);
    for (int layer = 0; layer < 64 && remain > .002f; ++layer) {
        auto h = intersect(from, dir, mesh, remain - .001f);
        if (h.index == mesh.size())
            return result;
        for (size_t b = 0; b < 4; ++b) {
            float t = mesh[h.index].transmission[b];
            result[b] *= std::isfinite(t) ? std::clamp(t, 0.f, 1.f) : 0;
        }
        from = from + dir * (h.t + .002f);
        remain -= h.t + .002f;
    }
    return remain <= .002f ? result : Bands{0, 0, 0, 0};
}
} // namespace
cynnl::Status traceAcousticRays(const NacQuery &q, std::span<const NacTriangle> mesh,
                                std::span<NacRaySample> out, TraceConfig cfg) noexcept {
    if (cfg.paths == 0 || cfg.paths > 2048 || cfg.maxBounces > 16 ||
        out.size() != uint64_t(cfg.paths) * (cfg.maxBounces + 1))
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, "Invalid ray trace dimensions");
    std::fill(out.begin(), out.end(), NacRaySample{});
    out[0].energy = visibility(q.sourcePos, q.listenerPos, mesh);
    out[0].direct = 1;
    out[0].delayMs = length(q.sourcePos - q.listenerPos) / 343 * 1000;
    out[0].arrivalDir = normalized(q.sourcePos - q.listenerPos);
    for (uint32_t path = 0; path < cfg.paths; ++path) {
        uint32_t state = cfg.seed + path * 747796405u + 1u;
        if (state == 0)
            state = 1;
        Vec3 origin = q.sourcePos, dir = sphere(state);
        float distance = 0;
        Bands energy{1, 1, 1, 1};
        for (uint32_t bounce = 0; bounce < cfg.maxBounces; ++bounce) {
            auto h = intersect(origin, dir, mesh, 100000);
            if (h.index == mesh.size())
                break;
            Vec3 point = origin + dir * h.t;
            distance += h.t;
            auto &tri = mesh[h.index];
            for (size_t b = 0; b < 4; ++b) {
                float a = std::isfinite(tri.material.absorption[b])
                              ? std::clamp(tri.material.absorption[b], 0.f, 1.f)
                              : 1;
                float t = std::isfinite(tri.transmission[b]) ? std::clamp(tri.transmission[b], 0.f, 1.f) : 0;
                energy[b] *= std::max(0.f, 1 - a - t);
            }
            Vec3 delta = q.listenerPos - point;
            float listenerDistance = length(delta);
            Bands vis = visibility(point + h.normal * .002f, q.listenerPos, mesh);
            float cosine = std::max(0.f, dot(h.normal, normalized(delta)));
            float weight = cosine / (3.141592654f * std::max(.25f, listenerDistance * listenerDistance) *
                                     float(cfg.paths));
            auto &ray = out[size_t(path) * (cfg.maxBounces + 1) + bounce + 1];
            for (size_t b = 0; b < 4; ++b)
                ray.energy[b] = energy[b] * vis[b] * weight;
            ray.arrivalDir = normalized(point - q.listenerPos);
            ray.delayMs = (distance + listenerDistance) / 343 * 1000;
            dir = normalized(h.normal + sphere(state));
            origin = point + h.normal * .002f;
        }
    }
    return {};
}
} // namespace cynac
