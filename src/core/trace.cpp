// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cstring>
#include <cynac/core/trace.hpp>
#include <limits>
#include <new>
namespace cynac {
namespace {
// Kept identical to shaders/kernels/acoustics.slang (CPU/GPU parity tests).
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kMiss = 1e30f; // finite "no hit" sentinel (hit distances are <= 1e5)
constexpr uint32_t kStackSize = 64, kMaxDepth = 48, kMaxLeaf = 8, kBins = 12;
Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
// PCG hash: decorrelates the per-path xorshift streams (linear seeds gave correlated paths).
uint32_t pcgHash(uint32_t v) noexcept {
    uint32_t state = v * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
uint32_t pathSeed(uint32_t seed, uint32_t stream) noexcept {
    uint32_t s = pcgHash(seed ^ pcgHash(stream));
    return s != 0 ? s : 1u;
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
float axis(Vec3 v, uint32_t a) noexcept {
    return a == 0 ? v.x : (a == 1 ? v.y : v.z);
}
Vec3 minimum(Vec3 a, Vec3 b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
Vec3 maximum(Vec3 a, Vec3 b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
struct Hit {
    float t;
    size_t index;
    Vec3 normal;
};
struct SceneView {
    std::span<const NacTriangle> triangles;
    std::span<const NacBvhNode> nodes; // empty: brute force
};
void testTriangle(const NacTriangle &tri, size_t i, Vec3 origin, Vec3 dir, Hit &hit) noexcept {
    Vec3 e1 = tri.b - tri.a, e2 = tri.c - tri.a, p = cross(dir, e2);
    float det = dot(e1, p);
    if (std::fabs(det) < 1e-8f)
        return;
    float inv = 1 / det;
    Vec3 t = origin - tri.a;
    float u = dot(t, p) * inv;
    if (u < -1e-6f || u > 1 + 1e-6f)
        return;
    Vec3 v = cross(t, e1);
    float w = dot(dir, v) * inv;
    if (w < -1e-6f || u + w > 1 + 1e-6f)
        return;
    float d = dot(e2, v) * inv;
    if (d > .001f && d < hit.t) {
        hit = {d, i, normalized(cross(e1, e2))};
        if (dot(hit.normal, dir) > 0)
            hit.normal = hit.normal * (-1);
    }
}
float safeInverse(float x) noexcept {
    return 1 / (std::fabs(x) > 1e-12f ? x : std::copysign(1e-12f, x));
}
// Distance at which the ray enters the box, or kMiss if it misses or enters beyond maxT.
float boxEntry(const NacBvhNode &n, Vec3 o, Vec3 inv, float maxT) noexcept {
    float x1 = (n.min.x - o.x) * inv.x, x2 = (n.max.x - o.x) * inv.x;
    float y1 = (n.min.y - o.y) * inv.y, y2 = (n.max.y - o.y) * inv.y;
    float z1 = (n.min.z - o.z) * inv.z, z2 = (n.max.z - o.z) * inv.z;
    float tmin = std::max(std::max(std::min(x1, x2), std::min(y1, y2)), std::min(z1, z2));
    float tmax = std::min(std::min(std::max(x1, x2), std::max(y1, y2)), std::max(z1, z2));
    return tmax >= std::max(tmin, 0.f) && tmin < maxT ? tmin : kMiss;
}
Hit intersect(const SceneView &s, Vec3 origin, Vec3 dir, float maxT) noexcept {
    Hit hit{maxT, s.triangles.size(), {}};
    if (s.nodes.empty()) {
        for (size_t i = 0; i < s.triangles.size(); ++i)
            testTriangle(s.triangles[i], i, origin, dir, hit);
        return hit;
    }
    const Vec3 inv{safeInverse(dir.x), safeInverse(dir.y), safeInverse(dir.z)};
    uint32_t stack[kStackSize];
    float entry[kStackSize];
    uint32_t sp = 0;
    size_t pops = 0;
    const auto nodeCount = uint32_t(s.nodes.size()), triangleCount = uint32_t(s.triangles.size());
    if (float t = boxEntry(s.nodes[0], origin, inv, hit.t); t < kMiss) {
        stack[sp] = 0;
        entry[sp++] = t;
    }
    // A valid BVH pushes each node at most once per ray: the pop budget only guards malformed input.
    while (sp > 0 && pops++ < nodeCount) {
        --sp;
        if (entry[sp] >= hit.t)
            continue;
        const NacBvhNode &node = s.nodes[stack[sp]];
        if (node.count > 0) {
            uint32_t end = node.leftOrFirst + std::min(node.count, triangleCount);
            for (uint32_t i = node.leftOrFirst; i < std::min(end, triangleCount); ++i)
                testTriangle(s.triangles[i], i, origin, dir, hit);
            continue;
        }
        uint32_t near = node.leftOrFirst, far = near + 1;
        if (far >= nodeCount)
            continue;
        float tn = boxEntry(s.nodes[near], origin, inv, hit.t),
              tf = boxEntry(s.nodes[far], origin, inv, hit.t);
        if (tn > tf) {
            std::swap(near, far);
            std::swap(tn, tf);
        }
        // Far child first so the near one is visited first.
        if (tf < kMiss && sp < kStackSize) {
            stack[sp] = far;
            entry[sp++] = tf;
        }
        if (tn < kMiss && sp < kStackSize) {
            stack[sp] = near;
            entry[sp++] = tn;
        }
    }
    return hit;
}
Bands visibility(const SceneView &s, Vec3 from, Vec3 to) noexcept {
    Bands result{1, 1, 1, 1};
    Vec3 dir = normalized(to - from);
    float remain = length(to - from);
    for (int layer = 0; layer < 64 && remain > .002f; ++layer) {
        auto h = intersect(s, from, dir, remain - .001f);
        if (h.index == s.triangles.size())
            return result;
        for (size_t b = 0; b < 4; ++b) {
            float t = s.triangles[h.index].transmission[b];
            result[b] *= std::isfinite(t) ? std::clamp(t, 0.f, 1.f) : 0;
        }
        from = from + dir * (h.t + .002f);
        remain -= h.t + .002f;
    }
    return remain <= .002f ? result : Bands{0, 0, 0, 0};
}
cynnl::Status trace(const NacQuery &q, const SceneView &mesh, std::span<NacRaySample> out,
                    TraceConfig cfg) noexcept {
    if (cfg.paths == 0 || cfg.paths > 2048 || cfg.maxBounces > 16 ||
        out.size() != uint64_t(cfg.paths) * (cfg.maxBounces + 1))
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, "Invalid ray trace dimensions");
    std::fill(out.begin(), out.end(), NacRaySample{});
    out[0].energy = visibility(mesh, q.sourcePos, q.listenerPos);
    out[0].direct = 1;
    out[0].delayMs = length(q.sourcePos - q.listenerPos) / 343 * 1000;
    out[0].arrivalDir = normalized(q.sourcePos - q.listenerPos);
    for (uint32_t path = 0; path < cfg.paths; ++path) {
        uint32_t state = pathSeed(cfg.seed, path);
        Vec3 origin = q.sourcePos, dir = sphere(state);
        float distance = 0;
        Bands energy{1, 1, 1, 1};
        for (uint32_t bounce = 0; bounce < cfg.maxBounces; ++bounce) {
            auto h = intersect(mesh, origin, dir, 100000);
            if (h.index == mesh.triangles.size())
                break;
            Vec3 point = origin + dir * h.t;
            distance += h.t;
            auto &tri = mesh.triangles[h.index];
            for (size_t b = 0; b < 4; ++b) {
                float a = std::isfinite(tri.material.absorption[b])
                              ? std::clamp(tri.material.absorption[b], 0.f, 1.f)
                              : 1;
                float t = std::isfinite(tri.transmission[b]) ? std::clamp(tri.transmission[b], 0.f, 1.f) : 0;
                energy[b] *= std::max(0.f, 1 - a - t);
            }
            Vec3 delta = q.listenerPos - point;
            float listenerDistance = length(delta);
            Bands vis = visibility(mesh, point + h.normal * .002f, q.listenerPos);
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
// Binned SAH builder.
struct Prim {
    Vec3 lo, hi, centroid;
    uint32_t index;
};
float halfArea(Vec3 lo, Vec3 hi) noexcept {
    Vec3 e = hi - lo;
    return e.x * e.y + e.y * e.z + e.z * e.x;
}
struct Builder {
    std::vector<Prim> prims;
    std::vector<NacBvhNode> nodes;
    void build(uint32_t nodeIndex, uint32_t begin, uint32_t end, uint32_t depth) {
        Vec3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf}, clo = lo, chi = hi;
        for (uint32_t i = begin; i < end; ++i) {
            lo = minimum(lo, prims[i].lo);
            hi = maximum(hi, prims[i].hi);
            clo = minimum(clo, prims[i].centroid);
            chi = maximum(chi, prims[i].centroid);
        }
        // Padding covers the triangle test's barycentric tolerance and flat (axis-aligned) boxes.
        Vec3 extent = hi - lo;
        float pad = 1e-5f + 1e-4f * std::max({extent.x, extent.y, extent.z});
        nodes[nodeIndex].min = lo - Vec3{pad, pad, pad};
        nodes[nodeIndex].max = hi + Vec3{pad, pad, pad};
        nodes[nodeIndex].leftOrFirst = begin;
        const uint32_t count = end - begin;
        nodes[nodeIndex].count = count;
        if (count <= 2 || depth >= kMaxDepth)
            return;
        float bestCost = kInf;
        uint32_t bestAxis = 3, bestBin = 0;
        for (uint32_t a = 0; a < 3; ++a) {
            float cmin = axis(clo, a), cmax = axis(chi, a);
            if (!(cmax - cmin > 1e-9f))
                continue;
            struct Bin {
                Vec3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf};
                uint32_t n = 0;
            } bins[kBins];
            const float scale = float(kBins) / (cmax - cmin);
            for (uint32_t i = begin; i < end; ++i) {
                auto b = std::min(kBins - 1, uint32_t((axis(prims[i].centroid, a) - cmin) * scale));
                ++bins[b].n;
                bins[b].lo = minimum(bins[b].lo, prims[i].lo);
                bins[b].hi = maximum(bins[b].hi, prims[i].hi);
            }
            float leftArea[kBins - 1];
            uint32_t leftCount[kBins - 1];
            Vec3 blo{kInf, kInf, kInf}, bhi{-kInf, -kInf, -kInf};
            uint32_t n = 0;
            for (uint32_t i = 0; i + 1 < kBins; ++i) {
                n += bins[i].n;
                blo = minimum(blo, bins[i].lo);
                bhi = maximum(bhi, bins[i].hi);
                leftCount[i] = n;
                leftArea[i] = n ? halfArea(blo, bhi) : 0;
            }
            blo = {kInf, kInf, kInf};
            bhi = {-kInf, -kInf, -kInf};
            n = 0;
            for (uint32_t i = kBins - 1; i > 0; --i) {
                n += bins[i].n;
                blo = minimum(blo, bins[i].lo);
                bhi = maximum(bhi, bins[i].hi);
                if (n == 0 || leftCount[i - 1] == 0)
                    continue;
                float cost = float(leftCount[i - 1]) * leftArea[i - 1] + float(n) * halfArea(blo, bhi);
                if (cost < bestCost) {
                    bestCost = cost;
                    bestAxis = a;
                    bestBin = i;
                }
            }
        }
        bool split = bestAxis < 3;
        const float parentArea = halfArea(lo, hi);
        // Leaf when splitting costs more than testing every triangle (traversal step ~ 1 test).
        if (split && parentArea > 0 && 1 + bestCost / parentArea >= float(count) && count <= kMaxLeaf)
            return;
        uint32_t mid = begin;
        if (split) {
            const float cmin = axis(clo, bestAxis), scale = float(kBins) / (axis(chi, bestAxis) - cmin);
            auto it = std::partition(prims.begin() + begin, prims.begin() + end, [&](const Prim &p) {
                return std::min(kBins - 1, uint32_t((axis(p.centroid, bestAxis) - cmin) * scale)) < bestBin;
            });
            mid = uint32_t(it - prims.begin());
        }
        if (mid == begin || mid == end) {
            if (count <= kMaxLeaf)
                return;
            // Coincident centroids: median split on the widest axis keeps the depth logarithmic.
            Vec3 ce = chi - clo;
            uint32_t a = ce.x >= ce.y && ce.x >= ce.z ? 0 : (ce.y >= ce.z ? 1 : 2);
            mid = begin + count / 2;
            std::nth_element(
                prims.begin() + begin, prims.begin() + mid, prims.begin() + end,
                [a](const Prim &x, const Prim &y) { return axis(x.centroid, a) < axis(y.centroid, a); });
        }
        const auto left = uint32_t(nodes.size());
        nodes.emplace_back();
        nodes.emplace_back();
        nodes[nodeIndex].leftOrFirst = left;
        nodes[nodeIndex].count = 0;
        build(left, begin, mid, depth + 1);
        build(left + 1, mid, end, depth + 1);
    }
};
bool finiteVertex(Vec3 v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
} // namespace
cynnl::Result<NacAcousticScene> NacAcousticScene::build(std::span<const NacTriangle> input) {
    if (input.size() > kMaxTriangles)
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, "Too many triangles");
    for (auto &t : input)
        if (!finiteVertex(t.a) || !finiteVertex(t.b) || !finiteVertex(t.c))
            return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, "Non-finite triangle vertex");
    try {
        NacAcousticScene scene;
        if (input.empty())
            return scene;
        Builder b;
        b.prims.resize(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            auto &t = input[i];
            Vec3 lo = minimum(minimum(t.a, t.b), t.c), hi = maximum(maximum(t.a, t.b), t.c);
            b.prims[i] = {lo, hi, (lo + hi) * .5f, uint32_t(i)};
        }
        b.nodes.reserve(2 * input.size());
        b.nodes.emplace_back();
        b.build(0, 0, uint32_t(input.size()), 0);
        scene.triangles_.resize(input.size());
        for (size_t i = 0; i < input.size(); ++i)
            scene.triangles_[i] = input[b.prims[i].index];
        scene.nodes_ = std::move(b.nodes);
        return scene;
    } catch (const std::bad_alloc &) {
        return cynnl::Status::error(cynnl::StatusCode::OutOfRange, "Out of memory building the BVH");
    }
}
uint64_t NacAcousticScene::gpuBytes() const noexcept {
    return uint64_t(triangles_.size()) * sizeof(NacTriangle) + uint64_t(nodes_.size()) * sizeof(NacBvhNode);
}
bool NacAcousticScene::writeGpu(std::span<std::byte> dst) const noexcept {
    if (dst.size() < gpuBytes())
        return false;
    const size_t triangleBytes = triangles_.size() * sizeof(NacTriangle);
    if (triangleBytes)
        std::memcpy(dst.data(), triangles_.data(), triangleBytes);
    if (!nodes_.empty())
        std::memcpy(dst.data() + triangleBytes, nodes_.data(), nodes_.size() * sizeof(NacBvhNode));
    return true;
}
cynnl::Status traceAcousticRays(const NacQuery &q, const NacAcousticScene &scene, std::span<NacRaySample> out,
                                TraceConfig cfg) noexcept {
    return trace(q, {scene.triangles(), scene.nodes()}, out, cfg);
}
cynnl::Status traceAcousticRays(const NacQuery &q, std::span<const NacTriangle> mesh,
                                std::span<NacRaySample> out, TraceConfig cfg) noexcept {
    return trace(q, {mesh, {}}, out, cfg);
}
} // namespace cynac
