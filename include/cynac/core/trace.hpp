// SPDX-License-Identifier: MIT
#pragma once
#include "types.hpp"
#include <cstddef>
#include <vector>
namespace cynac {
// Simple portable triangle scene. Energy absorption + transmission <= 1.
// Vertices are world-space; triangles are double-sided, metres.
struct NacTriangle {
    Vec3 a, b, c;
    NacMaterialAbsorption material{NacMaterialAbsorption::concrete()};
    Bands transmission{};
};
static_assert(sizeof(NacTriangle) == 68);
// maxBounces: reflections really traced (at most 16). What rings after them is computed: more bounces
// follow the first reflections better, they do not make the place ring longer.
struct TraceConfig {
    uint32_t paths = 256, maxBounces = 4, seed = 42;
};
// Bounding volume hierarchy node (GPU ABI: 8 x 32-bit words).
// Interior: count == 0, children are leftOrFirst and leftOrFirst + 1. Leaf: count > 0 triangles
// starting at leftOrFirst (in NacAcousticScene::triangles() order).
struct NacBvhNode {
    Vec3 min;
    uint32_t leftOrFirst = 0;
    Vec3 max;
    uint32_t count = 0;
};
static_assert(sizeof(NacBvhNode) == 32);
// Counts needed by VkNacSession::recordTrace for a scene uploaded with NacAcousticScene::writeGpu.
struct NacSceneLayout {
    uint32_t triangleCount = 0, nodeCount = 0;
};
// Triangle scene with a binned-SAH BVH, built once on the host (allocates; not for the audio
// thread). Traversal costs O(log triangles) per ray instead of O(triangles), on CPU and GPU.
class NacAcousticScene {
  public:
    // Non-finite vertices are rejected. At most kMaxTriangles triangles.
    static cynnl::Result<NacAcousticScene> build(std::span<const NacTriangle>);
    static constexpr uint32_t kMaxTriangles = 1u << 22;
    // Triangles in BVH order (a permutation of the input).
    std::span<const NacTriangle> triangles() const noexcept { return triangles_; }
    std::span<const NacBvhNode> nodes() const noexcept { return nodes_; }
    NacSceneLayout layout() const noexcept { return {uint32_t(triangles_.size()), uint32_t(nodes_.size())}; }
    // GPU buffer layout: triangles (68 bytes each) followed by the nodes (32 bytes each).
    uint64_t gpuBytes() const noexcept;
    // Writes gpuBytes() bytes; returns false if dst is smaller.
    bool writeGpu(std::span<std::byte> dst) const noexcept;

  private:
    std::vector<NacTriangle> triangles_;
    std::vector<NacBvhNode> nodes_;
};
// Output layout per query: paths*(maxBounces+1) NacRaySamples.
// Slot 0 of path 0 is direct; slot bounce+1 is a next-event reflected path.
// Slot 0 of the other paths is the reverberation after the last bounce (Eyring's formula, with the mean
// absorption and the mean free path the paths measured): reflected samples without arrival direction,
// spread down to -60 dB. It needs two paths and one bounce at least.
// Diffuse geometric acoustics; no wave diffraction solver.
cynnl::Status traceAcousticRays(const NacQuery &, const NacAcousticScene &, std::span<NacRaySample>,
                                TraceConfig = {}) noexcept;
// Brute-force reference over an unsorted triangle list (O(triangles) per ray): small scenes only.
cynnl::Status traceAcousticRays(const NacQuery &, std::span<const NacTriangle>, std::span<NacRaySample>,
                                TraceConfig = {}) noexcept;
} // namespace cynac
