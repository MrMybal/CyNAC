// SPDX-License-Identifier: MIT
#pragma once
#include <cynac/core/session.hpp>
#include <cynac/core/trace.hpp>
#include <cynnl/vk/network.hpp>
#include <memory>
namespace cynac::vk {
using cynnl::vk::BufferSlice;
// Non-owning device/context. Single recording thread. Caller serializes shared
// scratch, retains buffers, and completes all submissions before destruction.
class VkNacSession {
  public:
    VkNacSession();
    ~VkNacSession();
    VkNacSession(VkNacSession &&) noexcept;
    VkNacSession &operator=(VkNacSession &&) noexcept;
    VkNacSession(const VkNacSession &) = delete;
    static cynnl::Result<VkNacSession> create(const cynnl::vk::VkContext &, const NacConfig &);
    cynnl::Status upload(VkQueue, VkCommandPool, const CpuNacSession &);
    // Input NacQuery ABI is 6 packed floats; output is 16 packed physical floats.
    cynnl::Status recordInfer(VkCommandBuffer, BufferSlice queries, BufferSlice params, uint32_t count);
    // Targets are physical NacAcousticParams. Packing and query preparation run on GPU.
    cynnl::Status recordTrain(VkCommandBuffer, BufferSlice queries, BufferSlice targets, uint32_t count);
    cynnl::Status recordResolve(VkCommandBuffer, BufferSlice rays, BufferSlice params, uint32_t count,
                                uint32_t raysPerQuery, ResolveConfig = {});
    // Analytic two-room reference sampler, not a general geometry ray tracer.
    cynnl::Status recordSimulate(VkCommandBuffer, BufferSlice queries, BufferSlice rays, uint32_t count,
                                 uint32_t raysPerQuery, float doorOpen, uint32_t seed = 42);
    // General triangle geometry, diffuse multi-bounce paths + shadow connections.
    // Output count per query = paths*(maxBounces+1), suitable for recordResolve.
    cynnl::Status recordTrace(VkCommandBuffer, BufferSlice queries, BufferSlice triangles, BufferSlice rays,
                              uint32_t count, uint32_t triangleCount, TraceConfig = {});
    // One staging slot. record after training. No queue submission or wait here.
    cynnl::Status recordEmaReadback(VkCommandBuffer);
    // Fence must belong to the submission containing recordEmaReadback and must
    // remain signaled through this call. No waiting; VK_NOT_READY is returned as status.
    cynnl::Status consumeEmaReadback(VkFence completion, CpuNacSession &);
    // Reset only after all command buffers referencing our descriptor sets completed.
    cynnl::Status recycleDescriptors(VkFence completion);
    cynnl::vk::VkNetwork &network() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cynac::vk
