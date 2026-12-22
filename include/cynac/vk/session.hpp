// SPDX-License-Identifier: MIT
#pragma once
#include <cynac/core/session.hpp>
#include <cynac/core/simulator.hpp>
#include <cynac/core/trace.hpp>
#include <cynnl/vk/network.hpp>
#include <memory>
namespace cynac::vk {
using cynnl::vk::BufferSlice;
struct VkNacSessionOptions {
    // 0: descriptor sets are recycled implicitly (no beginFrame needed). N > 0: call
    // beginFrame(slot) once per frame, after the frame that last used `slot` has completed.
    // Ignored when VK_KHR_push_descriptor is enabled on the device (nothing to recycle).
    uint32_t maxFramesInFlight = 0;
};
// Non-owning device/context (the cynnl::vk::VkContext handle is copied). Single recording
// thread. Caller serializes shared scratch, retains buffers, and completes all submissions
// before destruction.
// Synchronisation (same contract as CyNNL 0.3 / 0.4): every record* starts with an entry barrier from
// all prior writes, so consecutive CyNAC/CyNNL calls need no host barrier. Outputs read by a later
// host pass (transfer, host, graphics) need the host's own barrier.
class VkNacSession {
  public:
    VkNacSession();
    ~VkNacSession();
    VkNacSession(VkNacSession &&) noexcept;
    VkNacSession &operator=(VkNacSession &&) noexcept;
    VkNacSession(const VkNacSession &) = delete;
    static cynnl::Result<VkNacSession> create(const cynnl::vk::VkContext &, const NacConfig &,
                                              const VkNacSessionOptions & = {});
    cynnl::Status upload(VkQueue, VkCommandPool, const CpuNacSession &);
    // Frame pacing when maxFramesInFlight > 0 (forwards to the CyNNL network).
    void beginFrame(uint32_t frameSlot) noexcept;
    // Input NacQuery ABI is 6 packed floats; output is 16 packed physical floats.
    cynnl::Status recordInfer(VkCommandBuffer, BufferSlice queries, BufferSlice params, uint32_t count);
    // Targets are physical NacAcousticParams. Packing and query preparation run on GPU.
    // Non-finite gradients skip the step on the GPU (CyNNL 0.3 train state).
    cynnl::Status recordTrain(VkCommandBuffer, BufferSlice queries, BufferSlice targets, uint32_t count);
    cynnl::Status recordResolve(VkCommandBuffer, BufferSlice rays, BufferSlice params, uint32_t count,
                                uint32_t raysPerQuery, ResolveConfig = {});
    // Analytic two-room reference sampler, not a general geometry ray tracer. Uses the simulator's
    // door position and room RT60 (same model as MultiRoomSimulator::sample; GPU random streams
    // differ from the CPU ones).
    cynnl::Status recordSimulate(VkCommandBuffer, BufferSlice queries, BufferSlice rays, uint32_t count,
                                 uint32_t raysPerQuery, const MultiRoomSimulator &, uint32_t seed = 42);
    // Default MultiRoomSimulator with the given door opening.
    cynnl::Status recordSimulate(VkCommandBuffer, BufferSlice queries, BufferSlice rays, uint32_t count,
                                 uint32_t raysPerQuery, float doorOpen, uint32_t seed = 42);
    // General triangle geometry, diffuse multi-bounce paths + shadow connections.
    // Output count per query = paths*(maxBounces+1), suitable for recordResolve. A second pass adds the
    // reverberation after the last bounce, as traceAcousticRays does.
    // `scene` holds NacAcousticScene::writeGpu() bytes; layout = NacAcousticScene::layout().
    // BVH traversal (O(log triangles) per ray), same results as traceAcousticRays(query, scene, ...).
    cynnl::Status recordTrace(VkCommandBuffer, BufferSlice queries, BufferSlice scene, BufferSlice rays,
                              uint32_t count, NacSceneLayout layout, TraceConfig = {});
    // Unsorted NacTriangle array, brute force (<= 65536 triangles; prefer the BVH overload).
    cynnl::Status recordTrace(VkCommandBuffer, BufferSlice queries, BufferSlice triangles, BufferSlice rays,
                              uint32_t count, uint32_t triangleCount, TraceConfig = {});
    // One staging slot (CyNNL recordWeightsReadback). Record after training; ends with a
    // barrier to the host. No queue submission or wait here.
    cynnl::Status recordEmaReadback(VkCommandBuffer);
    // Fence must belong to the submission containing recordEmaReadback and must remain signaled
    // through this call. No waiting: an unsignaled fence returns StatusCode::OutOfRange, a device
    // error returns StatusCode::DeviceError. Belongs to the training side of the CPU session: another
    // thread may infer meanwhile.
    cynnl::Status consumeEmaReadback(VkFence completion, CpuNacSession &);
    cynnl::vk::VkNetwork &network() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace cynac::vk
