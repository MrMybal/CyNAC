// SPDX-License-Identifier: MIT
#include <ExtendReverbTail_spv.hpp>
#include <PackAcousticParams_spv.hpp>
#include <PrepareAcousticQueries_spv.hpp>
#include <ResolveAcousticTargets_spv.hpp>
#include <SimulateMultiRoom_spv.hpp>
#include <TraceAcousticRays_spv.hpp>
#include <UnpackAcousticParams_spv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cynac/vk/session.hpp>
#include <cynnl/vk/compute_kernel.hpp>
#include <vector>
namespace cynac::vk {
namespace {
cynnl::Status fail(const char *m) {
    return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, m);
}
bool enough(BufferSlice s, uint64_t bytes) {
    return s.valid() && s.offset % 4 == 0 && s.size >= bytes;
}
struct Push {
    uint32_t count = 0, rays = 0;
    float maxDelay = 4000, ceiling = 100;
    std::array<float, 4> min{}, max{};
    float door = 0;
    uint32_t seed = 42, triangleCount = 0, maxBounces = 0;
    std::array<float, 3> doorCenter{0, 0, 1.5f};
    uint32_t nodeCount = 0;
    std::array<float, 4> leftRt{}, rightRt{};
};
// Matches `struct Push` in shaders/kernels/acoustics.slang (<= 128 bytes, the guaranteed minimum).
static_assert(sizeof(Push) == 112);
enum Kernel : size_t { Prepare, Pack, Unpack, Resolve, Simulate, Trace, Tail, KernelCount };
} // namespace
struct VkNacSession::Impl {
    cynnl::vk::VkContext ctx;
    NacConfig cfg;
    cynnl::vk::VkNetwork net;
    cynnl::vk::GpuBuffer inputs, raw, targets, staging;
    std::array<cynnl::vk::ComputeKernel, KernelCount> kernels;
    cynnl::vk::DescriptorArena arena; // only without VK_KHR_push_descriptor
    cynnl::vk::WeightSet emaSet = cynnl::vk::WeightSet::Ema;
    std::vector<uint8_t> readback;
    bool pending = false;
    Push push(uint32_t n) const {
        Push p;
        p.count = n;
        p.min = {cfg.bounds.min.x, cfg.bounds.min.y, cfg.bounds.min.z, 0};
        p.max = {cfg.bounds.max.x, cfg.bounds.max.y, cfg.bounds.max.z, 0};
        return p;
    }
    cynnl::Status dispatch(VkCommandBuffer cmd, Kernel kernel, BufferSlice in, BufferSlice out, const Push &p,
                           uint64_t groups, BufferSlice scene = {}) {
        if (!scene.valid())
            scene = in;
        const auto &limits = ctx.limits();
        for (auto slice : {in, out, scene}) {
            if (!slice.valid() || slice.offset % limits.minStorageBufferOffsetAlignment != 0 ||
                slice.size > limits.maxStorageBufferRange)
                return fail("Storage buffer slice exceeds Vulkan range/alignment limits");
        }
        auto overlap = [](BufferSlice a, BufferSlice b) {
            return a.buffer == b.buffer && a.offset < b.offset + b.size && b.offset < a.offset + a.size;
        };
        if (overlap(in, out) || overlap(scene, out))
            return fail("Acoustic pass requires non-overlapping input/output slices");
        const std::array<BufferSlice, 3> buffers{in, out, scene};
        auto &k = kernels[kernel];
        if (auto st = k.bind(cmd, buffers, &p, sizeof(p), arena.valid() ? &arena : nullptr); !st)
            return st;
        k.dispatchLinear(cmd, groups);
        return {};
    }
};
namespace {
cynnl::Status require(bool initialized) {
    return initialized ? cynnl::Status{} : fail("Uninitialized VkNacSession");
}
} // namespace
VkNacSession::VkNacSession() = default;
VkNacSession::~VkNacSession() = default;
VkNacSession::VkNacSession(VkNacSession &&) noexcept = default;
VkNacSession &VkNacSession::operator=(VkNacSession &&) noexcept = default;
cynnl::Result<VkNacSession> VkNacSession::create(const cynnl::vk::VkContext &ctx, const NacConfig &cfg,
                                                 const VkNacSessionOptions &options) {
    if (!validConfig(cfg))
        return fail("Invalid NacConfig");
    if (!ctx.valid())
        return fail("Invalid VkContext");
    const auto capacity = std::max(cfg.maxInferBatchSize, cfg.maxTrainBatchSize);
    const uint64_t range = ctx.limits().maxStorageBufferRange;
    if (uint64_t(capacity) * 40 > range || uint64_t(cfg.maxInferBatchSize) * 64 > range)
        return fail("Batch exceeds maxStorageBufferRange");
    VkNacSession session;
    session.impl_ = std::make_unique<Impl>();
    auto &s = *session.impl_;
    s.ctx = ctx;
    s.cfg = cfg;
    s.emaSet = cfg.emaEnabled ? cynnl::vk::WeightSet::Ema : cynnl::vk::WeightSet::Master;
    cynnl::vk::VkNetworkCreateInfo info;
    info.config = networkConfig(cfg);
    info.maxInferBatchSize = cfg.maxInferBatchSize;
    info.maxTrainBatchSize = cfg.maxTrainBatchSize;
    info.maxBatchSize = cfg.maxInferBatchSize;
    info.enableFusedInference = true;
    info.maxFramesInFlight = options.maxFramesInFlight;
    // Portable FP16 path avoids optional cooperative matrix/vector requirements.
    info.inferBackend = cynnl::ExecutionBackend::GpuFp16;
    info.trainBackend = cynnl::ExecutionBackend::GpuFp16;
    auto net = cynnl::vk::VkNetwork::create(ctx, info);
    if (!net)
        return net.status();
    s.net = std::move(net.value());
    auto buffer = [&](cynnl::vk::GpuBuffer &dst, VkDeviceSize bytes, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags mem) {
        auto r = cynnl::vk::GpuBuffer::create(ctx, bytes, usage, mem);
        if (!r)
            return r.status();
        dst = std::move(r.value());
        return cynnl::Status{};
    };
    auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (auto st = buffer(s.inputs, VkDeviceSize(capacity) * 40, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        !st)
        return st;
    if (auto st = buffer(s.raw, VkDeviceSize(cfg.maxInferBatchSize) * 64, usage,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        !st)
        return st;
    if (auto st = buffer(s.targets, VkDeviceSize(cfg.maxTrainBatchSize) * 64, usage,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        !st)
        return st;
    const uint64_t readbackBytes = s.net.weightsReadbackBytes(s.emaSet);
    if (auto st = buffer(s.staging, readbackBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        !st)
        return st;
    s.readback.resize(readbackBytes);
    const std::array<std::span<const uint32_t>, KernelCount> code{
        shaders::getPrepareAcousticQueriesSpv(), shaders::getPackAcousticParamsSpv(),
        shaders::getUnpackAcousticParamsSpv(),   shaders::getResolveAcousticTargetsSpv(),
        shaders::getSimulateMultiRoomSpv(),      shaders::getTraceAcousticRaysSpv(),
        shaders::getExtendReverbTailSpv()};
    const std::array<const char *, KernelCount> names{
        "PrepareAcousticQueries", "PackAcousticParams", "UnpackAcousticParams", "ResolveAcousticTargets",
        "SimulateMultiRoom",      "TraceAcousticRays",  "ExtendReverbTail"};
    for (size_t i = 0; i < KernelCount; ++i) {
        cynnl::vk::ComputeKernelDesc desc;
        desc.spirv = code[i];
        desc.entryPoint = names[i];
        desc.storageBufferCount = 3;
        desc.pushConstantBytes = sizeof(Push);
        auto k = cynnl::vk::ComputeKernel::create(ctx, desc);
        if (!k)
            return k.status();
        s.kernels[i] = std::move(k.value());
    }
    if (!s.kernels[0].usesPushDescriptors()) {
        cynnl::vk::DescriptorArenaDesc ad;
        ad.frameSlots = std::max(1u, options.maxFramesInFlight ? options.maxFramesInFlight : 3u);
        ad.maxBuffersPerSet = 3;
        auto arena = cynnl::vk::DescriptorArena::create(ctx, ad);
        if (!arena)
            return arena.status();
        s.arena = std::move(arena.value());
    }
    return session;
}
cynnl::Status VkNacSession::upload(VkQueue q, VkCommandPool p, const CpuNacSession &cpu) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    if (cpu.config().bounds != impl_->cfg.bounds)
        return fail("CPU/GPU bounds mismatch");
    if (auto st = cynnl::checkCompatible(cpu.network().config(), impl_->net.config()); !st)
        return st;
    return impl_->net.uploadFromCpu(q, p, cpu.network());
}
void VkNacSession::beginFrame(uint32_t slot) noexcept {
    if (!impl_)
        return;
    impl_->net.beginFrame(slot);
    if (impl_->arena.valid())
        impl_->arena.beginFrame(slot % impl_->arena.frameSlotCount());
}
cynnl::Status VkNacSession::recordInfer(VkCommandBuffer cmd, BufferSlice q, BufferSlice out, uint32_t n) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    auto &s = *impl_;
    if (!cmd || n > s.cfg.maxInferBatchSize || !enough(q, uint64_t(n) * 24) || !enough(out, uint64_t(n) * 64))
        return fail("Invalid inference slices/count");
    if (n == 0)
        return {};
    auto inputs = s.inputs.slice(0, VkDeviceSize(n) * 40), raw = s.raw.slice(0, VkDeviceSize(n) * 64);
    if (auto st = s.net.validateInfer(inputs, raw, n); !st)
        return st;
    s.ctx.barrierAllComputeTransfer(cmd);
    if (auto st = s.dispatch(cmd, Prepare, q, inputs, s.push(n), (n + 63) / 64); !st)
        return st;
    // CyNNL starts with its own entry barrier (our Prepare writes are visible).
    if (auto st = s.net.recordInfer(cmd, inputs, raw, n, true); !st)
        return st;
    s.ctx.barrierComputeToCompute(cmd);
    return s.dispatch(cmd, Unpack, raw, out, s.push(n), (n + 63) / 64);
}
cynnl::Status VkNacSession::recordTrain(VkCommandBuffer cmd, BufferSlice q, BufferSlice target, uint32_t n) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    auto &s = *impl_;
    if (!cmd || n > s.cfg.maxTrainBatchSize || !enough(q, uint64_t(n) * 24) ||
        !enough(target, uint64_t(n) * 64))
        return fail("Invalid training slices/count");
    if (n == 0)
        return {};
    auto inputs = s.inputs.slice(0, VkDeviceSize(n) * 40), packed = s.targets.slice(0, VkDeviceSize(n) * 64);
    if (auto st = s.net.validateTrainStep(inputs, packed, n); !st)
        return st;
    s.ctx.barrierAllComputeTransfer(cmd);
    if (auto st = s.dispatch(cmd, Prepare, q, inputs, s.push(n), (n + 63) / 64); !st)
        return st;
    if (auto st = s.dispatch(cmd, Pack, target, packed, s.push(n), (n + 63) / 64); !st)
        return st;
    return s.net.recordTrainStep(cmd, inputs, packed, n);
}
cynnl::Status VkNacSession::recordResolve(VkCommandBuffer cmd, BufferSlice rays, BufferSlice out, uint32_t n,
                                          uint32_t count, ResolveConfig cfg) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    auto &s = *impl_;
    if (!cmd || n > s.cfg.maxTrainBatchSize || count == 0 || count > 1000000 ||
        !enough(rays, uint64_t(n) * count * 36) || !enough(out, uint64_t(n) * 64))
        return fail("Invalid resolve dimensions");
    if (n == 0)
        return {};
    auto p = s.push(n);
    p.rays = count;
    p.maxDelay = std::isfinite(cfg.maxDelayMs) ? std::clamp(cfg.maxDelayMs, 1.f, 16000.f) : 4000;
    p.ceiling = std::isfinite(cfg.energyCeiling) ? std::clamp(cfg.energyCeiling, .001f, 1e6f) : 100;
    s.ctx.barrierAllComputeTransfer(cmd);
    return s.dispatch(cmd, Resolve, rays, out, p, n);
}
cynnl::Status VkNacSession::recordSimulate(VkCommandBuffer cmd, BufferSlice q, BufferSlice rays, uint32_t n,
                                           uint32_t count, float door, uint32_t seed) {
    MultiRoomSimulator sim;
    sim.doorOpen = door;
    return recordSimulate(cmd, q, rays, n, count, sim, seed);
}
cynnl::Status VkNacSession::recordSimulate(VkCommandBuffer cmd, BufferSlice q, BufferSlice rays, uint32_t n,
                                           uint32_t count, const MultiRoomSimulator &sim, uint32_t seed) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    auto &s = *impl_;
    const uint64_t total = uint64_t(n) * count;
    const Vec3 door = sim.doorCenter;
    if (!cmd || n > s.cfg.maxTrainBatchSize || count == 0 || total > UINT32_MAX ||
        !enough(q, uint64_t(n) * 24) || !enough(rays, total * 36) || !std::isfinite(door.x + door.y + door.z))
        return fail("Invalid simulator dimensions or door position");
    if (n == 0)
        return {};
    auto p = s.push(n);
    p.rays = count;
    p.door = std::isfinite(sim.doorOpen) ? std::clamp(sim.doorOpen, 0.f, 1.f) : 0;
    p.seed = seed;
    p.doorCenter = {door.x, door.y, door.z};
    p.leftRt = sim.leftRt60();
    p.rightRt = sim.rightRt60();
    s.ctx.barrierAllComputeTransfer(cmd);
    return s.dispatch(cmd, Simulate, q, rays, p, (total + 63) / 64);
}
cynnl::Status VkNacSession::recordTrace(VkCommandBuffer cmd, BufferSlice q, BufferSlice triangles,
                                        BufferSlice rays, uint32_t n, uint32_t triangleCount,
                                        TraceConfig cfg) {
    // Unsorted triangle list: brute force, bounded to keep one dispatch well under a TDR.
    if (triangleCount > 65536)
        return fail("Brute-force trace is limited to 65536 triangles: use a NacAcousticScene (BVH)");
    return recordTrace(cmd, q, triangles, rays, n, NacSceneLayout{triangleCount, 0}, cfg);
}
cynnl::Status VkNacSession::recordTrace(VkCommandBuffer cmd, BufferSlice q, BufferSlice scene,
                                        BufferSlice rays, uint32_t n, NacSceneLayout layout,
                                        TraceConfig cfg) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    auto &s = *impl_;
    const uint64_t total = uint64_t(n) * cfg.paths;
    const uint64_t sceneBytes = uint64_t(layout.triangleCount) * sizeof(NacTriangle) +
                                uint64_t(layout.nodeCount) * sizeof(NacBvhNode);
    if (!cmd || n > s.cfg.maxTrainBatchSize || cfg.paths == 0 || cfg.paths > 2048 || cfg.maxBounces > 16 ||
        layout.triangleCount == 0 || layout.triangleCount > NacAcousticScene::kMaxTriangles ||
        layout.nodeCount > 2 * layout.triangleCount || total * (cfg.maxBounces + 1) > UINT32_MAX ||
        !enough(q, uint64_t(n) * 24) || !enough(scene, sceneBytes) ||
        !enough(rays, total * (cfg.maxBounces + 1) * 36))
        return fail("Invalid geometric ray trace dimensions");
    if (n == 0)
        return {};
    auto p = s.push(n);
    p.rays = cfg.paths;
    p.seed = cfg.seed;
    p.triangleCount = layout.triangleCount;
    p.nodeCount = layout.nodeCount;
    p.maxBounces = cfg.maxBounces;
    s.ctx.barrierAllComputeTransfer(cmd);
    if (auto st = s.dispatch(cmd, Trace, q, rays, p, (total + 63) / 64, scene); !st)
        return st;
    if (cfg.maxBounces == 0 || cfg.paths == 1) // no bounce to continue, or no free slot for the tail
        return {};
    s.ctx.barrierComputeToCompute(cmd);
    return s.dispatch(cmd, Tail, q, rays, p, n, scene);
}
cynnl::Status VkNacSession::recordEmaReadback(VkCommandBuffer cmd) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    auto &s = *impl_;
    if (s.pending || !cmd)
        return fail("EMA readback already pending or null command buffer");
    if (auto st = s.net.recordWeightsReadback(cmd, s.staging.slice(), s.emaSet); !st)
        return st;
    s.pending = true;
    return {};
}
cynnl::Status VkNacSession::consumeEmaReadback(VkFence completion, CpuNacSession &cpu) {
    if (auto st = require(impl_ != nullptr); !st)
        return st;
    auto &s = *impl_;
    if (!s.pending || !completion)
        return fail("No readback or missing completion fence");
    const VkResult r = s.ctx.table().vkGetFenceStatus(s.ctx.device(), completion);
    if (r == VK_NOT_READY)
        return cynnl::Status::error(cynnl::StatusCode::OutOfRange, "EMA readback not ready");
    if (r != VK_SUCCESS)
        return cynnl::Status::deviceError(r, "vkGetFenceStatus failed");
    if (cpu.config().bounds != s.cfg.bounds)
        return fail("Readback model mismatch");
    if (auto st = s.staging.downloadHost(s.readback.data(), s.readback.size()); !st)
        return st;
    // checkCompatible + syncDerivedWeights are done by CyNNL.
    if (auto st = s.net.applyWeightsReadback(s.readback.data(), s.readback.size(), cpu.network(), s.emaSet);
        !st)
        return st;
    cpu.syncInference();
    s.pending = false;
    return {};
}
cynnl::vk::VkNetwork &VkNacSession::network() noexcept {
    return impl_->net;
}
} // namespace cynac::vk
