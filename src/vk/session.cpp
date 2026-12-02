// SPDX-License-Identifier: MIT
#include <PackAcousticParams.hpp>
#include <PrepareAcousticQueries.hpp>
#include <ResolveAcousticTargets.hpp>
#include <SimulateMultiRoom.hpp>
#include <TraceAcousticRays.hpp>
#include <UnpackAcousticParams.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cynac/vk/session.hpp>
namespace cynac::vk {
namespace {
cynnl::Status fail(const char *m) {
    return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, m);
}
cynnl::Status vkStatus(VkResult r, const char *m) {
    return r == VK_SUCCESS ? cynnl::Status{} : cynnl::Status::error(cynnl::StatusCode::IoError, m);
}
bool enough(BufferSlice s, uint64_t bytes) {
    return s.valid() && s.offset % 4 == 0 && s.size >= bytes;
}
struct Push {
    uint32_t count = 0, rays = 0;
    float maxDelay = 4000, ceiling = 100;
    std::array<float, 4> min{}, max{};
    float door = 0;
    uint32_t seed = 42, pad0 = 0, pad1 = 0;
};
static_assert(sizeof(Push) == 64);
} // namespace
struct VkNacSession::Impl {
    const cynnl::vk::VkContext *ctx = nullptr;
    NacConfig cfg;
    cynnl::vk::VkNetwork net;
    cynnl::vk::GpuBuffer inputs, raw, targets, staging;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkPipeline, 6> pipelines{};
    VkDeviceSize mlpBytes = 0, encBytes = 0;
    VkPhysicalDeviceLimits limits{};
    bool pending = false;
    ~Impl() {
        if (!ctx)
            return;
        auto &t = ctx->table();
        auto d = ctx->device();
        for (auto p : pipelines)
            if (p)
                t.vkDestroyPipeline(d, p, nullptr);
        if (pool)
            t.vkDestroyDescriptorPool(d, pool, nullptr);
        if (layout)
            t.vkDestroyPipelineLayout(d, layout, nullptr);
        if (setLayout)
            t.vkDestroyDescriptorSetLayout(d, setLayout, nullptr);
    }
    Push push(uint32_t n) const {
        Push p;
        p.count = n;
        p.min = {cfg.bounds.min.x, cfg.bounds.min.y, cfg.bounds.min.z, 0};
        p.max = {cfg.bounds.max.x, cfg.bounds.max.y, cfg.bounds.max.z, 0};
        return p;
    }
    void barrier(VkCommandBuffer cmd) const {
        VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        m.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        m.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        m.dstStageMask = m.srcStageMask;
        m.dstAccessMask = m.srcAccessMask;
        VkDependencyInfo info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        info.memoryBarrierCount = 1;
        info.pMemoryBarriers = &m;
        ctx->table().vkCmdPipelineBarrier2(cmd, &info);
    }
    cynnl::Status dispatch(VkCommandBuffer cmd, size_t kernel, BufferSlice in, BufferSlice out, Push p,
                           uint32_t groups, BufferSlice scene = {}) {
        if (!cmd)
            return fail("Null command buffer");
        if (!scene.valid())
            scene = in;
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
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &setLayout;
        VkDescriptorSet set;
        auto &t = ctx->table();
        auto d = ctx->device();
        auto st = vkStatus(t.vkAllocateDescriptorSets(d, &alloc, &set),
                           "Descriptor pool exhausted; recycle after GPU completion");
        if (!st)
            return st;
        if (!scene.valid())
            scene = in;
        std::array<VkDescriptorBufferInfo, 3> buffers{{{in.buffer, in.offset, in.size},
                                                       {out.buffer, out.offset, out.size},
                                                       {scene.buffer, scene.offset, scene.size}}};
        std::array<VkWriteDescriptorSet, 3> writes{};
        for (uint32_t i = 0; i < 3; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i];
        }
        t.vkUpdateDescriptorSets(d, 3, writes.data(), 0, nullptr);
        barrier(cmd);
        t.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[kernel]);
        t.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        t.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
        t.vkCmdDispatch(cmd, groups, 1, 1);
        barrier(cmd);
        return {};
    }
};
VkNacSession::VkNacSession() = default;
VkNacSession::~VkNacSession() = default;
VkNacSession::VkNacSession(VkNacSession &&) noexcept = default;
VkNacSession &VkNacSession::operator=(VkNacSession &&) noexcept = default;
cynnl::Result<VkNacSession> VkNacSession::create(const cynnl::vk::VkContext &ctx, const NacConfig &cfg) {
    if (!validConfig(cfg))
        return fail("Invalid NacConfig");
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physicalDevice(), &props);
    // Baseline dispatch is one-dimensional; large heatmaps fit 65535 workgroups.
    if (cfg.maxInferBatchSize > props.limits.maxComputeWorkGroupCount[0] * 64ull ||
        cfg.maxTrainBatchSize > props.limits.maxComputeWorkGroupCount[0])
        return fail("Batch exceeds Vulkan workgroup limits");
    VkNacSession session;
    session.impl_ = std::make_unique<Impl>();
    auto &s = *session.impl_;
    s.ctx = &ctx;
    s.cfg = cfg;
    s.limits = props.limits;
    cynnl::vk::VkNetworkCreateInfo info;
    info.config = networkConfig(cfg);
    info.maxInferBatchSize = cfg.maxInferBatchSize;
    info.maxTrainBatchSize = cfg.maxTrainBatchSize;
    info.maxBatchSize = cfg.maxInferBatchSize;
    info.enableFusedInference = true;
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
    auto capacity = std::max(cfg.maxInferBatchSize, cfg.maxTrainBatchSize);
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
    auto shape = cynnl::CpuNetwork::create(info.config);
    if (!shape)
        return shape.status();
    s.mlpBytes = shape.value().mlpEmaParams().size() * sizeof(float);
    s.encBytes = shape.value().encEmaParams().size() * sizeof(float);
    if (auto st = buffer(s.staging, s.mlpBytes + s.encBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        !st)
        return st;
    std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
    for (uint32_t i = 0; i < 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sci.bindingCount = 3;
    sci.pBindings = bindings.data();
    auto &t = ctx.table();
    auto d = ctx.device();
    if (auto st = vkStatus(t.vkCreateDescriptorSetLayout(d, &sci, nullptr, &s.setLayout),
                           "Create descriptor layout failed");
        !st)
        return st;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo lci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    lci.setLayoutCount = 1;
    lci.pSetLayouts = &s.setLayout;
    lci.pushConstantRangeCount = 1;
    lci.pPushConstantRanges = &range;
    if (auto st =
            vkStatus(t.vkCreatePipelineLayout(d, &lci, nullptr, &s.layout), "Create pipeline layout failed");
        !st)
        return st;
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12288};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.maxSets = 4096;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = &ps;
    if (auto st =
            vkStatus(t.vkCreateDescriptorPool(d, &pci, nullptr, &s.pool), "Create descriptor pool failed");
        !st)
        return st;
    std::array<std::span<const uint32_t>, 6> code{
        shaders::PrepareAcousticQueries, shaders::PackAcousticParams, shaders::UnpackAcousticParams,
        shaders::ResolveAcousticTargets, shaders::SimulateMultiRoom,  shaders::TraceAcousticRays};
    std::array<const char *, 6> names{"PrepareAcousticQueries", "PackAcousticParams", "UnpackAcousticParams",
                                      "ResolveAcousticTargets", "SimulateMultiRoom",  "TraceAcousticRays"};
    for (size_t i = 0; i < 6; ++i) {
        VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mci.codeSize = code[i].size_bytes();
        mci.pCode = code[i].data();
        VkShaderModule module;
        if (auto st =
                vkStatus(t.vkCreateShaderModule(d, &mci, nullptr, &module), "Create shader module failed");
            !st)
            return st;
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.layout = s.layout;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = names[i];
        auto result = t.vkCreateComputePipelines(d, VK_NULL_HANDLE, 1, &ci, nullptr, &s.pipelines[i]);
        t.vkDestroyShaderModule(d, module, nullptr);
        if (auto st = vkStatus(result, "Create acoustic pipeline failed"); !st)
            return st;
    }
    return session;
}
cynnl::Status VkNacSession::upload(VkQueue q, VkCommandPool p, const CpuNacSession &cpu) {
    if (cpu.network().inputDim() != 10 || cpu.config().preset != impl_->cfg.preset ||
        cpu.config().emaEnabled != impl_->cfg.emaEnabled || cpu.config().bounds != impl_->cfg.bounds ||
        cpu.config().emaDecay != impl_->cfg.emaDecay || cpu.config().learningRate != impl_->cfg.learningRate)
        return fail("CPU/GPU config mismatch");
    return impl_->net.uploadFromCpu(q, p, cpu.network());
}
cynnl::Status VkNacSession::recordInfer(VkCommandBuffer cmd, BufferSlice q, BufferSlice out, uint32_t n) {
    auto &s = *impl_;
    if (n > s.cfg.maxInferBatchSize || !enough(q, uint64_t(n) * 24) || !enough(out, uint64_t(n) * 64))
        return fail("Invalid inference slices/count");
    if (n == 0)
        return {};
    auto st = s.dispatch(cmd, 0, q, s.inputs.slice(), s.push(n), (n + 63) / 64);
    if (!st)
        return st;
    s.net.recordInfer(cmd, s.inputs.slice(), s.raw.slice(), n, true);
    s.barrier(cmd);
    return s.dispatch(cmd, 2, s.raw.slice(), out, s.push(n), (n + 63) / 64);
}
cynnl::Status VkNacSession::recordTrain(VkCommandBuffer cmd, BufferSlice q, BufferSlice target, uint32_t n) {
    auto &s = *impl_;
    if (n > s.cfg.maxTrainBatchSize || !enough(q, uint64_t(n) * 24) || !enough(target, uint64_t(n) * 64))
        return fail("Invalid training slices/count");
    if (n == 0)
        return {};
    auto st = s.dispatch(cmd, 0, q, s.inputs.slice(), s.push(n), (n + 63) / 64);
    if (!st)
        return st;
    st = s.dispatch(cmd, 1, target, s.targets.slice(), s.push(n), (n + 63) / 64);
    if (!st)
        return st;
    s.net.recordTrainStep(cmd, s.inputs.slice(), s.targets.slice(), n);
    s.barrier(cmd);
    return {};
}
cynnl::Status VkNacSession::recordResolve(VkCommandBuffer cmd, BufferSlice rays, BufferSlice out, uint32_t n,
                                          uint32_t count, ResolveConfig cfg) {
    auto &s = *impl_;
    if (n > s.cfg.maxTrainBatchSize || count == 0 || count > 1000000 ||
        !enough(rays, uint64_t(n) * count * 36) || !enough(out, uint64_t(n) * 64))
        return fail("Invalid resolve dimensions");
    if (n == 0)
        return {};
    auto p = s.push(n);
    p.rays = count;
    p.maxDelay = std::isfinite(cfg.maxDelayMs) ? std::clamp(cfg.maxDelayMs, 1.f, 16000.f) : 4000;
    p.ceiling = std::isfinite(cfg.energyCeiling) ? std::clamp(cfg.energyCeiling, .001f, 1e6f) : 100;
    return s.dispatch(cmd, 3, rays, out, p, n);
}
cynnl::Status VkNacSession::recordSimulate(VkCommandBuffer cmd, BufferSlice q, BufferSlice rays, uint32_t n,
                                           uint32_t count, float door, uint32_t seed) {
    auto &s = *impl_;
    uint64_t total = uint64_t(n) * count;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(s.ctx->physicalDevice(), &props);
    if (n > s.cfg.maxTrainBatchSize || count == 0 ||
        total > uint64_t(props.limits.maxComputeWorkGroupCount[0]) * 64 || !enough(q, uint64_t(n) * 24) ||
        !enough(rays, total * 36))
        return fail("Invalid simulator dimensions");
    if (n == 0)
        return {};
    auto p = s.push(n);
    p.rays = count;
    p.door = std::isfinite(door) ? std::clamp(door, 0.f, 1.f) : 0;
    p.seed = seed;
    return s.dispatch(cmd, 4, q, rays, p, uint32_t((total + 63) / 64));
}
cynnl::Status VkNacSession::recordEmaReadback(VkCommandBuffer cmd) {
    auto &s = *impl_;
    if (s.pending || !cmd)
        return fail("EMA readback already pending or null command buffer");
    auto &t = s.ctx->table();
    s.ctx->barrierComputeToTransfer(cmd);
    auto copy = [&](BufferSlice src, VkDeviceSize dest) {
        if (src.size) {
            VkBufferCopy r{src.offset, dest, src.size};
            t.vkCmdCopyBuffer(cmd, src.buffer, s.staging.handle(), 1, &r);
        }
    };
    auto mlp = s.net.mlpFloatParamsBuffer(s.cfg.emaEnabled);
    mlp.size = s.mlpBytes;
    copy(mlp, 0);
    if (s.encBytes) {
        auto enc = s.net.encodingParamsBuffer(s.cfg.emaEnabled);
        enc.size = s.encBytes;
        copy(enc, s.mlpBytes);
    }
    VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    m.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    m.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    m.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    m.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.memoryBarrierCount = 1;
    d.pMemoryBarriers = &m;
    t.vkCmdPipelineBarrier2(cmd, &d);
    s.pending = true;
    return {};
}
cynnl::Status VkNacSession::recordTrace(VkCommandBuffer cmd, BufferSlice q, BufferSlice triangles,
                                        BufferSlice rays, uint32_t n, uint32_t triangleCount,
                                        TraceConfig cfg) {
    auto &s = *impl_;
    uint64_t total = uint64_t(n) * cfg.paths;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(s.ctx->physicalDevice(), &props);
    if (n > s.cfg.maxTrainBatchSize || cfg.paths == 0 || cfg.paths > 2048 || cfg.maxBounces > 16 ||
        triangleCount == 0 || triangleCount > 65536 ||
        total > uint64_t(props.limits.maxComputeWorkGroupCount[0]) * 64 || !enough(q, uint64_t(n) * 24) ||
        !enough(triangles, uint64_t(triangleCount) * 68) || !enough(rays, total * (cfg.maxBounces + 1) * 36))
        return fail("Invalid geometric ray trace dimensions");
    if (n == 0)
        return {};
    auto p = s.push(n);
    p.rays = cfg.paths;
    p.seed = cfg.seed;
    p.pad0 = triangleCount;
    p.pad1 = cfg.maxBounces;
    return s.dispatch(cmd, 5, q, rays, p, uint32_t((total + 63) / 64), triangles);
}
cynnl::Status VkNacSession::consumeEmaReadback(VkFence completion, CpuNacSession &cpu) {
    auto &s = *impl_;
    if (!s.pending || !completion)
        return fail("No readback or missing completion fence");
    auto st =
        vkStatus(s.ctx->table().vkGetFenceStatus(s.ctx->device(), completion), "EMA readback not ready");
    if (!st)
        return st;
    auto &net = cpu.network();
    if (cpu.config().preset != s.cfg.preset || cpu.config().emaEnabled != s.cfg.emaEnabled ||
        cpu.config().bounds != s.cfg.bounds || net.mlpEmaParams().size() * 4 != s.mlpBytes ||
        net.encEmaParams().size() * 4 != s.encBytes)
        return fail("Readback model mismatch");
    auto &mlp = s.cfg.emaEnabled ? net.mlpEmaParams() : net.mlpMasterParams();
    auto &enc = s.cfg.emaEnabled ? net.encEmaParams() : net.encMasterParams();
    st = s.staging.downloadHost(mlp.data(), s.mlpBytes);
    if (!st)
        return st;
    if (s.encBytes) {
        st = s.staging.downloadHost(enc.data(), s.encBytes, s.mlpBytes);
        if (!st)
            return st;
    }
    net.syncDerivedWeights();
    s.pending = false;
    return {};
}
cynnl::Status VkNacSession::recycleDescriptors(VkFence fence) {
    auto &s = *impl_;
    if (!fence)
        return fail("Missing completion fence");
    auto st = vkStatus(s.ctx->table().vkGetFenceStatus(s.ctx->device(), fence), "GPU commands still pending");
    if (!st)
        return st;
    return vkStatus(s.ctx->table().vkResetDescriptorPool(s.ctx->device(), s.pool, 0),
                    "Reset descriptor pool failed");
}
cynnl::vk::VkNetwork &VkNacSession::network() noexcept {
    return impl_->net;
}
} // namespace cynac::vk
