// SPDX-License-Identifier: MIT
#include "vk_harness.hpp"
#include <cynac/core/simulator.hpp>
#include <cynac/vk/session.hpp>
#include <cynnl/vk/profiler.hpp>
#include <iostream>
int gpuBench() {
    VkHarness h;
    std::string reason;
    if (!h.init(reason)) {
        std::cout << "GPU unavailable: " << reason << '\n';
        return 77;
    }
    if (!h.timestampBits) {
        std::cout << "Queue has no timestamp support\n";
        return 77;
    }
    cynac::NacConfig cfg;
    cfg.preset = cynac::NacPreset::Desktop;
    auto cr = cynac::CpuNacSession::create(cfg);
    if (!cr)
        throw std::runtime_error(cr.status().message);
    auto cpu = std::move(cr.value());
    auto gr = cynac::vk::VkNacSession::create(*h.ctx, cfg);
    if (!gr)
        throw std::runtime_error(gr.status().message);
    auto gpu = std::move(gr.value());
    requireVk(gpu.upload(h.queue, h.pool, cpu));
    auto pr = cynnl::vk::VkTimestampProfiler::create(*h.ctx, 2);
    if (!pr)
        throw std::runtime_error(pr.status().message);
    auto profiler = std::move(pr.value());
    for (uint32_t n : {128, 1024, 65536}) {
        std::vector<cynac::NacQuery> q(n);
        for (uint32_t i = 0; i < n; ++i)
            q[i] = {{-4, float(i % 8) * .2f, 1.5f}, {4, 2, 1.5f}};
        auto qb = h.buffer(q.size() * sizeof(q[0])), out = h.buffer(uint64_t(n) * 64);
        requireVk(qb.uploadHost(q.data(), q.size() * sizeof(q[0])));
        double total = 0;
        for (int iter = 0; iter < 6; ++iter) {
            h.run([&](VkCommandBuffer cmd) {
                profiler.reset(cmd, 2);
                profiler.writeTimestamp(cmd, 0, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
                requireVk(gpu.recordInfer(cmd, qb.slice(), out.slice(), n));
                profiler.writeTimestamp(cmd, 1, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
            });
            auto r = profiler.readResults(2);
            if (!r)
                throw std::runtime_error(r.status().message);
            if (iter)
                total += profiler.ticksToMs(r.value()[0], r.value()[1]);
            requireVk(gpu.recycleDescriptors(h.fence));
        }
        std::cout << "GPU fused query " << n << " = " << total / 5 << " ms\n";
    }
    constexpr uint32_t n = 64, raysPer = 32;
    std::vector<cynac::NacQuery> q(n);
    for (auto &x : q)
        x = {{-4, 2, 1.5f}, {4, 2, 1.5f}};
    auto qb = h.buffer(n * sizeof(q[0])),
         rays = h.buffer(uint64_t(n) * raysPer * sizeof(cynac::NacRaySample)), targets = h.buffer(n * 64);
    requireVk(qb.uploadHost(q.data(), n * sizeof(q[0])));
    double total = 0;
    for (int i = 0; i < 10; ++i) {
        h.run([&](VkCommandBuffer cmd) {
            profiler.reset(cmd, 2);
            profiler.writeTimestamp(cmd, 0, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
            requireVk(gpu.recordSimulate(cmd, qb.slice(), rays.slice(), n, raysPer, i >= 5 ? 1.f : 0.f));
            requireVk(gpu.recordResolve(cmd, rays.slice(), targets.slice(), n, raysPer));
            requireVk(gpu.recordTrain(cmd, qb.slice(), targets.slice(), n));
            profiler.writeTimestamp(cmd, 1, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
        });
        auto t = profiler.readResults(2);
        if (!t)
            throw std::runtime_error(t.status().message);
        total += profiler.ticksToMs(t.value()[0], t.value()[1]);
        requireVk(gpu.recycleDescriptors(h.fence));
    }
    std::cout << "GPU simulate+resolve+online train 2048 rays/frame, 64 pairs = " << total / 10 << " ms\n";
    if (h.validationErrors)
        throw std::runtime_error("Vulkan validation failed");
    return 0;
}
