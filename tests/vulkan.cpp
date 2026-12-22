// SPDX-License-Identifier: MIT
#include "scene_fixture.hpp"
#include "vk_harness.hpp"
#include <algorithm>
#include <array>
#include <cynac/core/simulator.hpp>
#include <cynac/vk/session.hpp>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
namespace {
void check(bool b, const char *s) {
    if (!b)
        throw std::runtime_error(s);
}
float difference(const cynac::NacAcousticParams &a, const cynac::NacAcousticParams &b) {
    auto x = cynac::packParams(a), y = cynac::packParams(b);
    float d = 0;
    for (size_t k = 0; k < 16; ++k)
        d = std::max(d, std::fabs(x[k] - y[k]));
    return d;
}
void parity(VkHarness &h, cynac::NacPreset preset = cynac::NacPreset::Lite) {
    using namespace cynac;
    constexpr uint32_t n = 64, raysPer = 256;
    NacConfig cfg;
    cfg.preset = preset;
    cfg.maxTrainBatchSize = n;
    cfg.emaDecay = .9f;
    auto cpuResult = CpuNacSession::create(cfg);
    check(cpuResult.ok(), "CPU create");
    auto cpu = std::move(cpuResult.value());
    auto gpuResult = vk::VkNacSession::create(*h.ctx, cfg);
    check(gpuResult.ok(), gpuResult.status().message.c_str());
    auto gpu = std::move(gpuResult.value());
    requireVk(gpu.upload(h.queue, h.pool, cpu));
    check(gpu.network().maxInferBatchSize() == cfg.maxInferBatchSize &&
              gpu.network().maxTrainBatchSize() == n,
          "separate batch capacities");
    check(gpu.network().isFusedInferenceActive(), "fused inference inactive");
    std::array<NacQuery, n> queries;
    std::array<NacAcousticParams, n> expected{}, actual{}, pred{};
    std::vector<NacRaySample> rays(n * raysPer);
    MultiRoomSimulator sim;
    sim.doorOpen = 1;
    for (size_t i = 0; i < n; ++i) {
        float side = i < 32 ? -1.f : 1.f;
        queries[i] = {{side * (2 + float(i % 8) * .5f), float(i % 4) * .3f, 1.5f}, {side * 8, 2, 1.5f}};
        sim.sample(queries[i], std::span(rays).subspan(i * raysPer, raysPer), 42 + i);
        expected[i] = resolveAcousticTargets(std::span(rays).subspan(i * raysPer, raysPer));
    }
    // Exercise invalid ray filtering on identical CPU/GPU data.
    rays[0].energy[0] = std::numeric_limits<float>::infinity();
    rays[2].delayMs = std::numeric_limits<float>::quiet_NaN();
    expected[0] = resolveAcousticTargets(std::span(rays).first(raysPer));
    auto qbuf = h.buffer(sizeof(queries)), rbuf = h.buffer(rays.size() * sizeof(NacRaySample)),
         pbuf = h.buffer(sizeof(actual)), tbuf = h.buffer(sizeof(expected));
    requireVk(qbuf.uploadHost(queries.data(), sizeof(queries)));
    requireVk(rbuf.uploadHost(rays.data(), rays.size() * sizeof(NacRaySample)));
    requireVk(tbuf.uploadHost(expected.data(), sizeof(expected)));
    h.run([&](VkCommandBuffer cmd) {
        requireVk(gpu.recordResolve(cmd, rbuf.slice(), pbuf.slice(), n, raysPer));
    });
    requireVk(pbuf.downloadHost(actual.data(), sizeof(actual)));
    float maxResolve = 0;
    for (size_t i = 0; i < n; ++i)
        maxResolve = std::max(maxResolve, difference(expected[i], actual[i]));
    std::cout << "resolve packed max error=" << maxResolve << '\n';
    check(maxResolve < 2e-4f, "CPU/GPU resolve parity");
    // Audit B3: perfect decays, cut by the window or going on after it, and a direct sound after it.
    {
        const std::array<float, 6> times{.06f, .12f, .5f, 2.f, 4.f, 7.5f};
        constexpr uint32_t kSamples = 64000;
        auto decays = h.buffer(times.size() * kSamples * sizeof(NacRaySample)),
             resolved = h.buffer(times.size() * sizeof(NacAcousticParams));
        float worstDecay = 0, maxDecay = 0;
        for (float window : {500.f, 4000.f})
            for (bool whole : {false, true}) {
                std::vector<NacRaySample> all;
                std::array<NacAcousticParams, times.size()> onCpu{}, onGpu{};
                for (size_t i = 0; i < times.size(); ++i) {
                    auto one = decayFixture(times[i], whole ? 16000 : window);
                    one.resize(kSamples);
                    one.back() = {{.5f, .5f, .5f, .5f}, {0, 1, 0}, window + 100, 1};
                    onCpu[i] = resolveAcousticTargets(one, {window, 100});
                    all.insert(all.end(), one.begin(), one.end());
                }
                requireVk(decays.uploadHost(all.data(), all.size() * sizeof(NacRaySample)));
                h.run([&](VkCommandBuffer cmd) {
                    requireVk(gpu.recordResolve(cmd, decays.slice(), resolved.slice(), uint32_t(times.size()),
                                                kSamples, {window, 100}));
                });
                requireVk(resolved.downloadHost(onGpu.data(), sizeof(onGpu)));
                for (size_t i = 0; i < times.size(); ++i) {
                    maxDecay = std::max(maxDecay, difference(onCpu[i], onGpu[i]));
                    worstDecay = std::max(worstDecay, std::fabs(onGpu[i].rt60[1] / times[i] - 1));
                    check(onGpu[i].transmission[0] == .5f, "the window cuts the direct sound on the GPU");
                }
            }
        std::cout << "GPU perfect decays: RT60 worst error " << worstDecay * 100
                  << "%, packed difference with the CPU " << maxDecay << '\n';
        check(worstDecay < .02f, "GPU RT60 of a perfect decay");
        check(maxDecay < 2e-4f, "CPU/GPU decay parity");
    }
    h.run([&](VkCommandBuffer cmd) { requireVk(gpu.recordInfer(cmd, qbuf.slice(), pbuf.slice(), n)); });
    requireVk(pbuf.downloadHost(actual.data(), sizeof(actual)));
    requireVk(cpu.infer(queries, pred));
    float maxInfer = 0;
    for (size_t i = 0; i < n; ++i)
        maxInfer = std::max(maxInfer, difference(pred[i], actual[i]));
    std::cout << "fused query packed max error=" << maxInfer << '\n';
    check(maxInfer < .015f, "CPU/GPU query parity");
    // Compare online learning from identical initial weights, allowing FP16 rounding.
    for (int step = 0; step < 12; ++step) {
        auto l = cpu.train(queries, expected);
        check(l.ok(), "CPU online step");
        h.run([&](VkCommandBuffer cmd) { requireVk(gpu.recordTrain(cmd, qbuf.slice(), tbuf.slice(), n)); });
    }
    h.run([&](VkCommandBuffer cmd) {
        requireVk(gpu.recordInfer(cmd, qbuf.slice(), pbuf.slice(), n));
        requireVk(gpu.recordEmaReadback(cmd));
        check(!gpu.consumeEmaReadback(h.fence, cpu).ok(), "unsignaled readback accepted");
    });
    requireVk(pbuf.downloadHost(actual.data(), sizeof(actual)));
    requireVk(cpu.infer(queries, pred));
    float trainError = 0;
    for (size_t i = 0; i < n; ++i)
        trainError = std::max(trainError, difference(pred[i], actual[i]));
    std::cout << "online CPU/GPU packed max error=" << trainError << '\n';
    check(trainError < .06f, "CPU/GPU online training parity");
    requireVk(gpu.consumeEmaReadback(h.fence, cpu));
    requireVk(cpu.infer(queries, pred));
    float readbackError = 0;
    for (size_t i = 0; i < n; ++i)
        readbackError = std::max(readbackError, difference(pred[i], actual[i]));
    std::cout << "EMA GPU->CPU packed max error=" << readbackError << '\n';
    check(readbackError < .015f, "GPU EMA readback parity");
    LockFreeAcousticReader reader(n);
    requireVk(cpu.publish(queries, reader, 7));
    uint64_t gen = 0;
    check(reader.read(pred, gen) && gen == 7, "EMA CPU reader publication");
}
void geometry(VkHarness &h) {
    using namespace cynac;
    std::array<NacTriangle, 2> wall;
    wall[0] = {
        {0, -10, -10}, {0, 10, -10}, {0, 10, 10}, NacMaterialAbsorption::wood(), {.2f, .1f, .02f, .005f}};
    wall[1] = {
        {0, -10, -10}, {0, 10, 10}, {0, -10, 10}, NacMaterialAbsorption::wood(), {.2f, .1f, .02f, .005f}};
    NacQuery q{{-4, 1, 1.5f}, {4, 2, 1.5f}};
    TraceConfig tc;
    tc.paths = 64;
    tc.maxBounces = 2;
    std::vector<NacRaySample> cpuRays(tc.paths * (tc.maxBounces + 1)), gpuRays(cpuRays.size());
    requireVk(traceAcousticRays(q, wall, cpuRays, tc));
    auto qb = h.buffer(sizeof(q)), scene = h.buffer(sizeof(wall)),
         out = h.buffer(cpuRays.size() * sizeof(NacRaySample));
    requireVk(qb.uploadHost(&q, sizeof(q)));
    requireVk(scene.uploadHost(wall.data(), sizeof(wall)));
    NacConfig cfg;
    cfg.maxInferBatchSize = 64;
    cfg.maxTrainBatchSize = 1;
    auto gr = vk::VkNacSession::create(*h.ctx, cfg);
    check(gr.ok(), gr.status().message.c_str());
    auto gpu = std::move(gr.value());
    h.run([&](VkCommandBuffer cmd) {
        requireVk(gpu.recordTrace(cmd, qb.slice(), scene.slice(), out.slice(), 1, uint32_t(wall.size()), tc));
    });
    requireVk(out.downloadHost(gpuRays.data(), gpuRays.size() * sizeof(NacRaySample)));
    auto a = resolveAcousticTargets(cpuRays), b = resolveAcousticTargets(gpuRays);
    check(std::fabs(a.transmission[3] - .005f) < 1e-5f, "geometric wall occlusion");
    std::cout << "geometric trace packed error=" << difference(a, b) << '\n';
    if (difference(a, b) >= .001f) {
        auto av = packParams(a), bv = packParams(b);
        for (size_t k = 0; k < 16; ++k)
            std::cout << k << ": CPU=" << av[k] << " GPU=" << bv[k] << '\n';
        for (size_t k = 0; k < std::min(cpuRays.size(), size_t(9)); ++k)
            std::cout << "ray " << k << " e=" << cpuRays[k].energy[0] << "/" << gpuRays[k].energy[0] << ","
                      << gpuRays[k].energy[1] << "," << gpuRays[k].energy[2] << "," << gpuRays[k].energy[3]
                      << " delay=" << cpuRays[k].delayMs << "/" << gpuRays[k].delayMs << '\n';
    }
    check(difference(a, b) < .001f, "CPU/GPU geometric ray parity");
    // Same side of the wall exercises diffuse reflected paths and shadow connections.
    q.listenerPos = {-3, 2, 1.5f};
    requireVk(traceAcousticRays(q, wall, cpuRays, tc));
    requireVk(qb.uploadHost(&q, sizeof(q)));
    h.run([&](VkCommandBuffer cmd) {
        requireVk(gpu.recordTrace(cmd, qb.slice(), scene.slice(), out.slice(), 1, uint32_t(wall.size()), tc));
    });
    requireVk(out.downloadHost(gpuRays.data(), gpuRays.size() * sizeof(NacRaySample)));
    a = resolveAcousticTargets(cpuRays);
    b = resolveAcousticTargets(gpuRays);
    std::cout << "geometric reflected packed error=" << difference(a, b) << '\n';
    check(a.wetDb[0] > -70 && difference(a, b) < .001f, "CPU/GPU reflected ray parity");
    q.listenerPos = q.sourcePos;
    requireVk(qb.uploadHost(&q, sizeof(q)));
    h.run([&](VkCommandBuffer cmd) {
        requireVk(gpu.recordTrace(cmd, qb.slice(), scene.slice(), out.slice(), 1, uint32_t(wall.size()), tc));
    });
    requireVk(out.downloadHost(gpuRays.data(), gpuRays.size() * sizeof(NacRaySample)));
    check(std::fabs(resolveAcousticTargets(gpuRays).transmission[0] - 1) < 1e-6f,
          "GPU coincident visibility");
}
// BVH scene on the GPU (parity with the CPU BVH) and the simulator's door/room parameters.
void scene(VkHarness &h) {
    using namespace cynac;
    auto built = NacAcousticScene::build(roomFixture(12));
    check(built.ok(), "BVH build");
    auto cpuScene = std::move(built.value());
    std::array<NacQuery, 4> q{{{{-5, 3, 1.5f}, {5, 3, 1.5f}},
                               {{-5, 1, 1.5f}, {-2, 1, 1.5f}},
                               {{-3, -3, 3}, {-3, -3, 3}},
                               {{4, 3, 1}, {1, -3, 2}}}};
    TraceConfig tc;
    tc.paths = 256;
    tc.maxBounces = 4;
    const size_t perQuery = tc.paths * (tc.maxBounces + 1);
    std::vector<NacRaySample> cpuRays(perQuery), gpuRays(perQuery * q.size());
    std::vector<std::byte> bytes(cpuScene.gpuBytes());
    check(cpuScene.writeGpu(bytes), "BVH GPU bytes");
    auto qb = h.buffer(sizeof(q)), sceneBuffer = h.buffer(bytes.size()),
         out = h.buffer(gpuRays.size() * sizeof(NacRaySample));
    requireVk(qb.uploadHost(q.data(), sizeof(q)));
    requireVk(sceneBuffer.uploadHost(bytes.data(), bytes.size()));
    NacConfig cfg;
    cfg.maxInferBatchSize = 64;
    cfg.maxTrainBatchSize = 64;
    auto gr = vk::VkNacSession::create(*h.ctx, cfg);
    check(gr.ok(), gr.status().message.c_str());
    auto gpu = std::move(gr.value());
    h.run([&](VkCommandBuffer cmd) {
        requireVk(gpu.recordTrace(cmd, qb.slice(), sceneBuffer.slice(), out.slice(), uint32_t(q.size()),
                                  cpuScene.layout(), tc));
    });
    requireVk(out.downloadHost(gpuRays.data(), gpuRays.size() * sizeof(NacRaySample)));
    float worst = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        requireVk(traceAcousticRays(q[i], cpuScene, cpuRays, tc));
        worst = std::max(
            worst, difference(resolveAcousticTargets(cpuRays),
                              resolveAcousticTargets(std::span(gpuRays).subspan(i * perQuery, perQuery))));
    }
    std::cout << "BVH trace (" << cpuScene.triangles().size() << " triangles) packed error=" << worst << '\n';
    check(worst < .001f, "CPU/GPU BVH trace parity");
    // Audit B1: the reverberation tail of the GPU is the CPU one, bounce count by bounce count.
    auto box = NacAcousticScene::build(boxFixture({10, 8, 4}, NacMaterialAbsorption::concrete()));
    check(box.ok(), "box build");
    std::vector<std::byte> boxBytes(box.value().gpuBytes());
    check(box.value().writeGpu(boxBytes), "box GPU bytes");
    auto boxBuffer = h.buffer(boxBytes.size());
    requireVk(boxBuffer.uploadHost(boxBytes.data(), boxBytes.size()));
    const std::array<NacQuery, 2> bq{{{{2, 2, 1.5f}, {7, 5, 1.5f}}, {{9, 1, 3}, {1, 7, 1}}}};
    auto bqb = h.buffer(sizeof(bq));
    requireVk(bqb.uploadHost(bq.data(), sizeof(bq)));
    for (TraceConfig bc : {TraceConfig{2048, 16}, TraceConfig{256, 4}, TraceConfig{65, 1}, TraceConfig{1, 16},
                           TraceConfig{64, 0}}) {
        const size_t per = size_t(bc.paths) * (bc.maxBounces + 1);
        std::vector<NacRaySample> onCpu(per), onGpu(per * bq.size());
        auto rays = h.buffer(onGpu.size() * sizeof(NacRaySample));
        h.run([&](VkCommandBuffer cmd) {
            requireVk(gpu.recordTrace(cmd, bqb.slice(), boxBuffer.slice(), rays.slice(), uint32_t(bq.size()),
                                      box.value().layout(), bc));
        });
        requireVk(rays.downloadHost(onGpu.data(), onGpu.size() * sizeof(NacRaySample)));
        float worstBox = 0, worstTail = 0;
        for (size_t i = 0; i < bq.size(); ++i) {
            requireVk(traceAcousticRays(bq[i], box.value(), onCpu, bc));
            auto g = std::span(onGpu).subspan(i * per, per);
            worstBox =
                std::max(worstBox, difference(resolveAcousticTargets(onCpu), resolveAcousticTargets(g)));
            for (size_t path = 1; path < bc.paths; ++path) {
                auto &a = onCpu[path * (bc.maxBounces + 1)], &b = g[path * (bc.maxBounces + 1)];
                check(b.direct == 0 && length(b.arrivalDir) == 0, "GPU tail sample left statistics behind");
                worstTail = std::max(worstTail, std::fabs(a.delayMs - b.delayMs) / std::max(1.f, a.delayMs));
            }
        }
        std::cout << "box " << bc.paths << " paths, " << bc.maxBounces
                  << " bounces: packed error=" << worstBox << ", tail delay error=" << worstTail << '\n';
        check(worstBox < .001f && worstTail < .001f, "CPU/GPU reverberation tail parity");
    }
    // Audit A3: traced and resolved on the GPU, the box follows Sabine's formula (a < 0.1).
    {
        const TraceConfig bc{2048, 16};
        const uint32_t per = bc.paths * (bc.maxBounces + 1);
        auto rays = h.buffer(uint64_t(per) * bq.size() * sizeof(NacRaySample)),
             params = h.buffer(bq.size() * 64);
        h.run([&](VkCommandBuffer cmd) {
            requireVk(gpu.recordTrace(cmd, bqb.slice(), boxBuffer.slice(), rays.slice(), uint32_t(bq.size()),
                                      box.value().layout(), bc));
            requireVk(gpu.recordResolve(cmd, rays.slice(), params.slice(), uint32_t(bq.size()), per));
        });
        std::array<NacAcousticParams, 2> answer;
        requireVk(params.downloadHost(answer.data(), sizeof(answer)));
        const Bands theory = sabineRt60(320, 304, NacMaterialAbsorption::concrete());
        for (auto &p : answer) {
            std::cout << "GPU box RT60 2 and 8 kHz: " << p.rt60[2] << '/' << theory[2] << ' ' << p.rt60[3]
                      << '/' << theory[3] << " (Sabine)\n";
            for (size_t b : {2, 3})
                check(std::fabs(p.rt60[b] / theory[b] - 1) < .1f, "GPU RT60 does not follow Sabine");
        }
    }
    // Moved door and custom left room on the GPU sampler.
    MultiRoomSimulator sim;
    sim.doorOpen = 1;
    sim.doorCenter = {0, -2, 1};
    sim.left.material = NacMaterialAbsorption::wood();
    constexpr uint32_t raysPer = 4096;
    std::array<NacQuery, 2> sq{{{{-5, 3, 1.5f}, {5, 3, 1.5f}}, {{-7, 1, 1.5f}, {-2, 1, 1.5f}}}};
    auto sqb = h.buffer(sizeof(sq)), rays = h.buffer(uint64_t(raysPer) * sq.size() * sizeof(NacRaySample)),
         params = h.buffer(sq.size() * 64);
    requireVk(sqb.uploadHost(sq.data(), sizeof(sq)));
    h.run([&](VkCommandBuffer cmd) {
        requireVk(gpu.recordSimulate(cmd, sqb.slice(), rays.slice(), uint32_t(sq.size()), raysPer, sim, 7));
        requireVk(gpu.recordResolve(cmd, rays.slice(), params.slice(), uint32_t(sq.size()), raysPer));
    });
    NacRaySample first;
    requireVk(rays.downloadHost(&first, sizeof(first)));
    std::array<NacAcousticParams, 2> resolved;
    requireVk(params.downloadHost(resolved.data(), sizeof(resolved)));
    auto expectedDir = normalized(sim.doorCenter - sq[0].listenerPos);
    check(first.direct == 1 && dot(first.arrivalDir, expectedDir) > .99999f, "GPU moved door direction");
    for (size_t i = 0; i < sq.size(); ++i) {
        auto ref = sim.evaluate(sq[i], raysPer);
        for (size_t b = 0; b < 4; ++b) {
            check(std::fabs(resolved[i].rt60[b] / ref.rt60[b] - 1) < .1f, "GPU custom room RT60");
            check(std::fabs(resolved[i].transmission[b] - ref.transmission[b]) < 1e-5f,
                  "GPU door transmission");
        }
    }
    std::cout << "GPU simulator moved door: RT60 left room " << resolved[1].rt60[0] << " s (CPU "
              << sim.evaluate(sq[1], raysPer).rt60[0] << " s)\n";
}
void dynamic(VkHarness &h) {
    using namespace cynac;
    constexpr uint32_t n = 64, rayCount = 256;
    NacConfig cfg;
    cfg.emaDecay = .9f;
    cfg.learningRate = .006f;
    cfg.maxTrainBatchSize = n;
    auto cr = CpuNacSession::create(cfg);
    check(cr.ok(), "dynamic CPU create");
    auto cpu = std::move(cr.value());
    // Explicit frame pacing (CyNNL 0.3 beginFrame) with two frames in flight.
    vk::VkNacSessionOptions options;
    options.maxFramesInFlight = 2;
    auto gr = vk::VkNacSession::create(*h.ctx, cfg, options);
    check(gr.ok(), gr.status().message.c_str());
    auto gpu = std::move(gr.value());
    requireVk(gpu.upload(h.queue, h.pool, cpu));
    std::array<NacQuery, n> q;
    for (size_t i = 0; i < n; ++i)
        q[i] = {{-3 - float(i % 8) * .3f, float(i / 8) * .2f, 1.5f}, {4, 2, 1.5f}};
    auto qb = h.buffer(sizeof(q)), rays = h.buffer(uint64_t(n) * rayCount * sizeof(NacRaySample)),
         targets = h.buffer(n * 64), out = h.buffer(n * 64);
    requireVk(qb.uploadHost(q.data(), sizeof(q)));
    std::array<NacAcousticParams, n> pred{}, resolved{};
    float startError = 0, lastError = 0, jump = 0, previous = 0;
    MultiRoomSimulator sim;
    for (int frame = -80; frame < 180; ++frame) {
        float opening = frame >= 20 ? 1.f : 0.f;
        gpu.beginFrame(uint32_t(frame + 80)); // previous use of this slot completed (fence wait)
        h.run([&](VkCommandBuffer cmd) {
            requireVk(gpu.recordSimulate(cmd, qb.slice(), rays.slice(), n, rayCount, opening, 42));
            requireVk(gpu.recordResolve(cmd, rays.slice(), targets.slice(), n, rayCount));
            requireVk(gpu.recordTrain(cmd, qb.slice(), targets.slice(), n));
            requireVk(gpu.recordInfer(cmd, qb.slice(), out.slice(), n));
        });
        requireVk(out.downloadHost(pred.data(), sizeof(pred)));
        if (frame == 20)
            startError = std::fabs(pred[0].transmission[3] - .8f);
        if (frame >= 20)
            jump = std::max(jump, std::fabs(pred[0].transmission[3] - previous));
        previous = pred[0].transmission[3];
        if (frame == 179) {
            requireVk(targets.downloadHost(resolved.data(), sizeof(resolved)));
            sim.doorOpen = 1;
            double trans = 0, rt = 0, wet = 0, angle = 0;
            for (size_t i = 0; i < n; ++i) {
                auto ref = sim.evaluate(q[i], 10000, 991 + i);
                for (size_t b = 0; b < 4; ++b) {
                    trans += std::fabs(10 * std::log10(std::max(pred[i].transmission[b], 1e-8f) /
                                                       std::max(ref.transmission[b], 1e-8f)));
                    rt += std::fabs(pred[i].rt60[b] / ref.rt60[b] - 1) * 100;
                    wet += std::fabs(pred[i].wetDb[b] - ref.wetDb[b]);
                }
                angle += std::acos(std::clamp(dot(normalized(pred[i].portalDir), normalized(ref.portalDir)),
                                              -1.f, 1.f)) *
                         57.29578f;
            }
            std::cout << "dynamic learned vs 10000-ray reference (64 pairs): transmission=" << trans / (n * 4)
                      << " dB RT60=" << rt / (n * 4) << "% wet=" << wet / (n * 4)
                      << " dB portal=" << angle / n << " deg\n";
            check(trans / (n * 4) < 2 && rt / (n * 4) < 25 && wet / (n * 4) < 6 && angle / n < 25,
                  "dynamic accuracy thresholds");
        }
    }
    lastError = std::fabs(pred[0].transmission[3] - .8f);
    std::cout << "GPU door error " << startError << " -> " << lastError << ", max jump=" << jump << '\n';
    check(lastError < startError * .3f && jump < .2f, "GPU door reconvergence");
}
} // namespace
int main(int argc, char **argv) {
    std::cout << std::unitbuf;
    try {
        VkHarness h;
        std::string reason;
        if (!h.init(reason)) {
            std::cout << "SKIP: " << reason << '\n';
            return 77;
        }
        auto selected = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
        if (selected.empty() || selected == "--parity")
            parity(h);
        if (selected.empty() || selected == "--hash")
            parity(h, cynac::NacPreset::Desktop);
        if (selected.empty() || selected == "--geometry")
            geometry(h);
        if (selected.empty() || selected == "--scene")
            scene(h);
        if (selected.empty() || selected == "--dynamic")
            dynamic(h);
        check(selected.empty() || selected == "--parity" || selected == "--hash" ||
                  selected == "--geometry" || selected == "--scene" || selected == "--dynamic",
              "Unknown test selection");
        check(h.validationErrors() == 0, "Vulkan validation errors");
        std::cout << "All Vulkan checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
