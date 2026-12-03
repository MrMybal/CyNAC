// SPDX-License-Identifier: MIT
#include <atomic>
#include <cynac/core/session.hpp>
#include <cynac/core/simulator.hpp>
#include <cynac/core/trace.hpp>
#if CYNAC_ENABLE_DSP
#include <cynac/core/dsp.hpp>
#endif
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <thread>
#ifdef _MSC_VER
#include <malloc.h>
#endif
// Global (not thread_local): CyNNL spreads CPU batches over its worker thread pool.
std::atomic<bool> countAlloc{false};
std::atomic<size_t> allocations{0};
void *operator new(std::size_t n) {
    if (countAlloc)
        ++allocations;
    if (void *p = std::malloc(n ? n : 1))
        return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t n) {
    return ::operator new(n);
}
void operator delete(void *p) noexcept {
    std::free(p);
}
void operator delete[](void *p) noexcept {
    std::free(p);
}
void operator delete(void *p, std::size_t) noexcept {
    std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
    std::free(p);
}
void *operator new(std::size_t n, std::align_val_t a) {
    if (countAlloc)
        ++allocations;
#ifdef _MSC_VER
    void *p = _aligned_malloc(n ? n : 1, size_t(a));
#else
    void *p = nullptr;
    if (posix_memalign(&p, size_t(a), n ? n : 1) != 0)
        p = nullptr;
#endif
    if (!p)
        throw std::bad_alloc();
    return p;
}
void operator delete(void *p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void *operator new[](std::size_t n, std::align_val_t a) {
    return ::operator new(n, a);
}
void operator delete[](void *p, std::align_val_t a) noexcept {
    ::operator delete(p, a);
}
void operator delete(void *p, std::size_t, std::align_val_t a) noexcept {
    ::operator delete(p, a);
}
void operator delete[](void *p, std::size_t, std::align_val_t a) noexcept {
    ::operator delete(p, a);
}
namespace {
void check(bool b, const char *msg) {
    if (!b)
        throw std::runtime_error(msg);
}
void near(float a, float b, float e, const char *m) {
    check(std::fabs(a - b) <= e, m);
}
void physical(const cynac::NacAcousticParams &p) {
    auto v = cynac::packParams(p);
    for (float x : v)
        check(std::isfinite(x) && x >= 0 && x <= 1.00001f, "non-physical parameter");
}
void acoustics() {
    using namespace cynac;
    auto e = reflectedEnergy({1, 1, 1, 1}, NacMaterialAbsorption::carpet());
    near(e[2], .3f, 1e-6f, "absorption");
    auto a = sabineRt60(100, 100, NacMaterialAbsorption::concrete());
    auto b = sabineRt60(100, 100, NacMaterialAbsorption::carpet());
    check(a[2] > b[2] * 5, "material RT60");
    std::vector<NacRaySample> rays(128);
    for (size_t i = 0; i < 128; ++i) {
        rays[i].delayMs = float(i) * 4000 / 128;
        for (size_t band = 0; band < 4; ++band)
            rays[i].energy[band] = std::exp(-13.81551056f * float(i) * 4 / 128 / 1.2f);
    }
    auto r = resolveAcousticTargets(rays);
    near(r.rt60[0], 1.2f, .02f, "Schroeder RT60 exponential");
    rays[0].energy[0] = std::numeric_limits<float>::infinity();
    rays[2].delayMs = std::numeric_limits<float>::quiet_NaN();
    physical(resolveAcousticTargets(rays));
    physical(resolveAcousticTargets({}));
    NacRaySample early;
    early.energy = {1, 1, 1, 1};
    early.arrivalDir = {1, 0, 0};
    early.delayMs = 20;
    near(resolveAcousticTargets(std::span(&early, 1)).portalDir.x, 1, 1e-6f, "reflected arrival direction");
    NacAcousticParams invalid;
    invalid.portalDir = {1e30f, 1e30f, 0};
    invalid.rt60[0] = NAN;
    invalid.wetDb[2] = INFINITY;
    physical(sanitize(invalid));
    NacAcousticParams p;
    p.transmission = {.1f, .2f, .3f, .4f};
    p.rt60 = {.1f, .5f, 2, 8};
    p.wetDb = {-80, -50, -10, 20};
    p.portalDir = {.1f, .2f, -.3f};
    p.earlyDelayMs = 70;
    auto decoded = unpackParams(packParams(p));
    for (size_t i = 0; i < 4; ++i) {
        near(decoded.rt60[i], p.rt60[i], 1e-5f, "RT log roundtrip");
        near(decoded.wetDb[i], p.wetDb[i], 1e-5f, "wet roundtrip");
    }
    MultiRoomSimulator sim;
    NacQuery concrete{{-7, 1, 1.5f}, {-2, 1, 1.5f}}, carpet{{2, 1, 1.5f}, {7, 1, 1.5f}},
        cross{{-5, 3, 1.5f}, {5, 3, 1.5f}};
    auto hard = sim.evaluate(concrete, 10000), soft = sim.evaluate(carpet, 10000),
         closed = sim.evaluate(cross, 10000);
    check(hard.rt60[2] > soft.rt60[2] * 3, "multi-room RT60");
    check(closed.transmission[0] > closed.transmission[3] * 10, "low-pass wall");
    sim.doorOpen = 1;
    auto opened = sim.evaluate(cross, 10000);
    check(opened.transmission[3] > closed.transmission[3] * 30, "door transmission");
    check(dot(normalized(opened.portalDir), normalized(sim.doorCenter - cross.listenerPos)) > .999f,
          "portal direction");
    NacQuery reverse{cross.listenerPos, cross.sourcePos};
    auto rev = sim.evaluate(reverse, 10000);
    near(rev.transmission[0], opened.transmission[0], 1e-5f, "energy reciprocity");
    std::array<NacTriangle, 1> wall{
        {{{0, -20, -20}, {0, 20, -20}, {0, 0, 20}, NacMaterialAbsorption::wood(), {.2f, .1f, .02f, .005f}}}};
    TraceConfig tc;
    tc.paths = 64;
    tc.maxBounces = 4;
    std::vector<NacRaySample> traced(tc.paths * (tc.maxBounces + 1));
    check(traceAcousticRays(cross, wall, traced, tc).ok(), "geometry trace");
    auto through = resolveAcousticTargets(traced);
    near(through.transmission[3], .005f, 1e-6f, "geometry material transmission");
    NacQuery reflectedQuery{{-4, 1, 1.5f}, {-3, 2, 1.5f}};
    check(traceAcousticRays(reflectedQuery, wall, traced, tc).ok(), "geometry reflected trace");
    check(resolveAcousticTargets(traced).wetDb[0] > -70, "geometry did not collect reflected energy");
    NacQuery coincident{reflectedQuery.sourcePos, reflectedQuery.sourcePos};
    check(traceAcousticRays(coincident, wall, traced, tc).ok(), "coincident trace");
    near(resolveAcousticTargets(traced).transmission[0], 1, 1e-6f, "coincident direct visibility");
}
void mailbox() {
    using namespace cynac;
    LockFreeAcousticReader reader(64);
    std::array<NacAcousticParams, 64> in{}, out{};
    uint64_t gen = 0;
    check(!reader.read(out, gen), "uninitialized mailbox");
    check(reader.publish(in, 1), "initial publish");
    allocations = 0;
    countAlloc = true;
    bool ok = true;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 10000; ++i)
        ok = reader.read(out, gen) && ok;
    auto stop = std::chrono::steady_clock::now();
    countAlloc = false;
    check(ok && allocations == 0, "audio reader allocated or failed");
    std::cout << "reader 64 sources: "
              << std::chrono::duration<double, std::micro>(stop - start).count() / 10000
              << " us, allocations=" << allocations.load() << '\n';
    std::atomic<bool> done = false, bad = false;
    std::atomic<uint64_t> successes = 0;
    std::thread consumer([&] {
        uint64_t version = 0;
        while (!done.load()) {
            if (reader.read(out, version)) {
                ++successes;
                if (version >= 2) {
                    float marker = float(version % 100) / 100;
                    for (auto &p : out)
                        if (std::fabs(p.transmission[0] - marker) > 1e-6f)
                            bad = true;
                }
            }
        }
    });
    for (uint64_t i = 2; i < 30000; ++i) {
        for (auto &p : in)
            p.transmission[0] = float(i % 100) / 100;
        reader.publish(in, i);
    }
    done = true;
    consumer.join();
    check(!bad && successes > 0, "torn concurrent snapshot");
    std::array<NacAcousticParams, 65> tooMany;
    check(!reader.publish(tooMany, 1), "oversize publish");
}
void neural() {
    using namespace cynac;
    NacConfig cfg;
    cfg.emaDecay = .9f;
    auto result = CpuNacSession::create(cfg);
    check(result.ok(), "create Lite");
    auto s = std::move(result.value());
    std::array<NacQuery, 16> q;
    std::array<NacAcousticParams, 16> truth{}, out{};
    MultiRoomSimulator sim;
    for (size_t i = 0; i < q.size(); ++i) {
        float side = i < 8 ? -1.f : 1.f;
        q[i] = {{side * (2 + float(i % 4)), 1, 1.5f}, {side * 7, -1, 1.5f}};
        truth[i] = sim.evaluate(q[i], 2048, i);
    }
    float first = 0, last = 0;
    for (int step = 0; step < 220; ++step) {
        auto l = s.train(q, truth);
        check(l.ok() && std::isfinite(l.value()), "training loss");
        if (step == 0)
            first = l.value();
        last = l.value();
    }
    check(last < first * .25f, "neural convergence");
    check(s.infer(q, out).ok(), "infer");
    {
        // CyNNL 0.3 CpuInferWorkspace: inference and publication reuse scratch reserved at create().
        LockFreeAcousticReader warm(uint32_t(q.size()));
        std::array<NacAcousticParams, 16> again{};
        allocations = 0;
        countAlloc = true;
        bool ok = s.infer(q, again).ok() && s.publish(q, warm, 3).ok();
        countAlloc = false;
        std::cout << "worker infer+publish allocations=" << allocations.load() << '\n';
        check(ok && allocations == 0, "worker inference allocated");
    }
    check(out[0].rt60[2] > out[8].rt60[2] * 2, "learned material distinction");
    for (auto &p : out)
        physical(p);
    auto path = std::filesystem::temp_directory_path() / "cynac-roundtrip.cynac";
    check(s.save(path).ok(), "save");
    auto loaded = CpuNacSession::load(path);
    check(loaded.ok(), "load");
    std::array<NacAcousticParams, 16> again{};
    check(loaded.value().infer(q, again).ok(), "loaded infer");
    for (size_t i = 0; i < 16; ++i)
        near(again[i].rt60[2], out[i].rt60[2], 1e-6f, "model roundtrip");
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        f.seekp(30);
        f.put('\xff');
    }
    check(!CpuNacSession::load(path).ok(), "reject corruption");
    std::filesystem::remove(path);
    cfg.maxTrainBatchSize = 0;
    check(!CpuNacSession::create(cfg).ok(), "reject invalid config");
    std::cout << "neural loss " << first << " -> " << last << '\n';
}
void dynamic() {
    using namespace cynac;
    std::array<float, 2> jumps{}, errors{};
    for (size_t mode = 0; mode < 2; ++mode) {
        NacConfig c;
        c.emaEnabled = mode == 1;
        c.emaDecay = .95f;
        c.learningRate = .01f;
        auto r = CpuNacSession::create(c);
        check(r.ok(), "dynamic create");
        auto session = std::move(r.value());
        std::array<NacQuery, 8> q;
        std::array<NacAcousticParams, 8> target, out;
        MultiRoomSimulator sim;
        for (size_t i = 0; i < q.size(); ++i)
            q[i] = {{-4, float(i) * .1f, 1.5f}, {4, 2, 1.5f}};
        for (size_t i = 0; i < q.size(); ++i)
            target[i] = sim.evaluate(q[i], 2048, i);
        for (int i = 0; i < 100; ++i)
            check(session.train(q, target).ok(), "warmup");
        float prev = 0, initialError = 0;
        for (int frame = 0; frame < 120; ++frame) {
            if (frame == 20) {
                sim.doorOpen = 1;
                for (size_t i = 0; i < q.size(); ++i)
                    target[i] = sim.evaluate(q[i], 2048, i);
            }
            check(session.train(q, target).ok(), "online train");
            check(session.infer(q, out).ok(), "online infer");
            float now = out[0].transmission[3];
            if (frame >= 20)
                jumps[mode] = std::max(jumps[mode], std::fabs(now - prev));
            if (frame == 20)
                initialError = std::fabs(now - target[0].transmission[3]);
            prev = now;
        }
        errors[mode] = std::fabs(out[0].transmission[3] - target[0].transmission[3]);
        check(errors[mode] < initialError * .6f, "door reconvergence");
    }
    std::cout << "door max jump EMA OFF=" << jumps[0] << " ON=" << jumps[1] << " final error=" << errors[1]
              << '\n';
    check(jumps[1] < jumps[0], "EMA did not smooth dynamics");
}
#if CYNAC_ENABLE_DSP
void dsp() {
    using namespace cynac;
    ReferenceDsp dsp;
    NacAcousticParams p;
    p.transmission = {.1f, .08f, .03f, .01f};
    p.wetDb = {-12, -12, -12, -12};
    p.rt60 = {2, 2, 2, 2};
    dsp.setTarget(p);
    std::array<float, 256> x{};
    std::array<float, 512> y{};
    x[0] = .5f;
    allocations = 0;
    countAlloc = true;
    bool ok = dsp.process(x, y);
    countAlloc = false;
    check(ok && allocations == 0, "DSP allocation");
    for (float f : y)
        check(std::isfinite(f), "DSP unstable");
    auto file = std::filesystem::temp_directory_path() / "cynac-test.wav";
    check(writeWav(file, y).ok(), "WAV export");
    check(std::filesystem::file_size(file) == 44 + y.size() * 2, "WAV size");
    std::filesystem::remove(file);
}
#endif
} // namespace
int main() {
    try {
        acoustics();
        mailbox();
        neural();
        dynamic();
#if CYNAC_ENABLE_DSP
        dsp();
#endif
        std::cout << "All CPU checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
