// SPDX-License-Identifier: MIT
#include "scene_fixture.hpp"
#include <atomic>
#include <cynac/core/session.hpp>
#include <cynac/core/simulator.hpp>
#include <cynac/core/trace.hpp>
#if CYNAC_ENABLE_DSP
#include <cynac/core/dsp.hpp>
#endif
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
#ifdef _MSC_VER
#include <malloc.h>
#endif
// Global (not thread_local): CyNNL spreads CPU batches over its worker thread pool.
std::atomic<bool> countAlloc{false};
std::atomic<size_t> allocations{0};
// Clang's ThreadSanitizer runtime defines these operators itself: allocations are not counted there.
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define CYNAC_COUNT_ALLOCATIONS 0
#endif
#endif
#ifndef CYNAC_COUNT_ALLOCATIONS
#define CYNAC_COUNT_ALLOCATIONS 1
#endif
#if CYNAC_COUNT_ALLOCATIONS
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
// CyNNL's host allocator. AddressSanitizer would pair its own version with the delete below.
void *operator new(std::size_t n, std::align_val_t a, const std::nothrow_t &) noexcept {
    try {
        return ::operator new(n, a);
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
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
#endif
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
float packedDifference(const cynac::NacAcousticParams &a, const cynac::NacAcousticParams &b) {
    auto x = cynac::packParams(a), y = cynac::packParams(b);
    float d = 0;
    for (size_t k = 0; k < 16; ++k)
        d = std::max(d, std::fabs(x[k] - y[k]));
    return d;
}
void bvh() {
    using namespace cynac;
    // Moved door and custom rooms: the analytic sampler follows the simulator's parameters.
    MultiRoomSimulator sim;
    sim.doorOpen = 1;
    sim.doorCenter = {0, -2, 1};
    sim.left.material = NacMaterialAbsorption::wood();
    NacQuery across{{-5, 3, 1.5f}, {5, 3, 1.5f}}, leftRoom{{-7, 1, 1.5f}, {-2, 1, 1.5f}};
    auto moved = sim.evaluate(across, 10000);
    check(dot(normalized(moved.portalDir), normalized(sim.doorCenter - across.listenerPos)) > .999f,
          "moved door portal direction");
    near(sim.leftRt60()[0], sabineRt60(600, 460, NacMaterialAbsorption::wood())[0], 1e-6f, "room RT60");
    auto wood = sim.evaluate(leftRoom, 10000);
    check(std::fabs(wood.rt60[0] / sim.leftRt60()[0] - 1) < .1f, "custom room RT60");
    // BVH vs brute force: identical nearest hits, so identical rays.
    auto mesh = roomFixture(12);
    auto built = NacAcousticScene::build(mesh);
    check(built.ok(), "BVH build");
    auto scene = std::move(built.value());
    check(scene.triangles().size() == mesh.size() && scene.nodes().size() < 2 * mesh.size(), "BVH size");
    for (auto &n : scene.nodes())
        check(n.count > 0 ? n.leftOrFirst + n.count <= mesh.size() : n.leftOrFirst + 1 < scene.nodes().size(),
              "BVH node range");
    std::vector<std::byte> bytes(scene.gpuBytes());
    check(scene.writeGpu(bytes) && bytes.size() == mesh.size() * 68 + scene.nodes().size() * 32 &&
              !scene.writeGpu(std::span(bytes).first(bytes.size() - 1)),
          "BVH GPU layout");
    std::array<NacTriangle, 1> bad{};
    bad[0].b.x = NAN;
    check(!NacAcousticScene::build(bad).ok(), "non-finite BVH vertex accepted");
    TraceConfig tc;
    tc.paths = 256;
    tc.maxBounces = 4;
    std::vector<NacRaySample> brute(tc.paths * (tc.maxBounces + 1)), fast(brute.size());
    double bruteUs = 0, fastUs = 0;
    // Queries inside the 12 x 8 x 4 m fixture.
    for (NacQuery q : {across, NacQuery{{-5, 1, 1.5f}, {-2, 1, 1.5f}}, NacQuery{{-3, -3, 3}, {-3, -3, 3}},
                       NacQuery{{4, 3, 1}, {1, -3, 2}}}) {
        auto t0 = std::chrono::steady_clock::now();
        check(traceAcousticRays(q, mesh, brute, tc).ok(), "brute trace");
        auto t1 = std::chrono::steady_clock::now();
        check(traceAcousticRays(q, scene, fast, tc).ok(), "BVH trace");
        auto t2 = std::chrono::steady_clock::now();
        bruteUs += std::chrono::duration<double, std::micro>(t1 - t0).count();
        fastUs += std::chrono::duration<double, std::micro>(t2 - t1).count();
        auto a = resolveAcousticTargets(brute), b = resolveAcousticTargets(fast);
        check(packedDifference(a, b) < 1e-6f, "BVH/brute-force trace parity");
        check(a.wetDb[0] > -70, "closed room collected no reflections");
    }
    std::cout << "trace " << mesh.size() << " triangles: brute force " << bruteUs / 4000 << " ms, BVH "
              << fastUs / 4000 << " ms\n";
}
// Audit B1: how long a box rings depends on its walls, not on how many bounces are traced.
// Audit B3: perfect decays, from shorter than a bin of the histogram to longer than its window. The samples
// stop with the window, or go on until the sound has died.
void decay() {
    using namespace cynac;
    float worst = 0, worstLevel = 0;
    for (float window : {500.f, 4000.f, 16000.f})
        for (bool whole : {false, true}) {
            std::cout << "window " << window << (whole ? " ms, whole decay:" : " ms, cut decay:");
            for (float rt60 : {.06f, .08f, .12f, .16f, .2f, .5f, 1.2f, 2.f, 4.f, 6.f, 7.5f}) {
                const auto rays = decayFixture(rt60, whole ? 16000 : window);
                auto p = resolveAcousticTargets(rays, {window, 100});
                float total = 0;
                for (auto &ray : rays)
                    total += ray.energy[1];
                std::cout << ' ' << rt60 << "->" << p.rt60[1];
                worst = std::max(worst, std::fabs(p.rt60[1] / rt60 - 1));
                worstLevel = std::max(worstLevel, std::fabs(p.wetDb[1] - 10 * std::log10(total)));
            }
            std::cout << '\n';
        }
    std::cout << "perfect decays: RT60 worst error " << worst * 100 << "%, level " << worstLevel << " dB\n";
    // The direct sound of a far source arrives after a short window.
    NacRaySample far;
    far.energy = {1, 1, 1, 1};
    far.arrivalDir = {1, 0, 0};
    far.delayMs = 600;
    far.direct = 1;
    const auto distant = resolveAcousticTargets(std::span(&far, 1), {500, 100});
    std::cout << "source at 206 m, 500 ms window: transmission " << distant.transmission[0] << '\n';
    check(worst < .02f, "RT60 of a perfect decay");
    check(worstLevel < .01f, "the window cuts the reverberant energy");
    check(distant.transmission[0] == 1 && distant.portalDir.x == 1, "the window cuts the direct sound");
    // Too few samples to draw a decay: finite and bounded, whatever they are.
    for (float delay : {0.f, 20.f, 499.f, 501.f, 15999.f, 1e30f})
        for (float gap : {0.f, 1.f, 300.f}) {
            std::array<NacRaySample, 2> two{};
            two[0].energy = two[1].energy = {1, 1, 1, 1};
            two[0].delayMs = delay;
            two[1].delayMs = delay + gap;
            physical(resolveAcousticTargets(two, {500, 100}));
        }
}
void reverberation() {
    using namespace cynac;
    const Vec3 size{10, 8, 4};
    const float volume = 320, surface = 304;
    const NacQuery q{{2, 2, 1.5f}, {7, 5, 1.5f}};
    struct {
        const char *name;
        NacMaterialAbsorption material;
    } rooms[]{{"concrete", NacMaterialAbsorption::concrete()},
              {"wood", NacMaterialAbsorption::wood()},
              {"absorbing", {{.2f, .3f, .4f, .5f}}}};
    float worst = 0, worstLevel = 0, worstWindow = 0;
    for (auto &room : rooms) {
        auto built = NacAcousticScene::build(boxFixture(size, room.material));
        check(built.ok(), "box build");
        for (uint32_t bounces : {4u, 16u}) {
            TraceConfig tc;
            tc.paths = 2048;
            tc.maxBounces = bounces;
            std::vector<NacRaySample> rays(size_t(tc.paths) * (bounces + 1));
            check(traceAcousticRays(q, built.value(), rays, tc).ok(), "box trace");
            auto p = resolveAcousticTargets(rays);
            std::cout << room.name << ", " << bounces << " bounces, RT60 traced/Eyring:";
            for (size_t b = 0; b < 4; ++b) {
                // Eyring is Sabine with -ln(1 - a) for a: the same below a = 0.1, exact for a dead room.
                const float eyring = std::clamp(
                    .161f * volume / (-surface * std::log(1 - room.material.absorption[b])), .05f, 8.f);
                std::cout << ' ' << p.rt60[b] << '/' << eyring;
                worst = std::max(worst, std::fabs(p.rt60[b] / eyring - 1));
            }
            // Audit B2: relative to the direct sound at 1 m, a diffuse field holds 16 pi / A, or 312 T / V.
            // It fades with the distance to the source, exp(-0.04 r / T): Barron's revised theory.
            // Audit B3: a window shorter than the decay (500 ms in Cyngine) gives the same room.
            const auto shortWindow = resolveAcousticTargets(rays, {500, 100});
            for (size_t b = 0; b < 4; ++b) {
                worstWindow = std::max(worstWindow, std::fabs(shortWindow.rt60[b] / p.rt60[b] - 1));
                worstWindow = std::max(worstWindow, std::fabs(shortWindow.wetDb[b] - p.wetDb[b]));
            }
            std::cout << ", wet dB traced/Barron:";
            for (size_t b = 0; b < 4; ++b) {
                const float t = .161f * volume / (-surface * std::log(1 - room.material.absorption[b])),
                            level =
                                10 * std::log10(312 * t / volume *
                                                std::exp(-.04f * length(q.listenerPos - q.sourcePos) / t));
                std::cout << ' ' << p.wetDb[b] << '/' << level;
                worstLevel = std::max(worstLevel, std::fabs(p.wetDb[b] - level));
            }
            std::cout << '\n';
        }
    }
    std::cout << "box RT60 worst error " << worst * 100 << "%, level " << worstLevel << " dB; 500 ms window "
              << worstWindow * 100 << "%\n";
    check(worst < .15f, "box RT60 does not follow its walls (Eyring)");
    check(worstLevel < 1, "box reverberant level is not relative to the direct sound at 1 m");
    check(worstWindow < .05f, "the room changes with the window");
}
// Audit A3: rectangular rooms against Sabine's formula, from the rays to what the network answers. The
// resolver alone is exact on a perfect decay: only a real room shows what the tracer gets wrong.
void sabine() {
    using namespace cynac;
    const NacMaterialAbsorption hard{{.05f, .06f, .08f, .1f}}, furnished{{.15f, .2f, .25f, .3f}};
    struct {
        const char *name;
        Vec3 size;
        NacMaterialAbsorption walls, floor;
        NacQuery q;
    } rooms[]{
        {"small hard room", {5, 4, 2.5f}, hard, hard, {{1, 1, 1.5f}, {4, 3, 1.5f}}},
        {"hard room", {10, 8, 4}, hard, hard, {{2, 2, 1.5f}, {7, 5, 1.5f}}},
        {"furnished room", {10, 8, 4}, furnished, furnished, {{2, 2, 1.5f}, {7, 5, 1.5f}}},
        {"hall", {30, 20, 10}, furnished, furnished, {{5, 5, 2}, {20, 12, 2}}},
        {"carpet on the floor", {10, 8, 4}, hard, {{.1f, .2f, .3f, .4f}}, {{2, 2, 1.5f}, {7, 5, 1.5f}}}};
    float worstTime = 0, worstLevel = 0;
    for (auto &room : rooms) {
        const Vec3 s = room.size;
        const float volume = s.x * s.y * s.z, floor = s.x * s.y,
                    surface = 2 * (s.x * s.y + s.y * s.z + s.x * s.z);
        auto mesh = boxFixture(s, room.walls);
        mesh[0].material = mesh[1].material = room.floor; // the first face of the box is z = 0
        auto built = NacAcousticScene::build(mesh);
        check(built.ok(), "room build");
        // The budget of a game: few paths, other ones at each step, and the network learns their mean.
        for (TraceConfig tc : {TraceConfig{2048, 16}, TraceConfig{64, 16}}) {
            constexpr int kSeeds = 64;
            const int seeds = tc.paths == 64 ? kSeeds : 1;
            std::vector<NacRaySample> rays(size_t(tc.paths) * (tc.maxBounces + 1));
            Bands logTime{}, level{};
            for (int seed = 0; seed < seeds; ++seed) {
                tc.seed = 42 + uint32_t(seed);
                check(traceAcousticRays(room.q, built.value(), rays, tc).ok(), "room trace");
                auto p = resolveAcousticTargets(rays);
                for (size_t b = 0; b < 4; ++b) {
                    logTime[b] += std::log(p.rt60[b]) / float(seeds);
                    level[b] += p.wetDb[b] / float(seeds);
                }
            }
            std::cout << room.name << ", " << tc.paths << " paths, RT60 traced/Sabine/Eyring | wet dB:";
            for (size_t b = 0; b < 4; ++b) {
                NacMaterialAbsorption mean;
                mean.absorption[b] =
                    (room.walls.absorption[b] * (surface - floor) + room.floor.absorption[b] * floor) /
                    surface;
                const float a = mean.absorption[b], sabineTime = sabineRt60(volume, surface, mean)[b],
                            time = sabineTime * a / -std::log(1 - a), traced = std::exp(logTime[b]),
                            theory = 10 * std::log10(312 * time / volume) -
                                     .174f * length(room.q.listenerPos - room.q.sourcePos) / time;
                std::cout << ' ' << traced << '/' << sabineTime << '/' << time << " | " << level[b] << '/'
                          << theory;
                // Sabine is within 5% of Eyring up to a = 0.1; above, it cannot describe the room.
                if (a <= .1f)
                    worstTime = std::max(worstTime, std::fabs(traced / sabineTime - 1));
                worstTime = std::max(worstTime, std::fabs(traced / time - 1));
                worstLevel = std::max(worstLevel, std::fabs(level[b] - theory));
            }
            std::cout << '\n';
        }
    }
    std::cout << "rooms vs theory: RT60 " << worstTime * 100 << "%, level " << worstLevel << " dB\n";
    check(worstTime < .1f, "traced RT60 does not follow Sabine/Eyring");
    check(worstLevel < 1, "traced level does not follow the diffuse field");
    // What a network learns from these rays, 64 paths a pair, asked for pairs it was not taught.
    auto built = NacAcousticScene::build(boxFixture({10, 8, 4}, hard));
    check(built.ok(), "lesson room build");
    NacConfig cfg;
    cfg.bounds = {{0, 0, 0}, {10, 8, 4}};
    auto made = CpuNacSession::create(cfg);
    check(made.ok(), "lesson session");
    auto session = std::move(made.value());
    cynnl::Rng rng(7);
    auto place = [&] {
        return Vec3{rng.nextUniform(.5f, 9.5f), rng.nextUniform(.5f, 7.5f), rng.nextUniform(.5f, 3.5f)};
    };
    TraceConfig tc{64, 16};
    std::vector<NacRaySample> rays(size_t(tc.paths) * (tc.maxBounces + 1));
    constexpr size_t kBatch = 32;
    std::vector<NacQuery> lesson(32 * kBatch);
    std::vector<NacAcousticParams> truth(lesson.size());
    for (size_t i = 0; i < lesson.size(); ++i) {
        lesson[i] = {place(), place()};
        tc.seed = uint32_t(i);
        check(traceAcousticRays(lesson[i], built.value(), rays, tc).ok(), "lesson trace");
        truth[i] = resolveAcousticTargets(rays);
    }
    for (size_t step = 0; step < 1600; ++step) {
        const size_t first = step % 32 * kBatch;
        check(session.train(std::span(lesson).subspan(first, kBatch), std::span(truth).subspan(first, kBatch))
                  .ok(),
              "lesson");
    }
    std::array<NacQuery, 64> asked;
    std::array<NacAcousticParams, 64> answers;
    for (auto &q : asked)
        q = {place(), place()};
    check(session.infer(asked, answers).ok(), "lesson answers");
    float learnedTime = 0, learnedLevel = 0, meanTime = 0, meanLevel = 0;
    for (size_t b = 0; b < 4; ++b) {
        const float sabineTime = sabineRt60(320, 304, hard)[b],
                    time = sabineTime * hard.absorption[b] / -std::log(1 - hard.absorption[b]);
        for (size_t i = 0; i < asked.size(); ++i) {
            const float theory = 10 * std::log10(312 * time / 320) -
                                 .174f * length(asked[i].listenerPos - asked[i].sourcePos) / time;
            const float dt = std::fabs(answers[i].rt60[b] / sabineTime - 1),
                        dl = std::fabs(answers[i].wetDb[b] - theory);
            learnedTime = std::max(learnedTime, dt);
            learnedLevel = std::max(learnedLevel, dl);
            meanTime += dt / float(4 * asked.size());
            meanLevel += dl / float(4 * asked.size());
        }
    }
    std::cout << "learned room vs Sabine, 64 new pairs: RT60 " << meanTime * 100 << "% (worst "
              << learnedTime * 100 << "%), level " << meanLevel << " dB (worst " << learnedLevel << ")\n";
    check(meanTime < .06f && learnedTime < .15f && meanLevel < .75f && learnedLevel < 2.5f,
          "the network does not answer the room it was taught");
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
        for (;;) {
            // Read once after observing completion too: on a single core the producer may
            // finish before this thread is scheduled, without any snapshot being torn.
            const bool finished = done.load();
            if (reader.read(out, version)) {
                ++successes;
                if (version >= 2) {
                    float marker = float(version % 100) / 100;
                    for (auto &p : out)
                        if (std::fabs(p.transmission[0] - marker) > 1e-6f)
                            bad = true;
                }
            }
            if (finished)
                break;
        }
    });
    for (uint64_t i = 2; i < 30000; ++i) {
        for (auto &p : in)
            p.transmission[0] = float(i % 100) / 100;
        reader.publish(in, i);
    }
    done = true;
    consumer.join();
    check(!bad, "torn concurrent snapshot");
    check(successes > 0, "consumer never read a snapshot");
    std::array<NacAcousticParams, 65> tooMany;
    check(!reader.publish(tooMany, 1), "oversize publish");
    // The number of sources changes: the strict read fails, the counting read reports it.
    LockFreeAcousticReader resized(64);
    std::array<NacAcousticParams, 64> buffer{};
    uint32_t count = 99;
    check(!resized.read(buffer, gen, count) && count == 99, "unpublished counting read");
    std::array<NacAcousticParams, 40> fewer{};
    fewer[39].transmission[0] = .25f;
    check(resized.publish(fewer, 11), "resized publish");
    check(!resized.read(buffer, gen), "strict read accepted a different count");
    std::array<NacAcousticParams, 8> small{};
    check(!resized.read(small, gen, count) && count == 40, "short buffer did not report the count");
    check(resized.read(buffer, gen, count) && count == 40 && gen == 11 && buffer[39].transmission[0] == .25f,
          "counting read");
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
        check(ok, "worker inference failed");
#if defined(_MSC_VER) && _ITERATOR_DEBUG_LEVEL != 0
        // The checked MSVC STL allocates a container proxy even for the empty std::string
        // in a successful CyNNL Status. Enforce the allocation contract with the release STL.
        std::cout << "MSVC checked STL: Status string proxies excluded from allocation assertion\n";
#else
        check(allocations == 0, "worker inference allocated");
#endif
    }
    {
        // Audit B4: outside the learned box, the answer is that of its nearest side; the caller is told.
        const Aabb &box = cfg.bounds;
        const Vec3 inside = (box.min + box.max) * .5f, wall{box.max.x, inside.y, inside.z},
                   beyond{box.max.x + 50, inside.y, inside.z}, nowhere{NAN, inside.y, inside.z};
        const std::array<NacQuery, 6> asked{{{inside, inside},
                                             {inside, wall},
                                             {inside, beyond},
                                             {beyond, inside},
                                             {box.min, box.max},
                                             {inside, nowhere}}};
        const std::array<uint8_t, 6> expected{0, 0, 1, 1, 0, 1};
        check(prepareQuery(asked[1], box)[3] == prepareQuery(asked[2], box)[3],
              "outside is clamped to the wall");
        std::array<NacAcousticParams, 6> plain{}, flagged{};
        std::array<uint8_t, 6> outside{9, 9, 9, 9, 9, 9};
        check(s.infer(asked, plain).ok() && s.infer(asked, flagged, outside).ok(), "infer outside the box");
        check(outside == expected, "positions outside the learned box are not reported");
        check(std::memcmp(&plain, &flagged, sizeof(plain)) == 0, "the report changes the answers");
        for (size_t i = 0; i < asked.size(); ++i)
            check(outOfBounds(asked[i], box) == (expected[i] != 0), "outOfBounds");
        for (auto &p : flagged)
            physical(p);
        check(!s.infer(asked, flagged, std::span(outside).first(5)).ok(), "reject a short report");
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
        // The same file inside a larger one, at an odd address, as in a game archive.
        std::ifstream f(path, std::ios::binary);
        std::vector<uint8_t> archive(3, 0xee);
        archive.insert(archive.end(), std::istreambuf_iterator<char>(f), {});
        archive.push_back(0xee);
        const auto file = std::span<const uint8_t>(archive).subspan(3, archive.size() - 4);
        auto fromMemory = CpuNacSession::loadFromMemory(file);
        std::array<NacAcousticParams, 16> same{};
        check(fromMemory.ok() && fromMemory.value().infer(q, same).ok(), "load from memory");
        check(std::memcmp(&same, &again, sizeof(same)) == 0, "file and memory give two models");
        for (size_t size : {size_t(0), size_t(4), size_t(12), file.size() / 2, file.size() - 1})
            check(!CpuNacSession::loadFromMemory(file.first(size)).ok(), "reject truncated memory");
        check(!CpuNacSession::loadFromMemory(std::span<const uint8_t>(archive).subspan(3)).ok(),
              "reject trailing bytes");
        archive[33] ^= 0xff;
        check(!CpuNacSession::loadFromMemory(file).ok(), "reject corrupt memory");
    }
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
// Audit A1: one thread trains while another one infers. Training is deterministic, so a first run gives
// the answers of every step; answers given during the second one must be those of a complete step.
void concurrent() {
    using namespace cynac;
    for (auto preset : {NacPreset::Lite, NacPreset::Desktop}) {
        const size_t steps = preset == NacPreset::Lite ? 600 : 150;
        NacConfig cfg;
        cfg.preset = preset;
        cfg.emaDecay = .5f; // answers move a lot from one step to the next
        std::array<NacQuery, 32> lesson;
        std::array<NacAcousticParams, 32> truth;
        MultiRoomSimulator sim;
        for (size_t i = 0; i < lesson.size(); ++i) {
            lesson[i] = {{-8 + float(i % 8) * 2, float(i / 8) - 2, 1.5f}, {float(i % 5) * 3 - 6, 2, 1.5f}};
            truth[i] = sim.evaluate(lesson[i], 512, i);
        }
        using Answers = std::array<NacAcousticParams, 32>;
        auto same = [](const Answers &a, const Answers &b) { return std::memcmp(&a, &b, sizeof(a)) == 0; };
        std::vector<Answers> versions(steps + 1);
        {
            auto made = CpuNacSession::create(cfg);
            check(made.ok(), "reference session");
            check(made.value().infer(lesson, versions[0]).ok(), "reference infer");
            for (size_t i = 0; i < steps; ++i)
                check(made.value().train(lesson, truth).ok() &&
                          made.value().infer(lesson, versions[i + 1]).ok(),
                      "reference step");
        }
        auto made = CpuNacSession::create(cfg);
        check(made.ok(), "concurrent session");
        auto &session = made.value();
        std::atomic<bool> stop = false, failed = false;
        std::atomic<size_t> torn = 0, backwards = 0, answers = 0, seen = 0;
        std::thread asking([&] {
            Answers out{};
            size_t version = 0;
            while (!stop) {
                if (!session.infer(lesson, out).ok())
                    failed = true;
                ++answers;
                size_t v = version;
                while (v <= steps && !same(out, versions[v]))
                    ++v;
                if (v <= steps) {
                    seen += v != version;
                    version = v;
                } else {
                    const bool older = std::any_of(versions.begin(), versions.begin() + ptrdiff_t(version),
                                                   [&](const Answers &a) { return same(out, a); });
                    ++(older ? backwards : torn);
                }
            }
        });
        while (answers == 0)
            std::this_thread::yield();
        for (size_t i = 0; i < steps; ++i)
            if (!session.train(lesson, truth).ok())
                failed = true;
        const size_t during = answers;
        stop = true;
        asking.join();
        std::cout << (preset == NacPreset::Lite ? "Lite" : "Desktop") << ": " << during
                  << " batches answered during " << steps << " steps, " << seen << " versions seen, torn "
                  << torn << ", backwards " << backwards << '\n';
        check(!failed, "concurrent train/infer failed");
        check(torn == 0, "an answer mixes the weights of two steps");
        check(backwards == 0, "an answer uses older weights than the previous one");
        Answers last{};
        check(session.infer(lesson, last).ok() && same(last, versions[steps]),
              "the last step is not in the answers that follow it");
    }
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
    {
        std::ifstream wav(file, std::ios::binary);
        std::array<char, 46> head{};
        wav.read(head.data(), head.size());
        auto le16 = [&](size_t i) { return uint16_t(uint8_t(head[i]) | uint8_t(head[i + 1]) << 8); };
        check(std::string_view(head.data(), 4) == "RIFF" &&
                  std::string_view(head.data() + 8, 8) == "WAVEfmt " &&
                  std::string_view(head.data() + 36, 4) == "data" && le16(22) == 2 &&
                  int16_t(le16(44)) == int16_t(std::lround(std::clamp(y[0], -1.f, 1.f) * 32767)),
              "WAV header/sample layout");
    }
    std::filesystem::remove(file);
    // Impulse then silence: the feedback network must decay to exact zero, never to subnormals.
    ReferenceDsp tail;
    NacAcousticParams wetRoom;
    wetRoom.rt60 = {.5f, .5f, .5f, .5f};
    wetRoom.wetDb = {0, 0, 0, 0};
    tail.setTarget(wetRoom);
    std::vector<float> mono(48000 * 5), stereo(mono.size() * 2);
    mono[0] = 1;
    check(tail.process(mono, stereo), "DSP tail");
    bool subnormal = false;
    for (float f : stereo)
        subnormal = subnormal || std::fpclassify(f) == FP_SUBNORMAL;
    check(!subnormal && stereo[100] != 0 && stereo.back() == 0 && stereo[stereo.size() - 2] == 0,
          "DSP subnormal tail");
}
#endif
} // namespace
int main(int argc, char **argv) {
    try {
        // Optional single test (sanitizer jobs): --acoustics, --bvh, --reverberation, --sabine, --mailbox,
        // --neural,
        // --concurrent, --dynamic, --dsp.
        const std::string_view only = argc > 1 ? std::string_view(argv[1]) : std::string_view{};
        bool matched = only.empty();
        auto run = [&](std::string_view name, void (*test)()) {
            if (only.empty() || only == name) {
                matched = true;
                test();
            }
        };
        run("--acoustics", acoustics);
        run("--bvh", bvh);
        run("--decay", decay);
        run("--reverberation", reverberation);
        run("--sabine", sabine);
        run("--mailbox", mailbox);
        run("--neural", neural);
        run("--concurrent", concurrent);
        run("--dynamic", dynamic);
#if CYNAC_ENABLE_DSP
        run("--dsp", dsp);
#endif
        check(matched, "Unknown test selection");
        std::cout << "All CPU checks passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
