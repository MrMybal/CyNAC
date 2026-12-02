// SPDX-License-Identifier: MIT
#include <cynac/core/session.hpp>
#include <cynac/core/simulator.hpp>
#if CYNAC_ENABLE_DSP
#include <cynac/core/dsp.hpp>
#endif
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string_view>
#ifdef CYNAC_BENCH_VULKAN
int gpuBench();
#endif
using namespace cynac;
namespace {
void require(const cynnl::Status &s) {
    if (!s)
        throw std::runtime_error(s.message);
}
void latency() {
    for (auto preset : {NacPreset::Lite, NacPreset::Desktop}) {
        NacConfig c;
        c.preset = preset;
        auto r = CpuNacSession::create(c);
        if (!r)
            throw std::runtime_error(r.status().message);
        auto s = std::move(r.value());
        size_t bytes =
            (s.network().encEmaParams().size() + s.network().mlpEmaParams().size()) * sizeof(float);
        std::cout << (preset == NacPreset::Lite ? "Lite" : "Desktop") << " inference snapshot=" << bytes
                  << " bytes\n";
        for (uint32_t n : {16, 64, 128}) {
            std::vector<NacQuery> q(n);
            std::vector<NacAcousticParams> out(n);
            for (uint32_t i = 0; i < n; ++i)
                q[i] = {{-4, float(i % 8) * .2f, 1.5f}, {4, 2, 1.5f}};
            LockFreeAcousticReader reader(n);
            require(s.publish(q, reader, 1));
            uint64_t gen = 0;
            auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 20000; ++i)
                if (!reader.read(out, gen))
                    throw std::runtime_error("reader failed");
            auto end = std::chrono::steady_clock::now();
            std::cout << n << " sources: parameter reader "
                      << std::chrono::duration<double, std::micro>(end - start).count() / 20000 << " us";
            start = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i)
                require(s.infer(q, out));
            end = std::chrono::steady_clock::now();
            std::cout << ", neural CPU worker "
                      << std::chrono::duration<double, std::micro>(end - start).count() / 50 << " us\n";
        }
    }
}
void accuracy() {
    MultiRoomSimulator sim;
    double rt = 0, wet = 0, trans = 0, angle = 0;
    for (int i = 0; i < 64; ++i) {
        sim.doorOpen = float(i % 2);
        NacQuery q{{-8 + float(i % 8) * 2, 1, 1.5f}, {4, float(i / 8) * .3f, 1.5f}};
        auto ref = sim.evaluate(q, 10000, 42), approx = sim.evaluate(q, 256, 17);
        for (int b = 0; b < 4; ++b) {
            rt += std::fabs(approx.rt60[b] / ref.rt60[b] - 1) * 100;
            wet += std::fabs(approx.wetDb[b] - ref.wetDb[b]);
            trans += std::fabs(10 * std::log10(std::max(approx.transmission[b], 1e-8f) /
                                               std::max(ref.transmission[b], 1e-8f)));
        }
        angle +=
            std::acos(std::clamp(dot(normalized(ref.portalDir), normalized(approx.portalDir)), -1.f, 1.f)) *
            57.29578f;
    }
    std::cout << "256-ray aggregation vs 10000-ray reference (64 pairs): transmission=" << trans / 256
              << " dB, RT60=" << rt / 256 << "%, wet=" << wet / 256 << " dB, portal=" << angle / 64
              << " deg\n";
}
void dump(const std::filesystem::path &dir) {
    std::filesystem::create_directories(dir);
    MultiRoomSimulator sim;
    std::ofstream ppm(dir / "acoustic_field.ppm", std::ios::binary);
    ppm << "P6\n160 80\n255\n";
    sim.doorOpen = 1;
    for (int y = 0; y < 80; ++y)
        for (int x = 0; x < 160; ++x) {
            auto p = sim.evaluate(
                {{-5, 2, 1.5f}, {-9.9f + float(x) * 19.8f / 159, -4.9f + float(y) * 9.8f / 79, 1.5f}}, 256);
            std::array<uint8_t, 3> rgb{uint8_t(255 * p.transmission[3]), uint8_t(255 * p.rt60[2] / 8),
                                       uint8_t(255 * std::clamp((p.wetDb[2] + 80) / 100, 0.f, 1.f))};
            ppm.write(reinterpret_cast<char *>(rgb.data()), 3);
        }
#if CYNAC_ENABLE_DSP
    constexpr uint32_t rate = 48000;
    std::vector<float> mono(rate * 3), stereo(mono.size() * 2);
    cynnl::Rng rng(42);
    for (size_t i = 0; i < mono.size(); ++i) {
        float t = float(i) / rate;
        if (t < 1)
            mono[i] = .15f * (std::sin(6.2831853f * 220 * t) + .5f * std::sin(6.2831853f * 2000 * t) +
                              rng.nextUniform(-.5f, .5f));
    }
    std::array<const char *, 4> names{"door_closed.wav", "door_open.wav", "concrete_room.wav",
                                      "carpet_room.wav"};
    for (size_t i = 0; i < 4; ++i) {
        sim.doorOpen = i == 1 ? 1.f : 0.f;
        NacQuery q = i < 2    ? NacQuery{{-4, 2, 1.5f}, {4, 2, 1.5f}}
                     : i == 2 ? NacQuery{{-7, 1, 1.5f}, {-2, 1, 1.5f}}
                              : NacQuery{{2, 1, 1.5f}, {7, 1, 1.5f}};
        ReferenceDsp dsp(rate);
        dsp.setTarget(sim.evaluate(q, 10000));
        if (!dsp.process(mono, stereo))
            throw std::runtime_error("DSP failed");
        require(writeWav(dir / names[i], stereo));
    }
#endif
    std::cout << "Exports: " << dir.string() << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        latency();
        accuracy();
        for (int i = 1; i < argc; ++i) {
            if (std::string_view(argv[i]) == "--dump-audio" && i + 1 < argc)
                dump(argv[++i]);
#ifdef CYNAC_BENCH_VULKAN
            else if (std::string_view(argv[i]) == "--gpu")
                return gpuBench();
#endif
            else
                throw std::runtime_error("Usage: cynac-bench [--dump-audio DIR] [--gpu]");
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
