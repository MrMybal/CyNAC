// SPDX-License-Identifier: MIT
// Minimal parameter producer: the consuming module owns DSP / spatialization.
#include <cynac/core/session.hpp>
#include <cynac/core/simulator.hpp>
#include <iostream>

int main() {
    cynac::NacConfig config;
    auto created = cynac::CpuNacSession::create(config);
    if (!created) {
        std::cerr << created.status().message << '\n';
        return 1;
    }
    auto session = std::move(created.value());
    std::array<cynac::NacQuery, 1> queries{{{{-4, 2, 1.5f}, {4, 2, 1.5f}}}};
    cynac::MultiRoomSimulator scene;
    scene.doorOpen = 1;
    std::array<cynac::NacAcousticParams, 1> targets{scene.evaluate(queries[0])};
    for (int step = 0; step < 200; ++step) {
        auto loss = session.train(queries, targets);
        if (!loss) {
            std::cerr << loss.status().message << '\n';
            return 1;
        }
    }
    std::array<cynac::NacAcousticParams, 1> parameters;
    auto status = session.infer(queries, parameters);
    if (!status) {
        std::cerr << status.message << '\n';
        return 1;
    }
    std::cout << "Transmission 8 kHz: " << parameters[0].transmission[3]
              << " | RT60 2 kHz: " << parameters[0].rt60[2] << " s | wet 2 kHz: " << parameters[0].wetDb[2]
              << " dB\n";
    // Send parameters to your own consumer here.
}
