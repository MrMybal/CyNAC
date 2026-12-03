// SPDX-License-Identifier: MIT
#pragma once
#include "types.hpp"
#include <filesystem>
#include <vector>
namespace cynac {
// Optional demonstrator. The production library's output is NacAcousticParams.
// Feedback states are flushed to zero below -300 dBFS, so a long silence never leaves the
// delay network in subnormal floats (no FTZ/DAZ mode is required from the host).
class ReferenceDsp {
  public:
    explicit ReferenceDsp(uint32_t sampleRate = 48000);
    void setTarget(NacAcousticParams) noexcept;
    bool process(std::span<const float> mono, std::span<float> stereo) noexcept;

  private:
    uint32_t rate_;
    float smoothing_;
    std::array<float, 3> low_{}, coeff_{};
    std::array<std::vector<Bands>, 4> delay_;
    std::array<size_t, 4> cursor_{};
    std::vector<Bands> early_;
    size_t earlyCursor_ = 0;
    std::array<float, 16> smooth_{}, target_{};
    // Feedback gains [line][band], refreshed every kGainInterval samples from the smoothed RT60.
    std::array<Bands, 4> gain_{};
    size_t gainCountdown_ = 0;
};
cynnl::Status writeWav(const std::filesystem::path &, std::span<const float> interleaved,
                       uint32_t sampleRate = 48000, uint16_t channels = 2);
} // namespace cynac
