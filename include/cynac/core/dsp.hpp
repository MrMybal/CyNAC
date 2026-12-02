// SPDX-License-Identifier: MIT
#pragma once
#include "types.hpp"
#include <filesystem>
#include <vector>
namespace cynac {
// Optional demonstrator. The production library's output is NacAcousticParams.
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
};
cynnl::Status writeWav(const std::filesystem::path &, std::span<const float> interleaved,
                       uint32_t sampleRate = 48000, uint16_t channels = 2);
} // namespace cynac
