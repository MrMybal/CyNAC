// SPDX-License-Identifier: MIT
#include <algorithm>
#include <cynac/core/dsp.hpp>
#include <fstream>
#include <stdexcept>
namespace cynac {
ReferenceDsp::ReferenceDsp(uint32_t rate)
    : rate_(rate), smoothing_(1 - std::exp(-1.f / (.025f * float(rate)))) {
    if (rate < 8000 || rate > 192000)
        throw std::invalid_argument("DSP sample rate outside [8000,192000]");
    constexpr std::array<float, 4> seconds{.0297f, .0371f, .0411f, .0437f};
    for (size_t c = 0; c < 4; ++c)
        delay_[c].resize(size_t(seconds[c] * float(rate)) + 1);
    early_.resize(rate / 4 + 1);
    constexpr std::array<float, 3> hz{250, 1000, 4000};
    for (size_t i = 0; i < 3; ++i)
        coeff_[i] = 1 - std::exp(-6.283185307f * hz[i] / float(rate));
    setTarget(NacAcousticParams{});
    smooth_ = target_;
}
void ReferenceDsp::setTarget(NacAcousticParams p) noexcept {
    p = sanitize(p);
    for (size_t b = 0; b < 4; ++b) {
        target_[b] = std::sqrt(p.transmission[b]);
        target_[b + 4] = p.rt60[b];
        target_[b + 8] = std::pow(10.f, p.wetDb[b] / 20);
    }
    target_[12] = p.portalDir.x;
    target_[13] = p.portalDir.y;
    target_[14] = p.portalDir.z;
    target_[15] = p.earlyDelayMs;
}
bool ReferenceDsp::process(std::span<const float> mono, std::span<float> stereo) noexcept {
    if (stereo.size() != mono.size() * 2)
        return false;
    for (size_t s = 0; s < mono.size(); ++s) {
        for (size_t i = 0; i < 16; ++i)
            smooth_[i] += smoothing_ * (target_[i] - smooth_[i]);
        float x = std::isfinite(mono[s]) ? std::clamp(mono[s], -8.f, 8.f) : 0;
        for (size_t i = 0; i < 3; ++i)
            low_[i] += coeff_[i] * (x - low_[i]);
        Bands bands{low_[0], low_[1] - low_[0], low_[2] - low_[1], x - low_[2]};
        early_[earlyCursor_] = bands;
        size_t lag = std::min(size_t(smooth_[15] * float(rate_) / 1000), early_.size() - 1);
        Bands injection = early_[(earlyCursor_ + early_.size() - lag) % early_.size()];
        earlyCursor_ = (earlyCursor_ + 1) % early_.size();
        std::array<Bands, 4> tail{};
        for (size_t c = 0; c < 4; ++c)
            tail[c] = delay_[c][cursor_[c]];
        float direct = 0, wetL = 0, wetR = 0;
        for (size_t b = 0; b < 4; ++b) {
            direct += bands[b] * smooth_[b];
            float a = tail[0][b], bb = tail[1][b], c = tail[2][b], d = tail[3][b];
            std::array<float, 4> mixed{.5f * (a + bb + c + d), .5f * (a - bb + c - d), .5f * (a + bb - c - d),
                                       .5f * (a - bb - c + d)};
            for (size_t k = 0; k < 4; ++k) {
                float gain = std::pow(10.f, -3 * float(delay_[k].size()) / (float(rate_) * smooth_[b + 4]));
                delay_[k][cursor_[k]][b] = .2f * injection[b] + gain * mixed[k];
            }
            wetL += (a + c) * smooth_[b + 8] * .35f;
            wetR += (bb + d) * smooth_[b + 8] * .35f;
        }
        for (size_t c = 0; c < 4; ++c)
            cursor_[c] = (cursor_[c] + 1) % delay_[c].size();
        float pan = std::clamp(smooth_[12], -1.f, 1.f);
        stereo[2 * s] = direct * std::sqrt(.5f * (1 - pan)) + wetL;
        stereo[2 * s + 1] = direct * std::sqrt(.5f * (1 + pan)) + wetR;
    }
    return true;
}
cynnl::Status writeWav(const std::filesystem::path &path, std::span<const float> data, uint32_t rate,
                       uint16_t channels) {
    if ((channels != 1 && channels != 2) || rate < 8000 || rate > 192000 || data.size() % channels ||
        data.size() > 0x7ffff000u)
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, "Invalid WAV dimensions");
    std::ofstream out(path, std::ios::binary);
    auto u16 = [&](uint16_t v) {
        out.put(char(v));
        out.put(char(v >> 8));
    };
    auto u32 = [&](uint32_t v) {
        u16(uint16_t(v));
        u16(uint16_t(v >> 16));
    };
    out.write("RIFF", 4);
    u32(36 + uint32_t(data.size() * 2));
    out.write("WAVEfmt ", 8);
    u32(16);
    u16(1);
    u16(channels);
    u32(rate);
    u32(rate * channels * 2);
    u16(uint16_t(channels * 2));
    u16(16);
    out.write("data", 4);
    u32(uint32_t(data.size() * 2));
    for (float f : data) {
        if (!std::isfinite(f))
            f = 0;
        auto v = static_cast<int16_t>(std::lround(std::clamp(f, -1.f, 1.f) * 32767));
        u16(static_cast<uint16_t>(v));
    }
    return out ? cynnl::Status{} : cynnl::Status::error(cynnl::StatusCode::IoError, "Cannot write WAV");
}
} // namespace cynac
