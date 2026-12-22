// SPDX-License-Identifier: MIT
#pragma once
#include "types.hpp"
namespace cynac {
// Fixed 128-bin Schroeder EDC, linear fit between -5 and -35 dB. Bins get wider with time. Samples after
// maxDelayMs count too: they give the energy and the slope of what follows the histogram.
[[nodiscard]] NacAcousticParams resolveAcousticTargets(std::span<const NacRaySample>,
                                                       ResolveConfig = {}) noexcept;
} // namespace cynac
