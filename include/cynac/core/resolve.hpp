// SPDX-License-Identifier: MIT
#pragma once
#include "types.hpp"
namespace cynac {
// Fixed 128-bin Schroeder EDC, linear fit between -5 and -35 dB.
[[nodiscard]] NacAcousticParams resolveAcousticTargets(std::span<const NacRaySample>,
                                                       ResolveConfig = {}) noexcept;
} // namespace cynac
