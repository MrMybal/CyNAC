// SPDX-License-Identifier: MIT
#pragma once
#include "reader.hpp"
#include <cynnl/core/network.hpp>
#include <filesystem>
namespace cynac {
// Worker-thread API. All neural work is delegated to unmodified CyNNL.
class CpuNacSession {
  public:
    static cynnl::Result<CpuNacSession> create(const NacConfig &);
    cynnl::Result<float> train(std::span<const NacQuery>, std::span<const NacAcousticParams>);
    cynnl::Status infer(std::span<const NacQuery>, std::span<NacAcousticParams>);
    cynnl::Status publish(std::span<const NacQuery>, LockFreeAcousticReader &, uint64_t generation);
    cynnl::Status save(const std::filesystem::path &) const;
    static cynnl::Result<CpuNacSession> load(const std::filesystem::path &);
    const NacConfig &config() const noexcept { return config_; }
    cynnl::CpuNetwork &network() noexcept { return network_; }
    const cynnl::CpuNetwork &network() const noexcept { return network_; }

  private:
    NacConfig config_{};
    cynnl::CpuNetwork network_;
    std::vector<float> inputs_, outputs_;
    std::vector<NacAcousticParams> prepared_;
};
} // namespace cynac
