// SPDX-License-Identifier: MIT
#pragma once
#include "reader.hpp"
#include <cynnl/core/network.hpp>
#include <filesystem>
namespace cynac {
// Worker-thread API. All neural work is delegated to unmodified CyNNL (>= 0.3).
// All scratch memory is reserved by create()/load(): train(), infer() and publish() do not
// allocate afterwards (inference runs through a cynnl::CpuInferWorkspace, in chunks).
class CpuNacSession {
  public:
    static cynnl::Result<CpuNacSession> create(const NacConfig &);
    // Errors (nothing is updated): batch size, non-finite loss or gradients (CyNNL tryTrainStep).
    cynnl::Result<float> train(std::span<const NacQuery>, std::span<const NacAcousticParams>);
    cynnl::Status infer(std::span<const NacQuery>, std::span<NacAcousticParams>);
    cynnl::Status publish(std::span<const NacQuery>, LockFreeAcousticReader &, uint64_t generation);
    // Atomic replacement: written to a sibling temporary file, then renamed.
    cynnl::Status save(const std::filesystem::path &) const;
    static cynnl::Result<CpuNacSession> load(const std::filesystem::path &);
    const NacConfig &config() const noexcept { return config_; }
    cynnl::CpuNetwork &network() noexcept { return network_; }
    const cynnl::CpuNetwork &network() const noexcept { return network_; }

  private:
    // cynnl::Result<T> default-constructs T on its error path.
    friend class cynnl::Result<CpuNacSession>;
    CpuNacSession() = default;
    static cynnl::Result<CpuNacSession> adopt(const NacConfig &, cynnl::CpuNetwork &&);
    NacConfig config_{};
    cynnl::CpuNetwork network_;
    cynnl::CpuInferWorkspace workspace_;
    std::vector<float> trainInputs_, trainTargets_, inputs_, outputs_;
    std::vector<NacAcousticParams> prepared_;
};
} // namespace cynac
