// SPDX-License-Identifier: MIT
#pragma once
#include "reader.hpp"
#include <cynnl/core/network.hpp>
#include <filesystem>
#include <memory>
namespace cynac {
// Worker-thread API. All neural work is delegated to unmodified CyNNL (>= 0.3).
// All scratch memory is reserved by create()/load*(): train(), infer() and publish() do not
// allocate afterwards (inference runs through a cynnl::CpuInferWorkspace, in chunks).
// Threads: the training side (train, save, network, syncInference) and the inference side (infer, publish)
// may run at the same time, one thread each. Inference reads weights of its own, replaced at the end of each
// training step: a batch is answered with the weights of one step, the newest when it starts, and neither
// side waits for the other. Moving or destroying the session needs both sides stopped.
class CpuNacSession {
  public:
    ~CpuNacSession();
    CpuNacSession(CpuNacSession &&) noexcept;
    CpuNacSession &operator=(CpuNacSession &&) noexcept;
    static cynnl::Result<CpuNacSession> create(const NacConfig &);
    // Errors (nothing is updated): batch size, non-finite loss or gradients (CyNNL tryTrainStep).
    cynnl::Result<float> train(std::span<const NacQuery>, std::span<const NacAcousticParams>);
    cynnl::Status infer(std::span<const NacQuery>, std::span<NacAcousticParams>);
    // Also sets outside[i] to 1 when query i is outOfBounds(), 0 otherwise. The answers are the same.
    cynnl::Status infer(std::span<const NacQuery>, std::span<NacAcousticParams>, std::span<uint8_t> outside);
    cynnl::Status publish(std::span<const NacQuery>, LockFreeAcousticReader &, uint64_t generation);
    // Atomic replacement: written to a sibling temporary file, then renamed.
    cynnl::Status save(const std::filesystem::path &) const;
    static cynnl::Result<CpuNacSession> load(const std::filesystem::path &);
    // The bytes of a whole .cynac file, from an archive for instance: any alignment, not kept.
    static cynnl::Result<CpuNacSession> loadFromMemory(std::span<const uint8_t>);
    const NacConfig &config() const noexcept { return config_; }
    // The network being trained. Call syncInference() after changing its weights by hand: infer() and
    // publish() do not see them before.
    cynnl::CpuNetwork &network() noexcept { return network_; }
    const cynnl::CpuNetwork &network() const noexcept { return network_; }
    // Gives the current weights of network() to inference. train() does it; no allocation.
    void syncInference() noexcept;

  private:
    // cynnl::Result<T> default-constructs T on its error path.
    friend class cynnl::Result<CpuNacSession>;
    CpuNacSession();
    static cynnl::Result<CpuNacSession> adopt(const NacConfig &, cynnl::CpuNetwork &&);
    struct InferenceWeights;
    NacConfig config_{};
    cynnl::CpuNetwork network_;
    std::unique_ptr<InferenceWeights> weights_;
    cynnl::CpuInferWorkspace workspace_;
    std::vector<float> trainInputs_, trainTargets_, inputs_, outputs_;
    std::vector<NacAcousticParams> prepared_;
};
} // namespace cynac
