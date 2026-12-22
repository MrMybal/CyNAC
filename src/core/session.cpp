// SPDX-License-Identifier: MIT
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cynac/core/session.hpp>
#include <cynnl/core/serializer.hpp>
#include <fstream>
#include <string>
#include <utility>
namespace cynac {
namespace {
// Inference is processed in chunks of this many queries (bounded workspace memory).
constexpr uint32_t kInferChunk = 1024;
constexpr std::array<uint8_t, 8> kMagic{'C', 'Y', 'N', 'A', 'C', 0, 1, 0};
constexpr size_t kHeaderBytes = 8 + 4 + 6 * 4 + 3 * 4 + 2 * 4 + 4 + 2 * 4 + 4;
constexpr uint64_t kMaxFileBytes = 32ull * 1024 * 1024;
cynnl::Status error(const char *msg) {
    return cynnl::Status::error(cynnl::StatusCode::InvalidArgument, msg);
}
void append(std::vector<uint8_t> &v, uint32_t x) {
    for (int i = 0; i < 4; ++i)
        v.push_back(uint8_t(x >> (8 * i)));
}
uint32_t take(std::span<const uint8_t> v, size_t &pos) {
    uint32_t x = 0;
    for (int i = 0; i < 4; ++i)
        x |= uint32_t(v[pos++]) << (8 * i);
    return x;
}
} // namespace
// Three copies of the inference weights: one the training side fills, one the inference side reads, and the
// newest complete one, which both exchange with their own. With two, training would have to wait for the
// end of a long inference.
struct CpuNacSession::InferenceWeights {
    static constexpr uint32_t kFresh = 4; // the newest copy was not read yet
    std::array<cynnl::CpuNetwork, 3> copies;
    uint32_t training = 0;           // owned by the training side
    std::atomic<uint32_t> newest{1}; // index | kFresh
    uint32_t inference = 2;          // owned by the inference side
    const cynnl::CpuNetwork &latest() noexcept {
        // The release of syncInference() makes the copied weights visible to the acquire here, and the
        // other way round for the copy that is given back.
        if (newest.load(std::memory_order_relaxed) & kFresh)
            inference = newest.exchange(inference, std::memory_order_acq_rel) & ~kFresh;
        return copies[inference];
    }
};
CpuNacSession::CpuNacSession() = default;
CpuNacSession::~CpuNacSession() = default;
CpuNacSession::CpuNacSession(CpuNacSession &&) noexcept = default;
CpuNacSession &CpuNacSession::operator=(CpuNacSession &&) noexcept = default;
void CpuNacSession::syncInference() noexcept {
    auto &w = *weights_;
    auto &to = w.copies[w.training];
    // Same choice as CpuNetwork::infer(useEmaWeights = true).
    const bool ema = network_.config().ema.enabled;
    const auto &mlp =
        ema ? std::as_const(network_).mlpEmaParams() : std::as_const(network_).mlpMasterParams();
    const auto &enc =
        ema ? std::as_const(network_).encEmaParams() : std::as_const(network_).encMasterParams();
    std::copy(mlp.begin(), mlp.end(), (ema ? to.mlpEmaParams() : to.mlpMasterParams()).begin());
    std::copy(enc.begin(), enc.end(), (ema ? to.encEmaParams() : to.encMasterParams()).begin());
    w.training = w.newest.exchange(w.training | InferenceWeights::kFresh, std::memory_order_acq_rel) &
                 ~InferenceWeights::kFresh;
}
cynnl::Result<CpuNacSession> CpuNacSession::adopt(const NacConfig &cfg, cynnl::CpuNetwork &&net) {
    if (auto st = cynnl::checkCompatible(net.config(), networkConfig(cfg)); !st)
        return cynnl::Status::error(cynnl::StatusCode::InvalidFormat,
                                    "Inconsistent CyNNL model/config: " + st.message);
    if (net.inputDim() != 10 || net.outputDim() != 16 || net.networkCount() != 1)
        return error("Inconsistent CyNNL model dimensions");
    const uint32_t chunk = std::min(cfg.maxInferBatchSize, kInferChunk);
    auto ws = cynnl::CpuInferWorkspace::create(net, chunk);
    if (!ws)
        return ws.status();
    CpuNacSession s;
    s.weights_ = std::make_unique<InferenceWeights>();
    for (auto &copy : s.weights_->copies) {
        auto made = cynnl::CpuNetwork::create(net.config());
        if (!made)
            return made.status();
        copy = std::move(made.value());
        copy.mlpOptimStates().clear(); // never trained
        copy.encOptimStates().clear();
    }
    s.config_ = cfg;
    s.network_ = std::move(net);
    s.syncInference();
    s.workspace_ = std::move(ws.value());
    s.trainInputs_.resize(size_t(cfg.maxTrainBatchSize) * 10);
    s.trainTargets_.resize(size_t(cfg.maxTrainBatchSize) * 16);
    s.inputs_.resize(size_t(chunk) * 10);
    s.outputs_.resize(size_t(chunk) * 16);
    s.prepared_.resize(cfg.maxSources);
    return s;
}
cynnl::Result<CpuNacSession> CpuNacSession::create(const NacConfig &cfg) {
    if (!validConfig(cfg))
        return error("Invalid NacConfig");
    auto net = cynnl::CpuNetwork::create(networkConfig(cfg));
    if (!net)
        return net.status();
    return adopt(cfg, std::move(net.value()));
}
cynnl::Result<float> CpuNacSession::train(std::span<const NacQuery> q,
                                          std::span<const NacAcousticParams> targets) {
    if (q.size() != targets.size() || q.size() > config_.maxTrainBatchSize)
        return error("Invalid training batch size");
    if (q.empty())
        return 0.f;
    for (size_t i = 0; i < q.size(); ++i) {
        auto x = prepareQuery(q[i], config_.bounds);
        std::copy(x.begin(), x.end(), trainInputs_.begin() + i * 10);
        auto y = packParams(targets[i]);
        std::copy(y.begin(), y.end(), trainTargets_.begin() + i * 16);
    }
    const auto n = static_cast<uint32_t>(q.size());
    auto loss = network_.tryTrainStep(std::span<const float>(trainInputs_).first(size_t(n) * 10),
                                      std::span<const float>(trainTargets_).first(size_t(n) * 16), n);
    if (loss)
        syncInference();
    return loss;
}
cynnl::Status CpuNacSession::infer(std::span<const NacQuery> q, std::span<NacAcousticParams> out) {
    if (q.size() != out.size() || q.size() > config_.maxInferBatchSize)
        return error("Invalid inference batch size");
    const size_t chunk = workspace_.maxBatch();
    const auto &net = weights_->latest(); // the same for every chunk
    for (size_t first = 0; first < q.size(); first += chunk) {
        const size_t n = std::min(chunk, q.size() - first);
        for (size_t i = 0; i < n; ++i) {
            auto x = prepareQuery(q[first + i], config_.bounds);
            std::copy(x.begin(), x.end(), inputs_.begin() + i * 10);
        }
        auto st =
            net.infer(std::span<const float>(inputs_).first(n * 10), std::span<float>(outputs_).first(n * 16),
                      static_cast<uint32_t>(n), workspace_, true);
        if (!st)
            return st;
        for (size_t i = 0; i < n; ++i)
            out[first + i] = unpackParams(std::span<const float, 16>(outputs_.data() + i * 16, 16));
    }
    return {};
}
cynnl::Status CpuNacSession::infer(std::span<const NacQuery> q, std::span<NacAcousticParams> out,
                                   std::span<uint8_t> outside) {
    if (outside.size() != q.size())
        return error("Invalid out-of-bounds report size");
    if (auto st = infer(q, out); !st)
        return st;
    std::transform(q.begin(), q.end(), outside.begin(),
                   [&](const NacQuery &one) { return uint8_t(outOfBounds(one, config_.bounds)); });
    return {};
}
cynnl::Status CpuNacSession::publish(std::span<const NacQuery> q, LockFreeAcousticReader &r,
                                     uint64_t generation) {
    if (q.size() > r.capacity() || q.size() > config_.maxSources)
        return error("Too many sources for reader");
    auto prepared = std::span(prepared_).first(q.size());
    auto st = infer(q, prepared);
    if (!st)
        return st;
    return r.publish(prepared, generation) ? cynnl::Status{} : error("Reader busy; retry on worker");
}
cynnl::Status CpuNacSession::save(const std::filesystem::path &path) const {
    auto model = cynnl::serializeNetwork(network_, cynnl::SaveFlags::FullWithOptim);
    if (!model)
        return model.status();
    if (model.value().empty() || model.value().size() > kMaxFileBytes - kHeaderBytes - 4)
        return error("CyNNL payload exceeds the .cynac size limit");
    std::vector<uint8_t> bytes(kMagic.begin(), kMagic.end());
    bytes.reserve(kHeaderBytes + model.value().size() + 4);
    append(bytes, static_cast<uint32_t>(config_.preset));
    for (float f : {config_.bounds.min.x, config_.bounds.min.y, config_.bounds.min.z, config_.bounds.max.x,
                    config_.bounds.max.y, config_.bounds.max.z})
        append(bytes, std::bit_cast<uint32_t>(f));
    append(bytes, config_.maxSources);
    append(bytes, config_.maxTrainBatchSize);
    append(bytes, config_.maxInferBatchSize);
    append(bytes, std::bit_cast<uint32_t>(config_.emaDecay));
    append(bytes, std::bit_cast<uint32_t>(config_.learningRate));
    append(bytes, config_.emaEnabled ? 1 : 0);
    append(bytes, uint32_t(config_.seed));
    append(bytes, uint32_t(config_.seed >> 32));
    append(bytes, static_cast<uint32_t>(model.value().size()));
    bytes.insert(bytes.end(), model.value().begin(), model.value().end());
    append(bytes, cynnl::crc32(bytes));
    // Atomic replacement: never leave a truncated .cynac behind.
    static std::atomic<uint64_t> serial{0};
    auto temp = path;
    temp += ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
            std::to_string(serial.fetch_add(1));
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.flush();
        if (!out) {
            out.close();
            std::error_code ec;
            std::filesystem::remove(temp, ec);
            return cynnl::Status::error(cynnl::StatusCode::IoError, "Cannot write .cynac");
        }
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        return cynnl::Status::error(cynnl::StatusCode::IoError, "Cannot replace .cynac: " + ec.message());
    }
    return {};
}
cynnl::Result<CpuNacSession> CpuNacSession::load(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        return cynnl::Status::error(cynnl::StatusCode::IoError, "Cannot open .cynac");
    const auto size = static_cast<long long>(in.tellg());
    if (size < static_cast<long long>(kHeaderBytes + 4) || size > static_cast<long long>(kMaxFileBytes))
        return cynnl::Status::error(cynnl::StatusCode::InvalidFormat, "Invalid .cynac size");
    in.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(size));
    if (!in)
        return cynnl::Status::error(cynnl::StatusCode::IoError, "Cannot read .cynac");
    return loadFromMemory(bytes);
}
cynnl::Result<CpuNacSession> CpuNacSession::loadFromMemory(std::span<const uint8_t> bytes) {
    if (bytes.size() < kHeaderBytes + 4 || bytes.size() > kMaxFileBytes)
        return cynnl::Status::error(cynnl::StatusCode::InvalidFormat, "Invalid .cynac size");
    if (!std::equal(kMagic.begin(), kMagic.end(), bytes.begin()))
        return cynnl::Status::error(cynnl::StatusCode::InvalidFormat, "Invalid .cynac header/version");
    size_t crcPos = bytes.size() - 4;
    if (take(bytes, crcPos) != cynnl::crc32(bytes.first(bytes.size() - 4)))
        return cynnl::Status::error(cynnl::StatusCode::ChecksumMismatch, "Corrupt .cynac checksum");
    size_t pos = kMagic.size();
    NacConfig cfg;
    cfg.preset = static_cast<NacPreset>(take(bytes, pos));
    auto f = [&]() { return std::bit_cast<float>(take(bytes, pos)); };
    cfg.bounds.min = {f(), f(), f()};
    cfg.bounds.max = {f(), f(), f()};
    cfg.maxSources = take(bytes, pos);
    cfg.maxTrainBatchSize = take(bytes, pos);
    cfg.maxInferBatchSize = take(bytes, pos);
    cfg.emaDecay = f();
    cfg.learningRate = f();
    uint32_t ema = take(bytes, pos);
    cfg.emaEnabled = ema != 0;
    uint64_t low = take(bytes, pos);
    cfg.seed = low | (uint64_t(take(bytes, pos)) << 32);
    uint32_t modelSize = take(bytes, pos);
    if (!validConfig(cfg) || ema > 1 || modelSize != bytes.size() - pos - 4)
        return cynnl::Status::error(cynnl::StatusCode::InvalidFormat, "Invalid .cynac metadata");
    auto net = cynnl::deserializeNetwork(bytes.subspan(pos, modelSize));
    if (!net)
        return net.status();
    return adopt(cfg, std::move(net.value()));
}
} // namespace cynac
