// SPDX-License-Identifier: MIT
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cynac/core/session.hpp>
#include <cynnl/core/serializer.hpp>
#include <fstream>
#include <string>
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
    s.config_ = cfg;
    s.network_ = std::move(net);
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
    return network_.tryTrainStep(std::span<const float>(trainInputs_).first(size_t(n) * 10),
                                 std::span<const float>(trainTargets_).first(size_t(n) * 16), n);
}
cynnl::Status CpuNacSession::infer(std::span<const NacQuery> q, std::span<NacAcousticParams> out) {
    if (q.size() != out.size() || q.size() > config_.maxInferBatchSize)
        return error("Invalid inference batch size");
    const size_t chunk = workspace_.maxBatch();
    for (size_t first = 0; first < q.size(); first += chunk) {
        const size_t n = std::min(chunk, q.size() - first);
        for (size_t i = 0; i < n; ++i) {
            auto x = prepareQuery(q[first + i], config_.bounds);
            std::copy(x.begin(), x.end(), inputs_.begin() + i * 10);
        }
        auto st = network_.infer(std::span<const float>(inputs_).first(n * 10),
                                 std::span<float>(outputs_).first(n * 16), static_cast<uint32_t>(n),
                                 workspace_, true);
        if (!st)
            return st;
        for (size_t i = 0; i < n; ++i)
            out[first + i] = unpackParams(std::span<const float, 16>(outputs_.data() + i * 16, 16));
    }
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
    if (!in || !std::equal(kMagic.begin(), kMagic.end(), bytes.begin()))
        return cynnl::Status::error(cynnl::StatusCode::InvalidFormat, "Invalid .cynac header/version");
    size_t crcPos = bytes.size() - 4;
    if (take(bytes, crcPos) != cynnl::crc32(std::span<const uint8_t>(bytes).first(bytes.size() - 4)))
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
    auto net = cynnl::deserializeNetwork(std::span<const uint8_t>(bytes).subspan(pos, modelSize));
    if (!net)
        return net.status();
    return adopt(cfg, std::move(net.value()));
}
} // namespace cynac
