// SPDX-License-Identifier: MIT
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cynac/core/session.hpp>
#include <fstream>
#include <iterator>
namespace cynac {
namespace {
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
struct Temp {
    std::filesystem::path path;
    explicit Temp(const std::filesystem::path &dest) {
        static std::atomic<uint64_t> serial{0};
        path = dest;
        path += std::string(".cynnl-tmp-") +
                std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
                std::to_string(serial.fetch_add(1));
    }
    ~Temp() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};
} // namespace
cynnl::Result<CpuNacSession> CpuNacSession::create(const NacConfig &cfg) {
    if (!validConfig(cfg))
        return error("Invalid NacConfig");
    auto net = cynnl::CpuNetwork::create(networkConfig(cfg));
    if (!net)
        return net.status();
    CpuNacSession s;
    s.config_ = cfg;
    s.network_ = std::move(net.value());
    return s;
}
cynnl::Result<float> CpuNacSession::train(std::span<const NacQuery> q,
                                          std::span<const NacAcousticParams> targets) {
    if (q.size() != targets.size() || q.size() > config_.maxTrainBatchSize)
        return error("Invalid training batch size");
    if (q.empty())
        return 0.f;
    inputs_.resize(q.size() * 10);
    outputs_.resize(q.size() * 16);
    for (size_t i = 0; i < q.size(); ++i) {
        auto x = prepareQuery(q[i], config_.bounds);
        std::copy(x.begin(), x.end(), inputs_.begin() + i * 10);
        auto y = packParams(targets[i]);
        std::copy(y.begin(), y.end(), outputs_.begin() + i * 16);
    }
    return network_.trainStep(inputs_, outputs_, static_cast<uint32_t>(q.size()));
}
cynnl::Status CpuNacSession::infer(std::span<const NacQuery> q, std::span<NacAcousticParams> out) {
    if (q.size() != out.size() || q.size() > config_.maxInferBatchSize)
        return error("Invalid inference batch size");
    if (q.empty())
        return {};
    inputs_.resize(q.size() * 10);
    outputs_.resize(q.size() * 16);
    for (size_t i = 0; i < q.size(); ++i) {
        auto x = prepareQuery(q[i], config_.bounds);
        std::copy(x.begin(), x.end(), inputs_.begin() + i * 10);
    }
    network_.infer(inputs_, outputs_, static_cast<uint32_t>(q.size()), true);
    for (size_t i = 0; i < q.size(); ++i)
        out[i] = unpackParams(std::span<const float, 16>(outputs_.data() + i * 16, 16));
    return {};
}
cynnl::Status CpuNacSession::publish(std::span<const NacQuery> q, LockFreeAcousticReader &r,
                                     uint64_t generation) {
    if (q.size() > r.capacity() || q.size() > config_.maxSources)
        return error("Too many sources for reader");
    prepared_.resize(q.size());
    auto st = infer(q, prepared_);
    if (!st)
        return st;
    return r.publish(prepared_, generation) ? cynnl::Status{} : error("Reader busy; retry on worker");
}
cynnl::Status CpuNacSession::save(const std::filesystem::path &path) const {
    Temp temp(path);
    auto st = network_.save(temp.path, cynnl::SaveFlags::FullWithOptim);
    if (!st)
        return st;
    std::ifstream in(temp.path, std::ios::binary);
    std::vector<uint8_t> model((std::istreambuf_iterator<char>(in)), {});
    if (model.empty())
        return error("Cannot read CyNNL payload");
    std::vector<uint8_t> bytes{'C', 'Y', 'N', 'A', 'C', 0, 1, 0};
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
    append(bytes, static_cast<uint32_t>(model.size()));
    bytes.insert(bytes.end(), model.begin(), model.end());
    append(bytes, cynnl::crc32(bytes));
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return out ? cynnl::Status{} : cynnl::Status::error(cynnl::StatusCode::IoError, "Cannot write .cynac");
}
cynnl::Result<CpuNacSession> CpuNacSession::load(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        return error("Cannot open .cynac");
    auto size = in.tellg();
    if (size < 80 || size > 32 * 1024 * 1024)
        return error("Invalid .cynac size");
    in.seekg(0);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.read(reinterpret_cast<char *>(bytes.data()), size);
    constexpr std::array<uint8_t, 8> magic{'C', 'Y', 'N', 'A', 'C', 0, 1, 0};
    if (!in || !std::equal(magic.begin(), magic.end(), bytes.begin()))
        return error("Invalid .cynac header/version");
    size_t crcPos = bytes.size() - 4;
    if (take(bytes, crcPos) != cynnl::crc32(std::span<const uint8_t>(bytes).first(bytes.size() - 4)))
        return error("Corrupt .cynac checksum");
    size_t pos = 8;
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
        return error("Invalid .cynac metadata");
    Temp temp(std::filesystem::temp_directory_path() / "cynac-load");
    {
        std::ofstream out(temp.path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(bytes.data() + pos), modelSize);
        if (!out)
            return error("Cannot stage .cynac payload");
    }
    auto net = cynnl::CpuNetwork::load(temp.path);
    if (!net)
        return net.status();
    auto expected = networkConfig(cfg);
    auto shape = cynnl::CpuNetwork::create(expected);
    if (!shape)
        return shape.status();
    if (net.value().inputDim() != 10 || net.value().outputDim() != 16 || net.value().networkCount() != 1 ||
        net.value().config().mlp.hiddenWidth != expected.mlp.hiddenWidth ||
        net.value().config().mlp.hiddenLayers != expected.mlp.hiddenLayers ||
        net.value().encMasterParams().size() != shape.value().encMasterParams().size() ||
        net.value().mlpMasterParams().size() != shape.value().mlpMasterParams().size())
        return error("Inconsistent CyNNL model/config");
    CpuNacSession s;
    s.config_ = cfg;
    s.network_ = std::move(net.value());
    return s;
}
} // namespace cynac
