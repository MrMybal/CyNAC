---
id: reference
title: Public API reference
description: Find public headers, operations, ownership and result contracts.
section: Integration
parent: overview
order: 70
kind: api
revision: 1
---

## Core headers {#headers}

All core symbols are in namespace `cynac`. GPU session symbols are in
`cynac::vk`. Link the corresponding CMake alias.

| Header | Public types / functions |
| --- | --- |
| cynac/core/types.hpp | Vec3, Aabb, Bands, NacConfig, NacPreset, NacQuery, NacAcousticParams, NacMaterialAbsorption, NacRaySample, ResolveConfig |
| cynac/core/resolve.hpp | resolveAcousticTargets |
| cynac/core/session.hpp | CpuNacSession |
| cynac/core/reader.hpp | LockFreeAcousticReader |
| cynac/core/trace.hpp | NacTriangle, TraceConfig, NacBvhNode, NacSceneLayout, NacAcousticScene, traceAcousticRays |
| cynac/core/simulator.hpp | NacRoom, MultiRoomSimulator |
| cynac/core/dsp.hpp | Optional ReferenceDsp and writeWav |
| cynac/vk/session.hpp | VkNacSession and BufferSlice alias |

## CPU session and reader {#cpu-api}


```cpp
static cynnl::Result<CpuNacSession> create(const NacConfig&);
cynnl::Result<float> train(std::span<const NacQuery>,
                          std::span<const NacAcousticParams>);
cynnl::Status infer(std::span<const NacQuery>, std::span<NacAcousticParams>);
cynnl::Status infer(std::span<const NacQuery>, std::span<NacAcousticParams>,
                    std::span<uint8_t> outside);
cynnl::Status publish(std::span<const NacQuery>, LockFreeAcousticReader&,
                      uint64_t generation);
void syncInference() noexcept;
cynnl::Status save(const std::filesystem::path&) const;
static cynnl::Result<CpuNacSession> load(const std::filesystem::path&);
static cynnl::Result<CpuNacSession> loadFromMemory(std::span<const uint8_t>);
```


These are members of `CpuNacSession`, shown as signatures rather than free
functions. `config()` and `network()` expose configuration and the underlying
CyNNL model. Direct mutable model access is for controlled worker-side
integration; maintain valid buffer sizes and configuration, then call
`syncInference()` so that inference sees the new weights. `infer` and `publish` may
run [while another thread trains](doc:cpu#concurrent).

`LockFreeAcousticReader(capacity=128)` is non-copyable. Its
`publish(span<const NacAcousticParams>, generation)` and
`read(span<NacAcousticParams>, generationRef)` (exact count) and
`read(span<NacAcousticParams>, generationRef, countRef)` (output of at least the
published count, which is reported) return bool. Only its read path
belongs in the audio callback. See the [complete contract](doc:realtime).

## Target and representation helpers {#helpers}

- `validConfig(config)`: validate supported preset, bounds, capacities and rates.
- `networkConfig(config)`: construct the CyNNL configuration; may allocate.
- `prepareQuery(query, bounds)`: return the ten normalized/directed floats.
- `outOfBounds(query, bounds)`: true when a position is outside the learned bounds or
  not finite; `nacOutOfBounds` in `cynac.slang`.
- `sanitize(params)`: return finite, bounded physical parameters.
- `packParams(params)`: return sixteen normalized training values.
- `unpackParams(span<const float,16>)`: decode a network output.
- `reflectedEnergy(energy, material)`: apply four-band absorption.
- `sabineRt60(volume, surface, material)`: return four decay times.
- `resolveAcousticTargets(rays, ResolveConfig={})`: aggregate physical targets.
- `NacAcousticScene::build(triangles)`: BVH scene (Result); `layout()`,
  `gpuBytes()` and `writeGpu(bytes)` give its GPU upload.
- `traceAcousticRays(query, scene, output, TraceConfig={})`: fill
  caller-sized geometric samples and return Status. The overload taking a
  triangle span is the brute-force reference.

## Vulkan members {#vk-api}

`VkNacSession::create(context, config, options = {})` returns a Result. The session is movable
and non-copyable. Its recording methods return Status:

| Method | Inputs / result |
| --- | --- |
| upload(queue, pool, cpu) | Synchronous model initialization |
| recordInfer(cmd, queries, params, count) | Write physical parameters |
| recordTrain(cmd, queries, targets, count) | Train with physical targets |
| recordResolve(cmd, rays, params, count, raysPerQuery, config) | Resolve per-query paths |
| recordSimulate(cmd, queries, rays, count, raysPerQuery, simulator, seed) | Analytical two-room sampler (door, rooms) |
| recordSimulate(cmd, queries, rays, count, raysPerQuery, doorOpen, seed) | Same, default rooms |
| recordTrace(cmd, queries, scene, rays, count, layout, config) | Diffuse geometric sampler, BVH scene |
| recordTrace(cmd, queries, triangles, rays, count, triangleCount, config) | Same, brute force (≤ 65536 triangles) |
| recordEmaReadback(cmd) | Record one asynchronous staging copy |
| consumeEmaReadback(fence, cpu) | Import completed inference weights |
| beginFrame(slot) | Frame pacing when `maxFramesInFlight > 0` |

Buffer arguments use `cynnl::vk::BufferSlice`; `network()` returns the
underlying CyNNL VkNetwork. Read the [synchronization and lifetime rules](doc:vulkan)
before recording.

## Failure handling {#errors}

CyNNL Result exposes `ok()`, `status()`, and `value()`; Status exposes
`ok()`, `code` and `message`. Check them before using outputs. Invalid
batch sizes, dimensions, config or slices are rejected. Reader contention is
reported by bool; do not construct exception/error handling on its audio path.
