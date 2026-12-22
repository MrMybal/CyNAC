---
id: targets
title: Rays, materials and targets
description: Produce physical training targets from analytical or geometric acoustic paths.
section: Integration
parent: overview
order: 50
kind: guide
revision: 1
---

## Ray sample contract {#rays}

Include `cynac/core/resolve.hpp`. Each `NacRaySample` contains four energy
contributions including their Monte Carlo weight, world-space arrival direction,
delay in milliseconds and a `uint32_t direct` flag. Nonzero direct denotes a
ballistic/portal transmission contribution; zero denotes reflected impulse energy.
Do not pass unweighted identical rays and expect a sample-count-independent sum.
Energies are relative to the direct sound at 1 m
([reference level](doc:parameters#reference)): N paths leaving a source share 4π.

## Resolve targets {#resolve}

`resolveAcousticTargets(rays, config)` sums direct transmission and reflected
wet energy. It builds a fixed 128-bin histogram, integrates a Schroeder EDC and
fits its -5 to -35 dB region for each RT60 band. The bins get wider with time, so
that the shortest decays have several points too. When fewer than three points are
in that region, RT60 comes from the mean delay of the reflections, 13.8 times
smaller in a decay. No reflection at all gives 0.05 seconds.

`maxDelayMs` is the length of the histogram, 4000 ms by default. It cuts nothing:
sound that arrives later counts in the wet energy, and its mean delay continues the
curve. If your own rays stop with the window while the room still rings, the
missing end is estimated to fit RT60, but not added to `wetDb`. Reflections after
16 seconds are ignored.

Per-ray energy is capped at 100. Invalid delays
are skipped, negative/non-finite energy is removed and final outputs are bounded.
This is finite-value filtering and contribution clamping, not a statistical
outlier detector. Sparse paths and truncated multi-slope decays affect RT60.

All direct energy and reflected energy arriving within 80 ms contribute to arrival
direction. Only reflected energy within that window contributes to early delay.

## Materials and geometry {#geometry}

`NacMaterialAbsorption` supplies concrete, wood, carpet and glass examples.
`reflectedEnergy()` applies four-band absorption; `sabineRt60()` estimates a
room's decay from volume, surface area and material.

Include `cynac/core/trace.hpp` for `NacTriangle` and `traceAcousticRays()`.
Triangles are double-sided, in metres, with per-band absorption and transmission.
Keep absorption + transmission ≤1. The tracer uses diffuse bounces and shadow
connections to the listener.

Build a `NacAcousticScene` once from your triangles (on a worker: it allocates).
`NacAcousticScene::build()` sorts them into a binned-SAH BVH, so each ray costs
O(log triangles) instead of O(triangles); non-finite vertices are rejected. Pass
the scene to `traceAcousticRays(query, scene, output, config)`. The overload
taking a raw triangle span is a brute-force reference for small scenes; both give
the same rays.

`TraceConfig` defaults to 256 paths, four bounces and seed 42. Each path's
random stream is derived from the seed through a PCG hash. Allocate
`paths*(maxBounces+1)` output samples per pair. Slot zero of path zero carries
direct energy; slot bounce+1 carries its reflected connection. Slot zero of the
other paths carries the [reverberation tail](doc:targets#tail). The reference
limits are 2048 paths and 16 bounces, and direct visibility traverses at most
64 surfaces. See the [GPU buffer contract](doc:vulkan#buffers).

### After the last bounce {#tail}

A reflective room rings for hundreds of bounces, far more than are traced. The
tracer computes the rest: it measures the mean absorption and the mean free path
on its own paths, and continues the decay with **Eyring's formula**. An opening to
the outside counts as a fully absorbing wall. The energy goes to slot zero of paths
1, 2…, as reflected samples spread down to -60 dB; the field is diffuse by then, so
these samples have no arrival direction. At least two paths and one bounce are
needed, and nothing is added when every path left the scene.

The result follows the walls, not `maxBounces`: in a 10 × 8 × 4 m box, RT60 stays
within 2% of Eyring for concrete and wood, with 4 or 16 bounces.
More bounces describe the first reflections better, and matter when absorption is
very uneven or when rooms are coupled: the formula assumes a single well-mixed space.

## Analytical two-room scene {#simulator}

`MultiRoomSimulator` models two rooms split by the plane x=0: `left` (x<0,
concrete by default) and `right` (x≥0, carpet). Each `NacRoom` has a volume,
a surface and a material, giving its Sabine RT60 (`leftRt60()`, `rightRt60()`).
The door centre defaults to (0,0,1.5). Set `doorOpen` from 0 to 1. The GPU
sampler reads the same door position and rooms.
`sample(query, rays, seed)` writes into supplied storage; `evaluate()`
allocates ray storage and resolves parameters.

This simulator uses Sabine decay, a frequency-dependent wall and an analytical
portal trajectory. It is an acoustic demonstration, not a wave ground truth.
Its reverberant energy is a constant of the demonstration, not computed from the
rooms: only the tracer follows the [reference level](doc:parameters#reference).
CPU and GPU samplers use different deterministic PRNGs. Applications may replace
both samplers with engine-native rays while retaining the resolver and learner.
