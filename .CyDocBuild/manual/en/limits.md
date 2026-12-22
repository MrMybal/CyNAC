---
id: limits
title: Limits and troubleshooting
description: Choose an appropriate workload and diagnose integration failures.
section: Integration
parent: overview
order: 80
kind: guide
revision: 1
---

## Real-time neural inference {#audio}

The prepared-parameter reader is allocation-free. Since CyNNL 0.3,
`CpuNacSession::infer()` and `publish()` are allocation-free too: they run through a
`cynnl::CpuInferWorkspace` reserved by `create()`/`load()`. They are still worker
calls: CyNNL spreads batches over its worker thread pool (blocking hand-off).
Neural queries for new positions on the audio thread therefore remain unsupported;
publish prepared parameters instead. Another thread may
[train the session meanwhile](doc:cpu#concurrent).

## Acoustic accuracy {#accuracy}

The model only approximates its training data. The reference scenes are diffuse
geometric/analytical acoustics, not wave solvers. There is no general portal graph
or wave diffraction algorithm. The directed network does not exactly enforce
Helmholtz energy reciprocity. RT60 fitting is sensitive to sample density
and to rays that stop before the sound has died.

The tests compare the tracer with room acoustics: in five rectangular rooms, from
50 to 6,000 m³, with even walls or a carpet on the floor, RT60 is within 6% of Sabine
or Eyring and `wetDb` within 0.6 dB of the diffuse field, with 64 paths averaged over
time as with 2048. A network trained on these rays stays within 4% and 0.5 dB on
average for new positions. Coupled rooms and very uneven absorption are not covered by
these formulas, nor by these tests.

EMA smooths weights, not the entire audio graph. Ramp your module's coefficients,
especially across source movement, skipped updates and door changes.

## Performance and platforms {#performance}

Lite is smaller than Desktop, which has two trainable hash grids and a larger
MLP. The benchmark reports neural worker time separately from parameter-copy
time. These are measurements on the current system, not hard real-time
guarantees. Large heatmaps may need to be spread over frames.

The code uses C++20 and optional Vulkan 1.3+. Windows x64 CPU, NVIDIA and AMD
paths have local runtime coverage; native ARM64 and Lavapipe still need target
validation. GPU FP16 results use tolerances rather than bitwise CPU parity.

## Diagnose common failures {#troubleshooting}

| Symptom | Action |
| --- | --- |
| CyNNL not found | Place the 0.4 checkout next to CyNAC or set CYNNL_DIR |
| Missing shader compiler | Set CYNNL_SLANGC_PATH or use CyNNL's official fetch |
| Invalid configuration/batch | Check finite bounds, positive capacities and matching spans |
| Reader returns false | Keep the prior batch; check count (or use the counting `read`), capacity and SPSC ownership |
| Readback not ready | Poll the matching submitted fence on a worker; do not block audio |
| Descriptor arena exhausted | Set `maxFramesInFlight` and call `beginFrame(slot)` once the slot's frame has completed |
| Unexpected acoustics | Check units, AABB ([`outOfBounds`](doc:cpu#train)), training coverage, ray weights and missing late rays |
| Reverb clicks | Smooth consuming DSP coefficients and avoid invoking worker APIs in audio |

The [public API](doc:reference) and [Vulkan contract](doc:vulkan) define ownership
and synchronization. Report reproducible defects through the project's issue
tracker, distinguishing model quality, supported contracts and platform limitations.
