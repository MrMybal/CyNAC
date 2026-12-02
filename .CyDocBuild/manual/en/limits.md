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

The prepared-parameter reader is allocation-free. CPU neural inference is not,
because the supplied CyNNL API creates temporary vectors in MLP and composite
encoding calls. Do not warm the session and assume those allocations disappear.
A caller-owned inference workspace in CyNNL is needed for the requested
audio-thread neural query. CyNAC does not duplicate its MLP to bypass this limit.

## Acoustic accuracy {#accuracy}

The model only approximates its training data. The reference scenes are diffuse
geometric/analytical acoustics, not wave solvers. There is no general portal graph
or wave diffraction algorithm. The directed network does not exactly enforce
Helmholtz energy reciprocity. RT60 fitting is sensitive to sample density,
histogram resolution and truncated decay windows.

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
| CyNNL not found | Place the v0.2 checkout next to CyNAC or set CYNNL_DIR |
| Missing shader compiler | Set CYNNL_SLANGC_PATH or use CyNNL's official fetch |
| Invalid configuration/batch | Check finite bounds, positive capacities and matching spans |
| Reader returns false | Keep the prior batch; check count, capacity and SPSC ownership |
| Readback not ready | Poll the matching submitted fence on a worker; do not block audio |
| Descriptor pool exhausted | Wait for all referencing GPU work, then recycle descriptors |
| Unexpected acoustics | Check units, AABB, training coverage, ray weights and EDC window |
| Reverb clicks | Smooth consuming DSP coefficients and avoid invoking worker APIs in audio |

The [public API](doc:reference) and [Vulkan contract](doc:vulkan) define ownership
and synchronization. Report reproducible defects through the project's issue
tracker, distinguishing model quality, supported contracts and platform limitations.
