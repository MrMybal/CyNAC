# CyNAC 0.1.0 — in development

[Français](VERSION.fr.md)

This source preview provides a C++20 acoustic-parameter library and an optional Vulkan 1.3+ adapter built on unmodified CyNNL 0.4. The documentation reader is CyDoc **0.2.0**, independently of the CyNAC version. No prebuilt CyNAC application download is provided.

## Changes since the first snapshot

Fixes from the audit of 2026-12-22. The numbers are those of the audit. The API only grows and `.cynac` files load as before, but **models learned from traced rays have to be learned again**: their targets were wrong.

- **B1 — A room rings as long as its walls let it.** The tracer stopped after `maxBounces` bounces, so RT60 was that of the cut: 0.05 s with the 4 default bounces and about 0.3 s with 16, whatever the material. `traceAcousticRays` and `VkNacSession::recordTrace` now continue the reverberation with Eyring's formula, from the mean absorption and mean free path measured on the paths. In a 10 × 8 × 4 m box, wood gives 1.04 / 1.32 / 1.61 / 2.04 s (Eyring: 1.04 / 1.33 / 1.61 / 2.03 s) instead of 0.37 / 0.38 / 0.39 / 0.33 s. The size of the output does not change: the tail uses slot 0 of the paths 1 and up, which used to stay empty.
- **B2 — The reverberant level has a reference, and is right.** `wetDb` is now relative to **the direct sound at 1 m**; the reference was not written anywhere and the traced level was 4π too low. It rises by 11 dB for every traced room, on the CPU and the GPU, and by 11 to 18 dB with B1. In a 10 × 8 × 4 m box it is within 0.5 dB of theory with 16 bounces, 1 dB with 4. **If your mix made up for the missing level, take that away.** The norm of `portalDir` goes down in reverberant places (0.96 to 0.70 in bare concrete), since early reflections have their real weight; its direction does not move. The two-room simulator does not change.
- **A3 — Tests against theory.** Rectangular rooms are compared with Sabine's formula on the CPU and the GPU, from the rays to the answers of a network trained on them.
- **A1 — Train and answer at the same time.** Inference has its own copy of the weights, replaced at the end of each training step: one thread may call `infer` or `publish` while another one calls `train`, `save` or `consumeEmaReadback`. No answer mixes two steps any more, and neither side waits for the other. A session takes three more copies of its inference weights (2.5 MiB for Desktop). **If you change the weights yourself through `network()`, call the new `syncInference()` afterwards**, otherwise inference keeps the previous ones.
- **A2 — Load a model from memory.** `CpuNacSession::loadFromMemory(bytes)` reads the bytes of a `.cynac` file, for a model kept in an archive. The format does not change.
- **B3 — Short and long RT60 are right.** `resolveAcousticTargets` and `recordResolve` gave 0.05 s for a decay of 0.08 to 0.16 s, and 5.85 s for 6 s. Perfect decays from 0.06 to 7.5 s are now within 1%, whatever the window. The bins of the histogram get wider with time, and **`maxDelayMs` no longer cuts anything**: what arrives later counts in `wetDb` and in RT60. With a window of 500 ms, bare concrete gave about 1 s instead of 2.3 to 8 s, and its level was up to 3.6 dB too low; the direct sound of a source farther than 171 m was lost and is heard now.
- **B4 — Positions outside the learned bounds are reported.** They still get the answer of the nearest side, but `infer(queries, output, outside)` tells which ones, and `outOfBounds(query, bounds)` (`nacOutOfBounds` in Slang) can be asked anywhere. The 64 bytes of `NacAcousticParams` do not change.

## Available

- Four-band transmission, RT60 and wet energy, apparent arrival direction and early delay.
- CPU/Vulkan training through CyNNL Adam and EMA, fused GPU queries and EMA readback.
- A zero-allocation SPSC reader for worker-prepared parameters and `.cynac` model files.
- Acoustic target aggregation, analytical two-room door simulator (configurable door and rooms), BVH triangle tracer on CPU and GPU, and optional DSP/exports.
- An installable CMake package (`find_package(CyNAC)`) when built against an installed CyNNL.
- Headless CPU targets, numerical GPU tests, benchmark and English/French offline manual.

## Known limitations

- Worker inference is allocation-free (CyNNL 0.3 `CpuInferWorkspace`) but uses CyNNL's worker thread pool. The audio reader reads prepared parameters; it does not evaluate arbitrary new positions from a weight snapshot.
- The first `VkNacSession::create` on a device can spend minutes compiling CyNNL pipelines in the driver; later runs use the driver cache. Pass an `ExternalVkContext::pipelineCache` to keep that cost out of your startup.
- The tracer is diffuse geometric acoustics without a general wave/portal diffraction solver. The two-room scene is an analytical approximation.
- EMA does not replace coefficient smoothing in the consuming DSP module.
- GPU neural results use FP16 rounding and numerical tolerances. The API does not promise bitwise CPU/GPU equality or a deadline on every processor.
- Native ARM64 and Lavapipe compatibility still require target validation.

The [manual](Documentation/Documentation.html#/en/limits) describes these contracts. Use the [issue tracker](https://github.com/MrMybal/CyNAC/issues) for confirmed defects; there is no separate published issue-by-issue bug list for this preview.
