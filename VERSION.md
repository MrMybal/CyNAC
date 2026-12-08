# CyNAC 0.1.0 — in development

[Français](VERSION.fr.md)

This source preview provides a C++20 acoustic-parameter library and an optional Vulkan 1.3+ adapter built on unmodified CyNNL 0.4. The documentation reader is CyDoc **0.2.0**, independently of the CyNAC version. No prebuilt CyNAC application download is provided.

## Available

- Four-band transmission, RT60 and wet energy, apparent arrival direction and early delay.
- CPU/Vulkan training through CyNNL Adam and EMA, fused GPU queries and EMA readback.
- A zero-allocation SPSC reader for worker-prepared parameters and `.cynac` model files.
- Acoustic target aggregation, analytical two-room door simulator (configurable door and rooms), BVH triangle tracer on CPU and GPU, and optional DSP/exports.
- An installable CMake package (`find_package(CyNAC)`) when built against an installed CyNNL.
- Headless CPU targets, numerical GPU tests, benchmark and English/French offline manual.

## Known limitations

- Worker inference is allocation-free (CyNNL 0.3 `CpuInferWorkspace`) but uses CyNNL's worker thread pool and reads weights that training mutates. The audio reader reads prepared parameters; it does not evaluate arbitrary new positions from a weight snapshot.
- The first `VkNacSession::create` on a device can spend minutes compiling CyNNL pipelines in the driver; later runs use the driver cache. Pass an `ExternalVkContext::pipelineCache` to keep that cost out of your startup.
- The tracer is diffuse geometric acoustics without a general wave/portal diffraction solver. The two-room scene is an analytical approximation.
- EMA does not replace coefficient smoothing in the consuming DSP module.
- GPU neural results use FP16 rounding and numerical tolerances. The API does not promise bitwise CPU/GPU equality or a deadline on every processor.
- Native ARM64 and Lavapipe compatibility still require target validation.

The [manual](Documentation/Documentation.html#/en/limits) describes these contracts. Use the [issue tracker](https://github.com/MrMybal/CyNAC/issues) for confirmed defects; there is no separate published issue-by-issue bug list for this preview.
