---
id: examples
title: Examples and reference DSP
description: Run the parameter example, export demonstrations and inspect latency.
section: Integration
parent: overview
order: 60
kind: guide
revision: 1
---

## Produce parameters for another module {#parameters}

Build with `CYNAC_BUILD_EXAMPLES=ON` and run `cynac-parameters`. The example
creates a Lite model, trains on an analytical door query, then returns acoustic
parameters. Replace the final output step with a call to your own module.

Keep training and inference on a worker. Preallocate the audio output storage
and use the [reader](doc:realtime) when parameters cross into an audio callback.

## Benchmark and exports {#bench}


```sh
cynac-bench --dump-audio artifacts
cynac-bench --gpu
```


Run the actual executable from your build directory; `--gpu` requires a Vulkan
build. The CPU benchmark distinguishes prepared-parameter copy latency from
neural worker inference for 16, 64 and 128 pairs, with Lite and Desktop presets.
GPU timestamps measure 128, 1024 and 65,536 queries plus online training.

With the reference DSP enabled, export produces:

| File | Demonstration |
| --- | --- |
| door_closed.wav | Wall transmission between rooms with the door closed |
| door_open.wav | Portal transmission with the door open |
| concrete_room.wav | Longer concrete-room decay |
| carpet_room.wav | More absorbed carpet-room decay |
| acoustic_field.ppm | Red: 8 kHz transmission; green: 2 kHz RT60; blue: wet dB |

WAVs use analytical targets, not learned predictions. They isolate the acoustic
demonstration and do not establish neural model accuracy. A DSP-disabled build
exports the PPM field only.

## Optional reference DSP {#dsp}

When `CYNAC_ENABLE_DSP=ON`, include `cynac/core/dsp.hpp`.
`ReferenceDsp(sampleRate)` allocates its delay storage at construction; valid
sample rates are 8000–192000 Hz. `setTarget(params)` selects sanitized
parameters with a 25 ms coefficient ramp.

`process(mono, stereo)` accepts exactly two output floats per mono sample.
It performs four-band occlusion, a light four-channel FDN in each band and
stereo panning guided by arrival direction. Processing does not resize its
buffers. Feedback states are flushed to zero below -300 dBFS, so a long
silence never leaves the network in slow subnormal floats, and the feedback gains
follow the smoothed RT60 every 32 samples. `writeWav(path, data, sampleRate,
channels)` writes little-endian PCM16 mono/stereo on a worker.

The module is a reference implementation. Your application can use the acoustic
parameters with its existing filters, reverb, spatializer or middleware instead.
