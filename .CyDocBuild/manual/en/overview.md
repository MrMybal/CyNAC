---
id: overview
title: CyNAC — acoustic parameters
description: Learn an acoustic field and provide parameters to your own engine.
section: Integration
order: 0
kind: guide
revision: 1
---

## Start here {#start}

CyNAC 0.1.0 is a C++20 acoustic-parameter library built on unmodified CyNNL 0.4.
It is intended for engine and audio developers who already own their DSP graph.
A model maps a source/listener pair to four-band transmission, RT60 and wet energy,
plus apparent arrival direction and early delay.

1. [Build the CPU library](doc:build#cpu-build).
2. Read the [parameter units](doc:parameters#layout).
3. [Train or load a model on a worker](doc:cpu#train).
4. [Publish a batch to the audio reader](doc:realtime#handoff), or query with the
   [Vulkan session](doc:vulkan#record).
5. Connect the returned values to your own module and smooth its coefficients.

## Data flow {#flow}


```diagram
{"type":"flow","title":"Acoustic parameter flow","description":"The worker learns from ray samples and publishes acoustic parameters for the consuming module.","nodes":[{"id":"rays","label":"Acoustic ray samples","x":0,"y":0},{"id":"network","label":"CyNNL training + EMA","x":250,"y":0},{"id":"params","label":"16 acoustic parameters","x":500,"y":0},{"id":"dsp","label":"Your DSP module","x":750,"y":0}],"edges":[{"from":"rays","to":"network"},{"from":"network","to":"params"},{"from":"params","to":"dsp"}]}
```


The CPU target contains no Vulkan types. The optional Vulkan target records work
in your command buffers and never owns your device or queue. The reference DSP
is optional; the main product is the [parameter API](doc:reference).

## Thread contract {#threads}

Neural inference, training, model I/O and GPU readback run on workers. One worker
may [train a session while another one asks it](doc:cpu#concurrent). The lock-free
audio reader only copies a prepared parameter batch; it does not infer a new
position. See [audio handoff](doc:realtime) and [limitations](doc:limits).

The exported manual uses CyDoc reader 0.2.0 and opens directly from local files.
Keep its complete directory together. English and French use the same topic and
section addresses.
