---
id: cpu
title: CPU worker session
description: Create, train, query and serialize a CyNNL-backed acoustic model.
section: Integration
parent: overview
order: 30
kind: guide
revision: 1
---

## Create and configure {#create}

Include `cynac/core/session.hpp`. `CpuNacSession::create(config)` returns
`cynnl::Result<CpuNacSession>`. Check `ok()` or its boolean conversion before
moving `value()`; `status()` explains a failure.

Defaults are Lite, 128 audio sources, 256 training pairs, 65,536 inference pairs,
learning rate 0.003, enabled EMA with decay 0.98 and seed 42. Bounds must have
positive finite extents. Batch sizes must be nonzero; learning rate is in (0,1]
and EMA decay in [0,1).

## Train and infer {#train}


```cpp
#include <cynac/core/session.hpp>
#include <cynac/core/simulator.hpp>
#include <iostream>

int main() {
    cynac::NacConfig config;
    config.preset = cynac::NacPreset::Lite;
    auto created = cynac::CpuNacSession::create(config);
    if (!created) {
        std::cerr << created.status().message;
        return 1;
    }
    auto session = std::move(created.value());
    std::array<cynac::NacQuery, 1> queries{{{{-4,2,1.5f},{4,2,1.5f}}}};
    cynac::MultiRoomSimulator scene;
    scene.doorOpen = 1;
    std::array<cynac::NacAcousticParams, 1> targets{scene.evaluate(queries[0])};
    for (int step = 0; step < 200; ++step) {
        auto loss = session.train(queries, targets);
        if (!loss) return 1;
    }
    std::array<cynac::NacAcousticParams, 1> output;
    if (!session.infer(queries, output)) return 1;
    std::cout << output[0].rt60[2] << '\n';
}
```


This example uses analytical targets; a real engine can [resolve its own
rays](doc:targets#resolve). Training delegates encoding, MLP, Adam and EMA to
CyNNL. A newly created network is not an acoustic estimate until trained or
loaded.

`train(queries, targets)` requires equally sized spans within
`maxTrainBatchSize` and returns a finite loss on successful normal operation.
`infer(queries, output)` requires equally sized spans within
`maxInferBatchSize`. Empty batches are valid no-ops.

Positions outside the AABB are moved to its nearest side, by `infer` as by `train`:
select bounds covering your actual scene. `infer(queries, output, outside)` also
fills one byte per query, 1 when the source or the listener was outside. The answer
is then that of the side, not of the place: fade to a neutral acoustics of your own,
or use another session. `outOfBounds(query, bounds)` gives the same report without a
session, before `train`, `publish` or a GPU batch.

These methods are worker-thread APIs: do not call them inside the audio callback.

### Train and answer at the same time {#concurrent}

One thread may train a session while another one asks it. Each side has its own calls:

| Side | Calls |
| --- | --- |
| Training | `train`, `save`, `network()`, `syncInference`, and the [EMA readback](doc:vulkan#ema) into this session |
| Inference | `infer`, `publish` |

Inference reads its own copy of the weights, replaced at the end of each training
step. A batch is answered with the weights of a single step, the newest one when
the batch starts, and neither side waits for the other. The session holds three
copies of the inference weights for this (841 KiB each for Desktop, 12 KiB for
Lite). Two threads must not use the same side at once, and both must have stopped
before the session is moved or destroyed.

If you change the weights yourself through `network()`, call `syncInference()`
afterwards: `infer()` keeps the previous ones until then.

## Save and load {#files}

`session.save(path)` writes a `.cynac` file containing the acoustic
configuration and CyNNL model, including optimizer state. Check its Status.
`CpuNacSession::load(path)` returns a new Result and validates file size,
format/version, checksum and model/configuration compatibility.
`CpuNacSession::loadFromMemory(bytes)` does the same with the bytes of a whole
file, for instance one kept in a game archive; it does not keep them.

A load needs temporary storage for the embedded CyNNL payload. Do file I/O on
a control/worker thread. Maintain your own application versioning for scene
geometry and training provenance; the model file is not a scene archive.

## Publish to the consumer {#publish}

`publish(queries, reader, generation)` infers and prepares a batch in source
order. It can fail when the reader's alternate slot is occupied. Retry later on
the worker, retaining the previous output in the consuming module. See the
[SPSC handoff contract](doc:realtime#handoff).
