---
id: realtime
title: Audio parameter handoff
description: Use the bounded SPSC reader without allocating in your audio callback.
section: Integration
parent: cpu
order: 10
kind: guide
revision: 1
---

## Prepare on the worker {#handoff}


```cpp
cynac::LockFreeAcousticReader reader(128);
// Control thread: keep reader alive until both threads have stopped.
// Worker: queries has a stable source order; session is already trained/loaded.
auto status = session.publish(queries, reader, 42);
if (!status) {
    // Retry on a later worker update; retain the previous consumer parameters.
}
```


Construct the reader outside the audio thread. Its capacity is fixed and its
buffers are allocated at construction. `session.publish()` may allocate
because it performs neural inference; the audio thread never calls it.

## Read on the audio thread {#read}


```cpp
// Audio callback: output is preallocated and has exactly the published count.
uint64_t generation = 0;
if (reader.read(output, generation)) {
    // Apply this batch to your own module, using source order + generation.
}
// On false: output and generation were left untouched. Keep previous values.
```


With `read(output, generation)` the output span must contain exactly the
published number of sources. `read()` makes one attempt, claims a slot
atomically and copies a complete batch. It has no retry loop, mutex or
allocation. On contention or a size mismatch it returns false without modifying
the output or generation.

When the number of sources can change, size the output to `capacity()` and use
the counting overload:

```cpp
uint32_t count = 0;
if (reader.read(output, generation, count)) {
    // The first `count` entries are the new batch.
}
```

It accepts any output of at least the published count and reports that count,
even when the output is too short (it then returns false and copies nothing).

The reader supports **one producer and one consumer**. Do not destroy it while
either thread may use it. A producer can return false when the alternate slot
is held. The consumer may receive an older complete batch; generation associates
that batch with the source identities/positions known to your engine.

## Scope of the guarantee {#guarantee}

This is a prepared-parameter mailbox, not neural inference for new positions.
Worker inference (`infer()`/`publish()`) is allocation-free since CyNNL 0.3, but it
uses CyNNL's worker thread pool: keep it off the audio thread. It may run while
another worker [trains the session](doc:cpu#concurrent).

The copy has bounded work proportional to the source count, but an operating
system or processor can still interrupt the callback. Measure your own end-to-end
audio deadline. Continue ramping coefficients in the consuming DSP: stale
batches, source movement and newly trained weights may change parameters.
