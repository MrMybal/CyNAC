---
id: vulkan
title: Vulkan session
description: Record GPU queries, training and asynchronous EMA readback on your device.
section: Integration
parent: overview
order: 40
kind: guide
revision: 1
---

## Device and lifetime {#lifetime}

Include `cynac/vk/session.hpp` and link `cynac::vk`. Create a
`cynnl::vk::VkContext` from your Vulkan 1.3+ instance, physical device, device
and compute queue family, then create `VkNacSession` with that context.

CyNAC never creates or destroys your device or queue. Keep the context and device
alive longer than the session, and complete every referencing submission before
destruction. Use one recording thread per session and serialize its submissions:
inference and training share scratch buffers.

Follow CyNNL's enabled-feature/extension requirements. Its capability discovery
queries physical support; it cannot recover which features you enabled when
creating the device. CyNAC selects CyNNL's portable GPU FP16 backend and enables
fused encoding+MLP inference with separate maximum infer/train batch sizes.

## Record work {#record}

1. Initialize GPU weights with `upload(queue, commandPool, cpuSession)`.
   This transfer is synchronous and belongs on a worker.
2. Provide buffer slices containing packed `NacQuery` entries.
3. For learning, record `recordSimulate()` or `recordTrace()`, then
   `recordResolve()` and `recordTrain()`.
4. Record `recordInfer()` to write physical `NacAcousticParams` entries.
5. Submit and synchronize through your engine. Check every returned Status.

The context, bounds, preset and training/EMA configuration must agree with the
CPU model you upload. A session must not be used concurrently by multiple
recording threads.

## Buffer ABI {#buffers}

| Entry | Bytes | Contents |
| --- | ---: | --- |
| NacQuery | 24 | Source XYZ, listener XYZ |
| NacAcousticParams | 64 | Physical 16-float output, not packed neural values |
| NacRaySample | 36 | Energy×4, arrival XYZ, delay float, direct uint32 |
| NacTriangle | 68 | Three XYZ vertices, absorption×4, transmission×4 |

Slices require storage-buffer usage, sufficient range and the device's storage
offset alignment. Pass non-overlapping input/output regions. Transfer readback
also needs the appropriate transfer usage. Acoustic passes insert internal
compute dependencies. External host/transfer/graphics writes, cross-queue
ownership and CPU output visibility remain your synchronization responsibility.

`recordResolve()` accepts consecutive rays per query. For `recordTrace()`,
the number of output samples per query is `paths*(maxBounces+1)`.
Pass that value as `raysPerQuery` when resolving geometric paths.

## Transfer EMA to the CPU worker {#ema}

Record `recordEmaReadback(cmd)` after training. It copies FP32 MLP/encoding EMA
weights through CyNNL v0.2's read-only BufferSlice accessors into one staging slot.
It does not submit or wait. Submit the command buffer with a caller-owned fence.

Once **that submission's fence** signals, call
`consumeEmaReadback(fence, cpuSession)` on a worker. An unsignaled fence returns
an error immediately. Do not reset the fence before consumption. The CPU session
can then infer and [publish acoustic parameters](doc:realtime#handoff).

Only inference weights are imported. CPU master weights and optimizer history
are not synchronized for continuing CPU training. Do not mistake this operation
for a complete training-state transfer.

## Recycle descriptors {#descriptors}

The acoustic descriptor pool supports 4096 pass recordings. Call
`recycleDescriptors(signaledFence)` only after **all** command buffers using
those descriptor sets have completed. Follow CyNNL's own descriptor lifetime
requirements too. A signaled unrelated fence does not establish completion.
