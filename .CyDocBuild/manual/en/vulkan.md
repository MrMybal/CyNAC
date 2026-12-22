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

Enable what `cynnl::vk::queryDeviceRequirements()` reports when you create the
device, and pass the feature chain and extension names you really enabled to
`ExternalVkContext::enabledFeatureChain` / `enabledExtensionNames`: CyNNL then
disables the backends you did not enable. `VK_KHR_push_descriptor` removes all
descriptor management. CyNAC selects CyNNL's portable GPU FP16 backend and enables
fused encoding+MLP inference with separate maximum infer/train batch sizes.

## Record work {#record}

1. Initialize GPU weights with `upload(queue, commandPool, cpuSession)`.
   This transfer is synchronous and belongs on a worker.
2. Provide buffer slices containing packed `NacQuery` entries.
3. For learning, record `recordSimulate()` or `recordTrace()`, then
   `recordResolve()` and `recordTrain()`.
4. Record `recordInfer()` to write physical `NacAcousticParams` entries.
5. Submit and synchronize through your engine. Check every returned Status:
   an invalid call records nothing.

Every record call starts with an entry barrier from all prior writes, as in CyNNL
0.3 and 0.4, so consecutive CyNAC/CyNNL calls need no barrier between them. Add your own
barrier before a later pass of yours (transfer, host readback, graphics) reads
the outputs.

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
| NacBvhNode | 32 | Min XYZ, first/left uint32, max XYZ, triangle count uint32 |

Slices require storage-buffer usage, sufficient range and the device's storage
offset alignment. Pass non-overlapping input/output regions. Transfer readback
also needs the appropriate transfer usage. Acoustic passes insert internal
compute dependencies. External host/transfer/graphics writes, cross-queue
ownership and CPU output visibility remain your synchronization responsibility.

`recordResolve()` accepts consecutive rays per query; it runs one 64-thread
workgroup per query and keeps the CPU summation order. For `recordTrace()`,
the number of output samples per query is `paths*(maxBounces+1)`.
Pass that value as `raysPerQuery` when resolving geometric paths. A second pass,
recorded by the same call, writes the
[reverberation tail](doc:targets#tail) of the CPU tracer.

For a BVH scene, upload `NacAcousticScene::writeGpu()` (triangles in BVH order,
then the nodes) into one storage buffer and pass `scene.layout()` to
`recordTrace()`. The GPU traversal is the CPU one: results match
`traceAcousticRays(query, scene, ...)` within float tolerance. The overload
taking a triangle count runs the brute-force loop and is limited to 65536
triangles, since one long dispatch can trigger a driver timeout (TDR).

## Transfer EMA to the CPU worker {#ema}

Record `recordEmaReadback(cmd)` after training. It records CyNNL's
`recordWeightsReadback` (EMA weights, or master weights when EMA is disabled) into
one staging slot, followed by a barrier to the host. It does not submit or wait. Submit the command buffer with a caller-owned fence.

Once **that submission's fence** signals, call
`consumeEmaReadback(fence, cpuSession)` on a worker. An unsignaled fence returns
`StatusCode::OutOfRange` immediately; a lost device returns
`StatusCode::DeviceError`. Do not reset the fence before consumption. The CPU session
can then infer and [publish acoustic parameters](doc:realtime#handoff). The call
belongs to the [training side](doc:cpu#concurrent) of that session: another worker
may keep inferring, and gets the new weights with its next batch.

Only inference weights are imported. CPU master weights and optimizer history
are not synchronized for continuing CPU training. Do not mistake this operation
for a complete training-state transfer.

## Frames in flight {#descriptors}

With `VK_KHR_push_descriptor` enabled, nothing needs recycling. Otherwise CyNAC and
CyNNL use per-frame descriptor arenas. Pass
`VkNacSessionOptions{.maxFramesInFlight = N}` to `create()` and call
`beginFrame(slot)` once per frame, after the frame that last used `slot` has
completed. With the default `0`, sets are recycled implicitly: safe only while
fewer than about 12,000 acoustic passes are in flight.
