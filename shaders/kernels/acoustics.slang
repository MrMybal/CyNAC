// SPDX-License-Identifier: MIT
import cynac;
// cynnlLinearGroupIndex/cynnlLinearThreadIndex: dispatches are folded by ComputeKernel::dispatchLinear.
import cynnl_common;
[[vk::binding(0, 0)]] ByteAddressBuffer inputData;
[[vk::binding(1, 0)]] RWByteAddressBuffer outputData;
[[vk::binding(2, 0)]] ByteAddressBuffer sceneData;
struct Push {
    uint count;
    uint raysPerQuery;
    float maxDelayMs;
    float energyCeiling;
    float4 minBounds;
    float4 maxBounds;
    float doorOpen;
    uint seed;
    uint triangleCount;
    uint maxBounces;
    float3 doorCenter; // SimulateMultiRoom
    uint nodeCount;    // TraceAcousticRays: 0 = brute force, else BVH nodes after the triangles
    float4 leftRt;     // SimulateMultiRoom: RT60 of the x < 0 room
    float4 rightRt;    // SimulateMultiRoom: RT60 of the x >= 0 room
};
[[vk::push_constant]] ConstantBuffer<Push> pc;
float loadFloat(uint index) {
    return asfloat(inputData.Load(index * 4));
}
void storeFloat(uint index, float x) {
    outputData.Store(index * 4, asuint(x));
}
[numthreads(64, 1, 1)] void PrepareAcousticQueries(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, tid, 64);
    if (i >= pc.count)
        return;
    float3 s = float3(loadFloat(i * 6), loadFloat(i * 6 + 1), loadFloat(i * 6 + 2));
    float3 l = float3(loadFloat(i * 6 + 3), loadFloat(i * 6 + 4), loadFloat(i * 6 + 5));
    float3 ext = pc.maxBounds.xyz - pc.minBounds.xyz;
    float3 a = saturate((s - pc.minBounds.xyz) / ext), b = saturate((l - pc.minBounds.xyz) / ext),
           d = nacNormalize(l - s);
    for (uint k = 0; k < 3; ++k) {
        storeFloat(i * 10 + k, nacBound(a[k], 0, 1));
        storeFloat(i * 10 + 3 + k, nacBound(b[k], 0, 1));
        storeFloat(i * 10 + 7 + k, d[k]);
    }
    storeFloat(i * 10 + 6, nacBound(length(l - s) / length(ext), 0, 1));
}
[numthreads(64, 1, 1)]
void PackAcousticParams(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, tid, 64);
    if (i >= pc.count)
        return;
    float3 d = float3(loadFloat(i * 16 + 12), loadFloat(i * 16 + 13), loadFloat(i * 16 + 14));
    d = float3(nacFinite(d.x), nacFinite(d.y), nacFinite(d.z));
    float norm = length(d);
    if (!isfinite(norm))
        d = 0;
    else if (norm > 1)
        d /= norm;
    for (uint k = 0; k < 16; ++k)
        storeFloat(i * 16 + k, nacPack(k >= 12 && k < 15 ? d[k - 12] : loadFloat(i * 16 + k), k));
}
[numthreads(64, 1, 1)] void UnpackAcousticParams(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(gid, tid, 64);
    if (i >= pc.count)
        return;
    float3 d = 0;
    for (uint k = 0; k < 16; ++k) {
        float x = nacUnpack(loadFloat(i * 16 + k), k);
        if (k >= 12 && k < 15)
            d[k - 12] = x;
        else
            storeFloat(i * 16 + k, x);
    }
    float n = length(d);
    if (n > 1)
        d /= n;
    for (uint k = 0; k < 3; ++k)
        storeFloat(i * 16 + 12 + k, d[k]);
}
// Decay curve of resolveAcousticTargets (src/core/acoustics.cpp), same operations in the same order.
static const int kEdcBins = 128, kEdcExtended = 512;
static const float kLongestDelayMs = 16000, kDecay60 = 13.81551056, kLongestRt60 = 8;
float edcEdge(int i, float window) {
    return window * float(i * i) * (1.0 / float(kEdcBins * kEdcBins));
}
int edcBin(float delay, float window) {
    int i = min(int(sqrt(delay / window) * float(kEdcBins)), kEdcBins - 1);
    if (delay < edcEdge(i, window))
        --i;
    else if (i < kEdcBins - 1 && delay >= edcEdge(i + 1, window))
        ++i;
    return i;
}
float cutDecayRate(float mean, float span) {
    float low = min(kDecay60 / (kLongestRt60 * 1000) * span, 32.0), high = 32;
    if (mean * high <= span)
        return 1 / max(mean, 1e-3);
    for (int k = 0; k < 24; ++k) {
        float x = .5 * (low + high);
        if (1 / x - 1 / (exp(x) - 1) > mean / span)
            low = x;
        else
            high = x;
    }
    return high / span;
}
struct EdcLine {
    float sum, sx, sy, sxx, sxy;
    int points;
    [mutating] void add(int i, float window, float db) {
        if (db > -5 || db < -35)
            return;
        float t = edcEdge(i, window) * .001, w = float(2 * i + 1);
        sum += w;
        sx += w * t;
        sy += w * db;
        sxx += w * t * t;
        sxy += w * t * db;
        ++points;
    }
};
// One 64-thread workgroup per query. Rays are staged 64 at a time in groupshared memory; each
// histogram bin and each scalar sum has a single owner thread that adds the staged rays in ray
// order, so every sum keeps the CPU summation order (resolveAcousticTargets parity).
groupshared float4 tileEnergy[64];
groupshared float4 tileDirection[64]; // xyz: normalized arrival direction, w: delay (ms)
groupshared float tileWeight[64];
groupshared uint tileInfo[64]; // bit 0: valid, bit 1: direct, bit 2: after the window, bits 8+: histogram bin
groupshared float4 sharedHistogram[128];
// transmission[4], wet[4], direction[3], directWeight, earlySum, earlyWeight, moment[4], late[4], lateMoment[4],
// first reflection
groupshared float sharedSums[27];
[numthreads(64, 1, 1)] void ResolveAcousticTargets(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint q = cynnlLinearGroupIndex(gid);
    if (q >= pc.count) // uniform across the workgroup
        return;
    uint lane = tid.x;
    float4 low = 0, high = 0; // bins lane and lane + 64
    float sum = lane == 26 ? kLongestDelayMs : 0; // lane < 27: sharedSums[lane]
    for (uint start = 0; start < pc.raysPerQuery; start += 64) {
        uint r = start + lane, info = 0;
        float4 energy = 0, direction = 0;
        float weight = 0;
        if (r < pc.raysPerQuery) {
            uint base = (q * pc.raysPerQuery + r) * 9;
            float delay = loadFloat(base + 7);
            uint direct = inputData.Load((base + 8) * 4);
            if (isfinite(delay) && delay >= 0 && (direct != 0 || delay <= kLongestDelayMs)) {
                bool isLate = delay > pc.maxDelayMs;
                uint bin = isLate ? 255u : uint(edcBin(delay, pc.maxDelayMs)); // 255: no owner
                for (uint b = 0; b < 4; ++b) {
                    energy[b] = nacBound(loadFloat(base + b), 0, pc.energyCeiling);
                    weight += energy[b];
                }
                direction =
                    float4(nacNormalize(float3(loadFloat(base + 4), loadFloat(base + 5), loadFloat(base + 6))), delay);
                info = 1u | (direct != 0 ? 2u : 0u) | (isLate ? 4u : 0u) | (bin << 8);
            }
        }
        GroupMemoryBarrierWithGroupSync(); // the previous tile has been consumed
        tileEnergy[lane] = energy;
        tileDirection[lane] = direction;
        tileWeight[lane] = weight;
        tileInfo[lane] = info;
        GroupMemoryBarrierWithGroupSync();
        uint staged = min(64u, pc.raysPerQuery - start);
        for (uint k = 0; k < staged; ++k) {
            uint flags = tileInfo[k];
            if ((flags & 1u) == 0)
                continue;
            bool isDirect = (flags & 2u) != 0, isLate = (flags & 4u) != 0;
            uint bin = flags >> 8;
            if (!isDirect) {
                if (bin == lane)
                    low += tileEnergy[k];
                else if (bin == lane + 64)
                    high += tileEnergy[k];
            }
            if (lane < 27) {
                float delay = tileDirection[k].w, w = tileWeight[k];
                bool portal = isDirect || delay <= 80, early = !isDirect && delay <= 80;
                if (lane < 4) {
                    if (isDirect)
                        sum += tileEnergy[k][lane];
                } else if (lane < 8) {
                    if (!isDirect)
                        sum += tileEnergy[k][lane - 4];
                } else if (lane < 11) {
                    if (portal)
                        sum += tileDirection[k][lane - 8] * w;
                } else if (lane == 11) {
                    if (portal)
                        sum += w;
                } else if (lane == 12) {
                    if (early)
                        sum += w * delay;
                } else if (lane == 13) {
                    if (early)
                        sum += w;
                } else if (isDirect) {
                    continue;
                } else if (lane < 18) {
                    sum += tileEnergy[k][lane - 14] * delay;
                } else if (lane < 22) {
                    if (isLate)
                        sum += tileEnergy[k][lane - 18];
                } else if (lane < 26) {
                    if (isLate)
                        sum += tileEnergy[k][lane - 22] * (delay - pc.maxDelayMs);
                } else if (w > 0)
                    sum = min(sum, delay);
            }
        }
    }
    sharedHistogram[lane] = low;
    sharedHistogram[lane + 64] = high;
    if (lane < 27)
        sharedSums[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (lane < 4) {
        uint b = lane;
        float wet = sharedSums[4 + b], rt = .05;
        if (wet > 1e-8) {
            float window = pc.maxDelayMs, late = sharedSums[18 + b], first = sharedSums[26];
            float mean = max(sharedSums[14 + b] / wet - first, 0), span = window - first;
            float after = late, rate, afterRate;
            if (after > 0) {
                rate = 1 / max(mean, 1e-3);
                afterRate = after / max(sharedSums[22 + b], 1e-3 * after);
            } else {
                rate = afterRate = cutDecayRate(mean, max(span, 1e-3));
                float kept = min(exp(-rate * span), .5);
                after = wet * kept / (1 - kept);
            }
            float total = late > 0 ? wet : wet + after;
            EdcLine fit = {};
            float afterDb = 10 * log10(max(after, 1e-30) / total);
            for (int i = kEdcBins; i < kEdcExtended; ++i) {
                float db = afterDb - 4.34294482 * afterRate * (edcEdge(i, window) - window);
                if (db < -35)
                    break;
                fit.add(i, window, db);
            }
            float tail = after;
            for (int k = kEdcBins - 1; k >= 0; --k) {
                tail += sharedHistogram[k][b];
                fit.add(k, window, 10 * log10(max(tail, 1e-30) / total));
            }
            rt = kDecay60 / (rate * 1000);
            float den = fit.sum * fit.sxx - fit.sx * fit.sx;
            if (fit.points >= 3 && den > 1e-10) {
                float slope = (fit.sum * fit.sxy - fit.sx * fit.sy) / den;
                if (slope < -.001)
                    rt = -60 / slope;
            }
        }
        storeFloat(q * 16 + b, nacBound(sharedSums[b], 0, 1));
        storeFloat(q * 16 + b + 4, nacBound(rt, .05, 8, .05));
        storeFloat(q * 16 + b + 8, nacBound(10 * log10(max(wet, 1e-8)), -80, 20, -80));
    } else if (lane == 4) {
        float3 dir = float3(sharedSums[8], sharedSums[9], sharedSums[10]) / max(sharedSums[11], 1e-20);
        float n = length(dir);
        if (n > 1)
            dir /= n;
        for (uint b = 0; b < 3; ++b)
            storeFloat(q * 16 + 12 + b, nacFinite(dir[b]));
        float earlyWeight = sharedSums[13];
        storeFloat(q * 16 + 15, nacBound(earlyWeight > 0 ? sharedSums[12] / earlyWeight : 0, 0, 250));
    }
}
// PCG hash: decorrelates the per-path xorshift streams (same as src/core/trace.cpp).
uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
uint pathSeed(uint seed, uint stream) {
    uint s = pcgHash(seed ^ pcgHash(stream));
    return s != 0 ? s : 1u;
}
uint randomStep(inout uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
float randomUniform01(inout uint x) {
    return float(randomStep(x) >> 8) * (1.0 / 16777216.0);
}
[numthreads(64, 1, 1)] void SimulateMultiRoom(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint index = cynnlLinearThreadIndex(gid, tid, 64);
    if (index >= pc.count * pc.raysPerQuery)
        return;
    uint q = index / pc.raysPerQuery, r = index % pc.raysPerQuery, state = pathSeed(pc.seed, index);
    float3 s = float3(loadFloat(q * 6), loadFloat(q * 6 + 1), loadFloat(q * 6 + 2));
    float3 l = float3(loadFloat(q * 6 + 3), loadFloat(q * 6 + 4), loadFloat(q * 6 + 5));
    bool across = (s.x < 0) != (l.x < 0);
    float3 door = pc.doorCenter;
    float3 dir = nacNormalize((across ? door : s) - l);
    float path = across ? length(s - door) + length(l - door) : length(s - l);
    float4 rt = across ? .5 * (pc.leftRt + pc.rightRt) : (s.x < 0 ? pc.leftRt : pc.rightRt);
    float4 wall = float4(.16, .06, .015, .003);
    float4 trans = across ? lerp(wall, float4(.8), pc.doorOpen) : float4(1);
    uint directCount = max(1u, pc.raysPerQuery / 4);
    bool direct = r < directCount;
    float delay;
    float4 energy;
    if (direct) {
        energy = trans / float(directCount);
        delay = clamp(path / 343 * 1000, 0, 250);
    } else {
        uint reflected = pc.raysPerQuery - directCount;
        float t = (float(r - directCount) + randomUniform01(state)) / float(reflected) * 4;
        delay = t * 1000;
        dir = nacNormalize(float3(randomUniform01(state) * 2 - 1, randomUniform01(state) * 2 - 1,
                                  randomUniform01(state) * 2 - 1));
        float4 lambda = 13.81551056 / rt;
        float wet = (across ? .4 : (s.x < 0 ? .65 : .15)) * (across ? (.1 + .7 * pc.doorOpen) : 1);
        energy = wet * lambda * exp(-lambda * t) * 4 / float(reflected);
    }
    uint base = index * 9;
    for (uint b = 0; b < 4; ++b)
        storeFloat(base + b, energy[b]);
    for (uint b = 0; b < 3; ++b)
        storeFloat(base + 4 + b, dir[b]);
    storeFloat(base + 7, delay);
    outputData.Store((base + 8) * 4, direct ? 1u : 0u);
}
// Scene buffer: triangleCount triangles (17 words) then nodeCount BVH nodes (8 words), see
// NacAcousticScene::writeGpu. Traversal mirrors src/core/trace.cpp.
static const uint kStackSize = 64;
static const float kMiss = 1e30;
float3 sceneVertex(uint tri, uint vertex) {
    uint base = (tri * 17 + vertex * 3) * 4;
    return asfloat(sceneData.Load3(base));
}
struct Hit {
    float t;
    uint index;
    float3 normal;
};
struct BvhNode {
    float3 lo;
    uint leftOrFirst;
    float3 hi;
    uint count;
};
BvhNode loadNode(uint n) {
    uint base = pc.triangleCount * 68 + n * 32;
    BvhNode node;
    node.lo = asfloat(sceneData.Load3(base));
    node.leftOrFirst = sceneData.Load(base + 12);
    node.hi = asfloat(sceneData.Load3(base + 16));
    node.count = sceneData.Load(base + 28);
    return node;
}
void testTriangle(uint i, float3 origin, float3 direction, inout Hit hit) {
    float3 a = sceneVertex(i, 0), e1 = sceneVertex(i, 1) - a, e2 = sceneVertex(i, 2) - a, p = cross(direction, e2);
    float det = dot(e1, p);
    if (abs(det) < 1e-8)
        return;
    float inv = 1 / det;
    float3 t = origin - a;
    float u = dot(t, p) * inv;
    if (u < -1e-6 || u > 1 + 1e-6)
        return;
    float3 v = cross(t, e1);
    float w = dot(direction, v) * inv;
    if (w < -1e-6 || u + w > 1 + 1e-6)
        return;
    float d = dot(e2, v) * inv;
    if (d > .001 && d < hit.t) {
        hit.t = d;
        hit.index = i;
        hit.normal = nacNormalize(cross(e1, e2));
        if (dot(hit.normal, direction) > 0)
            hit.normal = -hit.normal;
    }
}
float safeInverse(float x) {
    // 1 / x, with |x| clamped to 1e-12 keeping its sign (std::copysign on the CPU).
    return 1 / (abs(x) > 1e-12 ? x : asfloat((asuint(x) & 0x80000000u) | asuint(1e-12f)));
}
float boxEntry(BvhNode n, float3 o, float3 inv, float maxT) {
    float3 t1 = (n.lo - o) * inv, t2 = (n.hi - o) * inv;
    float tmin = max(max(min(t1.x, t2.x), min(t1.y, t2.y)), min(t1.z, t2.z));
    float tmax = min(min(max(t1.x, t2.x), max(t1.y, t2.y)), max(t1.z, t2.z));
    return tmax >= max(tmin, 0.0) && tmin < maxT ? tmin : kMiss;
}
Hit intersectMesh(float3 origin, float3 direction, float maxT) {
    Hit hit;
    hit.t = maxT;
    hit.index = pc.triangleCount;
    hit.normal = 0;
    if (pc.nodeCount == 0) {
        for (uint i = 0; i < pc.triangleCount; ++i)
            testTriangle(i, origin, direction, hit);
        return hit;
    }
    float3 inv = float3(safeInverse(direction.x), safeInverse(direction.y), safeInverse(direction.z));
    // Zero-initialised: Slang cannot prove the conditional pushes cover every read.
    uint stack[kStackSize] = {};
    float entry[kStackSize] = {};
    uint sp = 0, pops = 0;
    float root = boxEntry(loadNode(0), origin, inv, hit.t);
    if (root < kMiss) {
        stack[0] = 0;
        entry[0] = root;
        sp = 1;
    }
    // A valid BVH pushes each node at most once per ray: the pop budget only guards malformed input.
    while (sp > 0 && pops < pc.nodeCount) {
        ++pops;
        --sp;
        if (entry[sp] >= hit.t)
            continue;
        BvhNode node = loadNode(stack[sp]);
        if (node.count > 0) {
            uint end = min(node.leftOrFirst + min(node.count, pc.triangleCount), pc.triangleCount);
            for (uint i = node.leftOrFirst; i < end; ++i)
                testTriangle(i, origin, direction, hit);
            continue;
        }
        uint near = node.leftOrFirst, far = near + 1;
        if (far >= pc.nodeCount)
            continue;
        float tn = boxEntry(loadNode(near), origin, inv, hit.t), tf = boxEntry(loadNode(far), origin, inv, hit.t);
        if (tn > tf) {
            uint i = near;
            near = far;
            far = i;
            float t = tn;
            tn = tf;
            tf = t;
        }
        // Far child first so the near one is visited first.
        if (tf < kMiss && sp < kStackSize) {
            stack[sp] = far;
            entry[sp] = tf;
            ++sp;
        }
        if (tn < kMiss && sp < kStackSize) {
            stack[sp] = near;
            entry[sp] = tn;
            ++sp;
        }
    }
    return hit;
}
float4 meshVisibility(float3 from, float3 to) {
    float4 result = 1;
    float3 dir = nacNormalize(to - from);
    float remain = length(to - from);
    for (uint layer = 0; layer < 64 && remain > .002; ++layer) {
        Hit h = intersectMesh(from, dir, remain - .001);
        if (h.index == pc.triangleCount)
            return result;
        for (uint b = 0; b < 4; ++b)
            result[b] *= nacBound(asfloat(sceneData.Load((h.index * 17 + 13 + b) * 4)), 0, 1);
        from += dir * (h.t + .002);
        remain -= h.t + .002;
    }
    return remain <= .002 ? result : float4(0);
}
float3 sphereDirection(inout uint state) {
    float z = randomUniform01(state) * 2 - 1;
    float theta = randomUniform01(state) * 6.283185307;
    float r = sqrt(max(0.0, 1 - z * z));
    return float3(r * cos(theta), r * sin(theta), z);
}
[numthreads(64, 1, 1)] void TraceAcousticRays(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint index = cynnlLinearThreadIndex(gid, tid, 64);
    if (index >= pc.count * pc.raysPerQuery)
        return;
    uint q = index / pc.raysPerQuery, path = index % pc.raysPerQuery, bounces = pc.maxBounces, stride = bounces + 1;
    float3 source = float3(loadFloat(q * 6), loadFloat(q * 6 + 1), loadFloat(q * 6 + 2)),
           listener = float3(loadFloat(q * 6 + 3), loadFloat(q * 6 + 4), loadFloat(q * 6 + 5));
    for (uint bounce = 0; bounce < stride; ++bounce)
        for (uint f = 0; f < 9; ++f)
            storeFloat((index * stride + bounce) * 9 + f, 0);
    if (path == 0) {
        uint base = index * stride * 9;
        float4 trans = meshVisibility(source, listener);
        float3 dir = nacNormalize(source - listener);
        for (uint b = 0; b < 4; ++b)
            storeFloat(base + b, trans[b]);
        for (uint b = 0; b < 3; ++b)
            storeFloat(base + 4 + b, dir[b]);
        storeFloat(base + 7, length(source - listener) / 343 * 1000);
        outputData.Store((base + 8) * 4, 1u);
    }
    uint state = pathSeed(pc.seed, path);
    float3 origin = source, dir = sphereDirection(state);
    float distance = 0, travelled = 0;
    float4 energy = 1, absorbed = 0;
    uint hits = 0, segments = 0;
    for (uint bounce = 0; bounce < bounces; ++bounce) {
        Hit h = intersectMesh(origin, dir, 100000);
        bool counted = bounce > 0 || bounces == 1; // from wall to wall (WallStats in src/core/trace.cpp)
        if (counted)
            ++segments;
        if (h.index == pc.triangleCount) {
            if (counted)
                absorbed += 1;
            break;
        }
        if (counted) {
            ++hits;
            travelled += h.t;
        }
        float3 point = origin + dir * h.t;
        distance += h.t;
        for (uint b = 0; b < 4; ++b) {
            float absorption = nacBound(asfloat(sceneData.Load((h.index * 17 + 9 + b) * 4)), 0, 1, 1),
                  trans = nacBound(asfloat(sceneData.Load((h.index * 17 + 13 + b) * 4)), 0, 1);
            float r = max(0.0, 1 - absorption - trans);
            energy[b] *= r;
            if (counted)
                absorbed[b] += 1 - r;
        }
        float3 delta = listener - point;
        float listenerDistance = length(delta);
        float4 vis = meshVisibility(point + h.normal * .002, listener);
        float cosine = max(0.0, dot(h.normal, nacNormalize(delta)));
        // Reference: a direct sound of energy 1 at 1 m (4 pi emitted, see src/core/trace.cpp).
        float weight = 4 * cosine / (max(.25, listenerDistance * listenerDistance) * float(pc.raysPerQuery));
        uint base = (index * stride + bounce + 1) * 9;
        for (uint b = 0; b < 4; ++b)
            storeFloat(base + b, energy[b] * vis[b] * weight);
        float3 arrival = nacNormalize(point - listener);
        for (uint b = 0; b < 3; ++b)
            storeFloat(base + 4 + b, arrival[b]);
        storeFloat(base + 7, (distance + listenerDistance) / 343 * 1000);
        dir = nacNormalize(h.normal + sphereDirection(state));
        origin = point + h.normal * .002;
    }
    // Slot 0 of the paths 1.. carries the statistics of the path until ExtendReverbTail writes the tail there.
    if (path != 0) {
        uint base = index * stride * 9;
        for (uint b = 0; b < 4; ++b)
            storeFloat(base + b, absorbed[b]);
        storeFloat(base + 4, travelled);
        storeFloat(base + 5, float(hits));
        storeFloat(base + 6, float(segments));
    }
}
// Reverberation after the last traced bounce, one 64-thread workgroup per query. Runs after
// TraceAcousticRays; mirrors extendTail in src/core/trace.cpp, where it is explained.
static const float kMinAbsorption = 1e-4;
static const float kMaxTailMs = 16000;
groupshared float4 tailTraced[64];
groupshared float4 tailAbsorbed[64];
groupshared float4 tailPaths[64]; // metres between walls, hits, segments, sum of the last delays
groupshared uint tailAlive[64];
[numthreads(64, 1, 1)] void ExtendReverbTail(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint q = cynnlLinearGroupIndex(gid);
    if (q >= pc.count) // uniform across the workgroup
        return;
    uint lane = tid.x, stride = pc.maxBounces + 1, strata = pc.raysPerQuery - 1, skipped = pc.maxBounces / 2,
         first = q * pc.raysPerQuery;
    float4 traced = 0, absorbed = 0, paths = 0;
    uint alive = 0;
    for (uint path = lane; path < pc.raysPerQuery; path += 64) {
        uint base = (first + path) * stride * 9;
        for (uint order = skipped + 1; order < stride; ++order)
            for (uint b = 0; b < 4; ++b)
                traced[b] += asfloat(outputData.Load((base + order * 9 + b) * 4));
        float delay = asfloat(outputData.Load((base + pc.maxBounces * 9 + 7) * 4));
        if (delay > 0) {
            paths.w += delay;
            ++alive;
        }
        if (path != 0) {
            for (uint b = 0; b < 4; ++b)
                absorbed[b] += asfloat(outputData.Load((base + b) * 4));
            for (uint k = 0; k < 3; ++k)
                paths[k] += asfloat(outputData.Load((base + 4 + k) * 4));
        }
    }
    tailTraced[lane] = traced;
    tailAbsorbed[lane] = absorbed;
    tailPaths[lane] = paths;
    tailAlive[lane] = alive;
    AllMemoryBarrierWithGroupSync(); // every statistic is read before its slot is written
    traced = 0;
    absorbed = 0;
    paths = 0;
    alive = 0;
    for (uint k = 0; k < 64; ++k) {
        traced += tailTraced[k];
        absorbed += tailAbsorbed[k];
        paths += tailPaths[k];
        alive += tailAlive[k];
    }
    float4 tail = 0, rate = 0;
    float slowest = 0, freeMs = 0;
    if (alive > 0 && paths.y > 0) {
        freeMs = paths.x / paths.y / 343 * 1000;
        for (uint b = 0; b < 4; ++b) {
            float a = max(absorbed[b] / paths.z, kMinAbsorption);
            if (!(a < 1) || !(traced[b] > 0))
                continue;
            float loss = -log(1 - a), rest = exp(-loss * float(pc.maxBounces - skipped));
            tail[b] = traced[b] * rest / (1 - rest);
            rate[b] = loss / freeMs;
            slowest = slowest > 0 ? min(slowest, rate[b]) : rate[b];
        }
    }
    bool rings = slowest > 0;
    float start = rings ? paths.w / float(alive) + .5 * freeMs : 0,
          span = rings ? min(kDecay60 / slowest, kMaxTailMs) : 0;
    for (uint i = lane; i < strata; i += 64) {
        float begin = float(i) / float(strata), u = (float(i) + .5) / float(strata), end = float(i + 1) / float(strata);
        float4 before = exp(-rate * span * begin * begin),
               after = i + 1 < strata ? exp(-rate * span * end * end) : float4(0);
        uint base = (first + i + 1) * stride * 9;
        for (uint b = 0; b < 4; ++b)
            storeFloat(base + b, tail[b] * (before[b] - after[b]));
        for (uint k = 4; k < 7; ++k)
            storeFloat(base + k, 0);
        storeFloat(base + 7, rings ? start + span * u * u : 0);
    }
}
