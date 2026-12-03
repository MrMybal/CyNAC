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
// Serial per query, fixed local workspace, identical summation order to CPU.
[numthreads(1, 1, 1)] void ResolveAcousticTargets(uint3 gid : SV_GroupID) {
    uint q = cynnlLinearGroupIndex(gid);
    if (q >= pc.count)
        return;
    float4 histogram[128];
    for (uint k = 0; k < 128; ++k)
        histogram[k] = 0;
    float4 trans = 0, wet = 0;
    float3 direction = 0;
    float directWeight = 0, earlySum = 0, earlyWeight = 0;
    for (uint r = 0; r < pc.raysPerQuery; ++r) {
        uint base = (q * pc.raysPerQuery + r) * 9;
        float delay = loadFloat(base + 7);
        uint direct = inputData.Load((base + 8) * 4);
        if (!isfinite(delay) || delay < 0 || delay > pc.maxDelayMs)
            continue;
        uint bin = min(uint(delay / pc.maxDelayMs * 128), 127u);
        float weight = 0;
        for (uint b = 0; b < 4; ++b) {
            float e = nacBound(loadFloat(base + b), 0, pc.energyCeiling);
            weight += e;
            if (direct != 0)
                trans[b] += e;
            else {
                wet[b] += e;
                histogram[bin][b] += e;
            }
        }
        if (direct != 0 || delay <= 80) {
            float3 dir = float3(loadFloat(base + 4), loadFloat(base + 5), loadFloat(base + 6));
            direction += nacNormalize(dir) * weight;
            directWeight += weight;
        }
        if (direct == 0 && delay <= 80) {
            earlySum += weight * delay;
            earlyWeight += weight;
        }
    }
    float3 dir = direction / max(directWeight, 1e-20);
    float n = length(dir);
    if (n > 1)
        dir /= n;
    for (uint b = 0; b < 4; ++b) {
        float total = wet[b], tail = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, num = 0, rt = .05;
        for (int k = 127; k >= 0; --k) {
            tail += histogram[k][b];
            float db = 10 * log10(max(tail, 1e-30) / max(total, 1e-30));
            if (db <= -5 && db >= -35 && total > 1e-8) {
                float t = float(k) * pc.maxDelayMs / 128000;
                sx += t;
                sy += db;
                sxx += t * t;
                sxy += t * db;
                num += 1;
            }
        }
        float den = num * sxx - sx * sx;
        if (num >= 3 && den > 1e-10) {
            float slope = (num * sxy - sx * sy) / den;
            if (slope < -.001)
                rt = -60 / slope;
        }
        storeFloat(q * 16 + b, nacBound(trans[b], 0, 1));
        storeFloat(q * 16 + b + 4, nacBound(rt, .05, 8, .05));
        storeFloat(q * 16 + b + 8, nacBound(10 * log10(max(wet[b], 1e-8)), -80, 20, -80));
    }
    for (uint b = 0; b < 3; ++b)
        storeFloat(q * 16 + 12 + b, nacFinite(dir[b]));
    storeFloat(q * 16 + 15, nacBound(earlyWeight > 0 ? earlySum / earlyWeight : 0, 0, 250));
}
uint randomStep(inout uint x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}
float uniform(inout uint x) {
    return float(randomStep(x) >> 8) * (1.0 / 16777216.0);
}
[numthreads(64, 1, 1)] void SimulateMultiRoom(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID) {
    uint index = cynnlLinearThreadIndex(gid, tid, 64);
    if (index >= pc.count * pc.raysPerQuery)
        return;
    uint q = index / pc.raysPerQuery, r = index % pc.raysPerQuery, state = pc.seed + index * 747796405u + 1u;
    if (state == 0)
        state = 1;
    float3 s = float3(loadFloat(q * 6), loadFloat(q * 6 + 1), loadFloat(q * 6 + 2));
    float3 l = float3(loadFloat(q * 6 + 3), loadFloat(q * 6 + 4), loadFloat(q * 6 + 5));
    bool across = (s.x < 0) != (l.x < 0);
    float3 door = float3(0, 0, 1.5);
    float3 dir = nacNormalize((across ? door : s) - l);
    float path = across ? length(s - door) + length(l - door) : length(s - l);
    float4 hard = clamp(.161 * 600 / (460 * float4(.015, .025, .045, .07)), .05, 8);
    float4 soft = clamp(.161 * 180 / (204 * float4(.12, .4, .7, .8)), .05, 8);
    float4 rt = across ? .5 * (hard + soft) : (s.x < 0 ? hard : soft);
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
        float t = (float(r - directCount) + uniform(state)) / float(reflected) * 4;
        delay = t * 1000;
        dir = nacNormalize(float3(uniform(state) * 2 - 1, uniform(state) * 2 - 1, uniform(state) * 2 - 1));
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
float3 sceneVertex(uint tri, uint vertex) {
    uint base = (tri * 17 + vertex * 3) * 4;
    return asfloat(sceneData.Load3(base));
}
struct Hit {
    float t;
    uint index;
    float3 normal;
};
Hit intersectMesh(float3 origin, float3 direction, float maxT) {
    Hit hit;
    hit.t = maxT;
    hit.index = pc.triangleCount;
    hit.normal = 0;
    for (uint i = 0; i < pc.triangleCount; ++i) {
        float3 a = sceneVertex(i, 0), e1 = sceneVertex(i, 1) - a, e2 = sceneVertex(i, 2) - a,
               p = cross(direction, e2);
        float det = dot(e1, p);
        if (abs(det) < 1e-8)
            continue;
        float inv = 1 / det;
        float3 t = origin - a;
        float u = dot(t, p) * inv;
        if (u < -1e-6 || u > 1 + 1e-6)
            continue;
        float3 v = cross(t, e1);
        float w = dot(direction, v) * inv;
        if (w < -1e-6 || u + w > 1 + 1e-6)
            continue;
        float d = dot(e2, v) * inv;
        if (d > .001 && d < hit.t) {
            hit.t = d;
            hit.index = i;
            hit.normal = nacNormalize(cross(e1, e2));
            if (dot(hit.normal, direction) > 0)
                hit.normal = -hit.normal;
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
    float z = uniform(state) * 2 - 1;
    float theta = uniform(state) * 6.283185307;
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
    uint state = pc.seed + path * 747796405u + 1u;
    if (state == 0)
        state = 1;
    float3 origin = source, dir = sphereDirection(state);
    float distance = 0;
    float4 energy = 1;
    for (uint bounce = 0; bounce < bounces; ++bounce) {
        Hit h = intersectMesh(origin, dir, 100000);
        if (h.index == pc.triangleCount)
            break;
        float3 point = origin + dir * h.t;
        distance += h.t;
        for (uint b = 0; b < 4; ++b) {
            float absorption = nacBound(asfloat(sceneData.Load((h.index * 17 + 9 + b) * 4)), 0, 1, 1),
                  trans = nacBound(asfloat(sceneData.Load((h.index * 17 + 13 + b) * 4)), 0, 1);
            energy[b] *= max(0.0, 1 - absorption - trans);
        }
        float3 delta = listener - point;
        float listenerDistance = length(delta);
        float4 vis = meshVisibility(point + h.normal * .002, listener);
        float cosine = max(0.0, dot(h.normal, nacNormalize(delta)));
        float weight =
            cosine / (3.141592654 * max(.25, listenerDistance * listenerDistance) * float(pc.raysPerQuery));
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
}
