// SPDX-License-Identifier: MIT
// Physical ABI: 16 scalar floats. Energy transmission, seconds, energy dB,
// world arrival direction (listener -> apparent source), milliseconds.
// Reference of the energies: the direct sound of the source at 1 m, in the open.
struct NacAcousticParams {
    float4 transmission;
    float4 rt60;
    float4 wetDb;
    float3 portalDir;
    float earlyDelayMs;
};
float nacFinite(float x, float fallback = 0) {
    return isfinite(x) ? x : fallback;
}
float3 nacNormalize(float3 x) {
    float n = length(x);
    return isfinite(n) && n > 1e-8 ? x / n : float3(0);
}
float nacBound(float x, float lo, float hi, float fallback = 0) {
    return clamp(nacFinite(x, fallback), lo, hi);
}
// Same as outOfBounds() (types.hpp): the network then answers for the nearest side of its bounds.
bool nacOutOfBounds(float3 source, float3 listener, float3 boundsMin, float3 boundsMax) {
    return !(all(isfinite(source)) && all(isfinite(listener)) && all(source >= boundsMin) &&
             all(source <= boundsMax) && all(listener >= boundsMin) && all(listener <= boundsMax));
}
float nacPack(float x, uint index) {
    if (index < 4)
        return nacBound(x, 0, 1);
    if (index < 8)
        return log(nacBound(x, .05, 8, .05) / .05) / log(160.0);
    if (index < 12)
        return (nacBound(x, -80, 20, -80) + 80) * .01;
    if (index < 15)
        return .5 + .5 * nacBound(x, -1, 1);
    return nacBound(x, 0, 250) / 250;
}
float nacUnpack(float x, uint index) {
    x = nacBound(x, 0, 1, index >= 12 && index < 15 ? .5 : 0);
    if (index < 4)
        return x;
    if (index < 8)
        return .05 * exp(x * log(160.0));
    if (index < 12)
        return x * 100 - 80;
    if (index < 15)
        return 2 * x - 1;
    return x * 250;
}
