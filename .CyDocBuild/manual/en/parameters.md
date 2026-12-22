---
id: parameters
title: The 16 acoustic parameters
description: Read the four-band units and map them to your DSP module.
section: Integration
parent: overview
order: 20
kind: guide
revision: 1
---

## Layout and units {#layout}

`NacAcousticParams` contains exactly 16 floats (64 bytes). The four frequency
bands are centred on **125, 500, 2000 and 8000 Hz**, in that order.

| Field | Floats | Unit and range |
| --- | ---: | --- |
| transmission | 4 | Energy transmission, [0,1] |
| rt60 | 4 | Decay to -60 dB, [0.05,8] seconds |
| wetDb | 4 | Reflected energy relative to the direct sound at 1 m, [-80,+20] dB |
| portalDir | 3 | World-space listener→apparent-source vector; norm ≤1 |
| earlyDelayMs | 1 | Energy-weighted reflection arrival within 80 ms, [0,250] ms |

Arrival direction combines direct and early reflected energy. Its norm expresses
directional confidence; late diffuse energy does not steer it. The direct sound
counts before distance attenuation. Do not treat
`portalDir` as a normalized orientation when its norm is near zero.

### Reference level {#reference}

Energies have one reference: **the direct sound of the source at 1 m, in the open**.
A source that has an energy of 1 there emits 4π in all, and a room of volume V
(m³) and decay T (s) answers with about 312·T/V: +8 dB at 500 Hz in a bare concrete
room of 320 m³, -3 dB in a furnished one. The reverberant level is almost the same
everywhere in the room, while the direct sound fades with the distance: beyond a few
metres, `wetDb` is above the dry signal. This is what a room does.

The +20 dB bound is reached when the walls absorb less than 0.5 m² in all: bare
concrete at 125 Hz with less than 34 m² of walls. `wetDb` then stays at +20 dB.

## Apply the output {#dsp}

Transmission is energy, so use `sqrt(transmission[band])` for amplitude.
Convert wet dB to amplitude using `pow(10, wetDb[band]/20)`. Distance attenuation
for the dry signal remains your engine's responsibility: 1/d in amplitude, equal to 1
at 1 m, for the balance of the two to be right. Do not attenuate the wet part with the
distance. If your engine keeps full level up to another distance R (gain R/d), add
20·log10(R) to `wetDb`.

Map RT60 to your reverb model and direction to your spatializer. Smooth filter,
reverb and gain coefficients at the consuming module's sample rate. EMA smooths
weights; it does not impose a bound on position-driven output changes.

## Neural representation {#encoding}

The ten inputs are source XYZ and listener XYZ normalized/clamped inside the
configured AABB, distance divided by its diagonal, and unit source→listener
direction. A directed formulation preserves the sense of arrival direction.
Energy reciprocity comes from training data and is not an exact MLP constraint.

| Preset | Position encoding, per endpoint | MLP |
| --- | --- | --- |
| Desktop | HashGrid3D 8 levels ×2 features, 2^13 cap/level | 3×64 |
| Lite | TriangleWave 3 frequencies + identity | 2×32 |
| LiteHash | HashGrid3D 6 levels ×2 features, 2^11 cap/level | 2×32 |

CyNNL CompositeEncoding adds OneBlob(distance) and SH degree 2. RT60 is trained
in log space; wet energy in dB; transmission in linear space. `packParams()`
and `unpackParams()` convert the training representation. `sanitize()` bounds
and removes non-finite output values. These helpers do not make an untrained
model acoustically accurate.
