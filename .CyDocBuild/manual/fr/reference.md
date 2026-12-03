---
id: reference
title: Référence de l’API publique
description: Retrouver les en-têtes publics, opérations, responsabilités et résultats.
section: Intégration
parent: overview
order: 70
kind: api
sourceRevision: 1
---

## En-têtes du cœur {#headers}

Les symboles du cœur sont dans `cynac`, ceux de la session GPU dans
`cynac::vk`. Liez l’alias CMake correspondant.

| En-tête | Types / fonctions publics |
| --- | --- |
| cynac/core/types.hpp | Vec3, Aabb, Bands, NacConfig, NacPreset, NacQuery, NacAcousticParams, NacMaterialAbsorption, NacRaySample, ResolveConfig |
| cynac/core/resolve.hpp | resolveAcousticTargets |
| cynac/core/session.hpp | CpuNacSession |
| cynac/core/reader.hpp | LockFreeAcousticReader |
| cynac/core/trace.hpp | NacTriangle, TraceConfig, traceAcousticRays |
| cynac/core/simulator.hpp | MultiRoomSimulator |
| cynac/core/dsp.hpp | ReferenceDsp et writeWav optionnels |
| cynac/vk/session.hpp | VkNacSession et alias BufferSlice |

## Session CPU et lecteur {#cpu-api}


```cpp
static cynnl::Result<CpuNacSession> create(const NacConfig&);
cynnl::Result<float> train(std::span<const NacQuery>,
                          std::span<const NacAcousticParams>);
cynnl::Status infer(std::span<const NacQuery>, std::span<NacAcousticParams>);
cynnl::Status publish(std::span<const NacQuery>, LockFreeAcousticReader&,
                      uint64_t generation);
cynnl::Status save(const std::filesystem::path&) const;
static cynnl::Result<CpuNacSession> load(const std::filesystem::path&);
```


Ces signatures sont des membres de `CpuNacSession`, pas des fonctions libres.
`config()` et `network()` exposent la configuration et le modèle CyNNL
sous-jacent. L’accès mutable direct sert à une intégration contrôlée sur worker ;
maintenez les tailles de buffers et la configuration valides.

`LockFreeAcousticReader(capacity=128)` n’est pas copiable. Ses méthodes
`publish(span<const NacAcousticParams>, generation)` et
`read(span<NacAcousticParams>, generationRef)` renvoient bool. Seul le
chemin de lecture appartient au callback audio. Voir le [contrat complet](doc:realtime).

## Fonctions de cibles et représentation {#helpers}

- `validConfig(config)` : valider preset, bornes, capacités et taux supportés.
- `networkConfig(config)` : construire la configuration CyNNL ; peut allouer.
- `prepareQuery(query, bounds)` : fournir dix floats normalisés/dirigés.
- `sanitize(params)` : fournir des paramètres physiques finis et bornés.
- `packParams(params)` : fournir les seize valeurs normalisées d’entraînement.
- `unpackParams(span<const float,16>)` : décoder une sortie du réseau.
- `reflectedEnergy(energy, material)` : appliquer l’absorption par bande.
- `sabineRt60(volume, surface, material)` : fournir quatre temps de décroissance.
- `resolveAcousticTargets(rays, ResolveConfig={})` : agréger les cibles physiques.
- `traceAcousticRays(query, triangles, output, TraceConfig={})` : remplir les
  échantillons géométriques dimensionnés par l’appelant et renvoyer Status.

## Membres Vulkan {#vk-api}

`VkNacSession::create(context, config, options = {})` renvoie un Result. La session est
déplaçable et non copiable. Ses méthodes d’enregistrement renvoient Status :

| Méthode | Entrées / résultat |
| --- | --- |
| upload(queue, pool, cpu) | Initialisation synchrone du modèle |
| recordInfer(cmd, queries, params, count) | Écrire les paramètres physiques |
| recordTrain(cmd, queries, targets, count) | Entraîner depuis les cibles physiques |
| recordResolve(cmd, rays, params, count, raysPerQuery, config) | Agréger les trajets par requête |
| recordSimulate(cmd, queries, rays, count, raysPerQuery, doorOpen, seed) | Générateur analytique à deux pièces |
| recordTrace(cmd, queries, triangles, rays, count, triangleCount, config) | Générateur géométrique diffus |
| recordEmaReadback(cmd) | Enregistrer une copie de staging asynchrone |
| consumeEmaReadback(fence, cpu) | Importer les poids d’inférence terminés |
| beginFrame(slot) | Cadencement des frames si `maxFramesInFlight > 0` |

Les buffers utilisent `cynnl::vk::BufferSlice` ; `network()` expose le
VkNetwork CyNNL sous-jacent. Lisez les [règles de synchronisation et de durée de
vie](doc:vulkan) avant tout enregistrement.

## Traitement des échecs {#errors}

Result CyNNL expose `ok()`, `status()` et `value()` ; Status expose
`ok()`, `code` et `message`. Contrôlez-les avant de consommer les sorties.
Les tailles de lots, dimensions, configurations et slices invalides sont
refusées. La contention du lecteur est signalée par bool ; ne construisez pas
de traitement d’exception/erreur sur son chemin audio.
