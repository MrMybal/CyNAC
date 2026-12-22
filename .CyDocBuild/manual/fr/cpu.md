---
id: cpu
title: Session CPU sur un worker
description: Créer, entraîner, interroger et sauvegarder le modèle acoustique CyNNL.
section: Intégration
parent: overview
order: 30
kind: guide
sourceRevision: 1
---

## Créer et configurer {#create}

Incluez `cynac/core/session.hpp`. `CpuNacSession::create(config)` renvoie un
`cynnl::Result<CpuNacSession>`. Contrôlez `ok()` ou sa conversion booléenne
avant de déplacer `value()` ; `status()` décrit l’échec éventuel.

Les valeurs par défaut sont Lite, 128 sources audio, 256 paires d’entraînement,
65 536 paires d’inférence, taux d’apprentissage 0,003, EMA activé avec décroissance
0,98 et seed 42. L’AABB doit avoir des dimensions finies strictement positives.
Les capacités de lots doivent être non nulles ; le taux d’apprentissage est
dans ]0,1] et la décroissance EMA dans [0,1[.

## Entraîner et interroger {#train}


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


L’exemple utilise des cibles analytiques ; un moteur réel peut
[agréger ses propres rayons](doc:targets#resolve). L’entraînement délègue
encodages, MLP, Adam et EMA à CyNNL. Un réseau neuf ne représente pas encore
l’acoustique : entraînez-le ou chargez un modèle.

`train(queries, targets)` demande des spans de même taille, au plus
`maxTrainBatchSize`, et fournit une perte finie en fonctionnement normal
réussi. `infer(queries, output)` demande des spans de même taille, au plus
`maxInferBatchSize`. Un lot vide est valide et ne fait rien.

Les positions hors de l’AABB sont ramenées à son bord le plus proche, par `infer`
comme par `train` : choisissez des bornes couvrant la scène.
`infer(queries, output, outside)` remplit aussi un octet par requête, à 1 quand la
source ou l’auditeur était dehors. La réponse est alors celle du bord, pas celle du
lieu : passez à une acoustique neutre de votre choix, ou à une autre session.
`outOfBounds(query, bounds)` donne la même information sans session, avant `train`,
`publish` ou un lot GPU.

Ces méthodes s’exécutent sur un worker : ne les appelez pas depuis le callback audio.

### Entraîner et répondre en même temps {#concurrent}

Un thread peut entraîner une session pendant qu’un autre l’interroge. Chaque côté a
ses appels :

| Côté | Appels |
| --- | --- |
| Entraînement | `train`, `save`, `network()`, `syncInference`, et le [readback EMA](doc:vulkan#ema) vers cette session |
| Inférence | `infer`, `publish` |

L’inférence lit sa propre copie des poids, remplacée à la fin de chaque pas
d’apprentissage. Un lot est calculé avec les poids d’un seul pas, le plus récent
quand le lot commence, et aucun côté n’attend l’autre. La session garde pour cela
trois copies des poids d’inférence (841 Kio chacune en Desktop, 12 Kio en Lite).
Deux threads ne doivent pas utiliser le même côté à la fois, et les deux doivent
être arrêtés avant de déplacer ou de détruire la session.

Si vous changez les poids vous-même par `network()`, appelez ensuite
`syncInference()` : `infer()` garde les précédents jusque-là.

## Sauvegarder et charger {#files}

`session.save(path)` écrit un fichier `.cynac` contenant la configuration
acoustique et le modèle CyNNL, avec l’état de l’optimiseur. Contrôlez son Status.
`CpuNacSession::load(path)` renvoie un nouveau Result et vérifie taille,
format/version, checksum et compatibilité modèle/configuration.
`CpuNacSession::loadFromMemory(bytes)` fait de même avec les octets d’un fichier
entier, par exemple rangé dans une archive de jeu ; elle ne les garde pas.

Le chargement utilise un stockage temporaire pour le contenu CyNNL embarqué.
Effectuez ces E/S sur un thread de contrôle ou worker. Votre application doit
versionner séparément géométrie et provenance d’entraînement ; le fichier du
modèle n’est pas une archive de scène.

## Publier au consommateur {#publish}

`publish(queries, reader, generation)` calcule et prépare un lot dans l’ordre
des sources. L’appel peut échouer si le tampon alternatif du lecteur est occupé.
Réessayez plus tard sur le worker en conservant la sortie précédente dans le
module consommateur. Voir le [contrat de transfert SPSC](doc:realtime#handoff).
