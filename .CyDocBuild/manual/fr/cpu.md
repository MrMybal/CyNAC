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
`maxInferBatchSize`. Un lot vide est valide et ne fait rien. Les positions
hors AABB sont ramenées à ses limites ; choisissez des bornes couvrant la scène.

Ces méthodes s’exécutent sur un worker et peuvent allouer. Ne les appelez pas
simultanément sur la même session, ni depuis le callback audio.

## Sauvegarder et charger {#files}

`session.save(path)` écrit un fichier `.cynac` contenant la configuration
acoustique et le modèle CyNNL, avec l’état de l’optimiseur. Contrôlez son Status.
`CpuNacSession::load(path)` renvoie un nouveau Result et vérifie taille,
format/version, checksum et compatibilité modèle/configuration.

Le chargement utilise un stockage temporaire pour le contenu CyNNL embarqué.
Effectuez ces E/S sur un thread de contrôle ou worker. Votre application doit
versionner séparément géométrie et provenance d’entraînement ; le fichier du
modèle n’est pas une archive de scène.

## Publier au consommateur {#publish}

`publish(queries, reader, generation)` calcule et prépare un lot dans l’ordre
des sources. L’appel peut échouer si le tampon alternatif du lecteur est occupé.
Réessayez plus tard sur le worker en conservant la sortie précédente dans le
module consommateur. Voir le [contrat de transfert SPSC](doc:realtime#handoff).
