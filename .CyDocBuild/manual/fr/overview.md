---
id: overview
title: CyNAC — paramètres acoustiques
description: Apprendre un champ acoustique et fournir des paramètres à votre moteur.
section: Intégration
order: 0
kind: guide
sourceRevision: 1
---

## Commencer {#start}

CyNAC 0.1.0 est une bibliothèque C++20 de paramètres acoustiques fondée sur
CyNNL 0.4 inchangé. Elle s’adresse aux développeurs de moteurs et d’audio qui
possèdent déjà leur graphe DSP. Le modèle transforme une paire source/auditeur
en transmission, RT60 et énergie wet à quatre bandes, direction apparente et délai précoce.

1. [Compilez le cœur CPU](doc:build#cpu-build).
2. Consultez les [unités des paramètres](doc:parameters#layout).
3. [Entraînez ou chargez un modèle sur un worker](doc:cpu#train).
4. [Publiez un lot pour le lecteur audio](doc:realtime#handoff), ou utilisez la
   [session Vulkan](doc:vulkan#record).
5. Appliquez les valeurs dans votre module en lissant ses coefficients.

## Circulation des données {#flow}


```diagram
{"type":"flow","title":"Circulation des paramètres acoustiques","description":"Le worker apprend depuis les rayons puis publie les paramètres au module consommateur.","nodes":[{"id":"rays","label":"Rayons acoustiques","x":0,"y":0},{"id":"network","label":"Entraînement CyNNL + EMA","x":250,"y":0},{"id":"params","label":"16 paramètres acoustiques","x":500,"y":0},{"id":"dsp","label":"Votre module DSP","x":750,"y":0}],"edges":[{"from":"rays","to":"network"},{"from":"network","to":"params"},{"from":"params","to":"dsp"}]}
```


Le cœur CPU n’expose aucun type Vulkan. La cible Vulkan optionnelle enregistre
le travail dans vos command buffers et ne possède jamais votre périphérique ou
votre queue. Le DSP de référence est optionnel ; le produit principal est
l’[API de paramètres](doc:reference).

## Contrat des threads {#threads}

L’inférence neuronale, l’entraînement, les fichiers de modèle et le readback GPU
s’exécutent sur des workers. Un worker peut
[entraîner une session pendant qu’un autre l’interroge](doc:cpu#concurrent). Le
lecteur audio sans verrou copie uniquement un lot préparé ; il n’évalue pas une
nouvelle position. Voir le [transfert audio](doc:realtime) et les
[limites](doc:limits).

Le manuel exporté utilise le lecteur CyDoc 0.2.0 et s’ouvre directement depuis
les fichiers locaux. Conservez son dossier complet. Les versions anglaise et
française partagent les mêmes adresses de pages et de sections.
