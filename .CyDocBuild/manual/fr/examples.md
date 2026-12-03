---
id: examples
title: Exemples et DSP de référence
description: Lancer l’exemple de paramètres, exporter les démonstrations et mesurer la latence.
section: Intégration
parent: overview
order: 60
kind: guide
sourceRevision: 1
---

## Produire les paramètres pour un autre module {#parameters}

Compilez avec `CYNAC_BUILD_EXAMPLES=ON` puis lancez `cynac-parameters`.
L’exemple crée un modèle Lite, l’entraîne sur une requête analytique de porte,
puis fournit les paramètres acoustiques. Remplacez sa dernière sortie par un
appel vers votre propre module.

Gardez entraînement et inférence sur un worker. Préallouez les sorties audio
et utilisez le [lecteur](doc:realtime) lors du passage dans un callback audio.

## Benchmark et exports {#bench}


```sh
cynac-bench --dump-audio artifacts
cynac-bench --gpu
```


Lancez l’exécutable de votre dossier de compilation ; `--gpu` exige une
compilation Vulkan. Le benchmark CPU distingue la copie de paramètres préparés
de l’inférence neuronale worker pour 16, 64 et 128 paires, avec Lite et Desktop.
Les timestamps GPU mesurent 128, 1024 et 65 536 requêtes et l’entraînement en ligne.

Avec le DSP de référence, l’export produit :

| Fichier | Démonstration |
| --- | --- |
| door_closed.wav | Transmission à travers le mur entre pièces, porte fermée |
| door_open.wav | Transmission par portail, porte ouverte |
| concrete_room.wav | Décroissance plus longue d’une pièce béton |
| carpet_room.wav | Décroissance plus absorbée d’une pièce tapis |
| acoustic_field.ppm | Rouge : transmission 8 kHz ; vert : RT60 2 kHz ; bleu : wet dB |

Les WAV utilisent les cibles analytiques, pas les prédictions du réseau.
Ils isolent la démonstration acoustique et ne prouvent pas la précision
neuronale. Une compilation sans DSP exporte uniquement le champ PPM.

## DSP de référence optionnel {#dsp}

Avec `CYNAC_ENABLE_DSP=ON`, incluez `cynac/core/dsp.hpp`.
`ReferenceDsp(sampleRate)` alloue les lignes de retard à la construction ;
les fréquences valides vont de 8000 à 192000 Hz. `setTarget(params)` choisit
les paramètres assainis avec une rampe de coefficients de 25 ms.

`process(mono, stereo)` attend exactement deux floats de sortie par
échantillon mono. Il applique occlusion à quatre bandes, FDN léger à quatre
canaux par bande et panoramique stéréo guidé par la direction. Le traitement ne
redimensionne pas ses buffers. Les états de rétroaction sont ramenés à zéro
sous -300 dBFS : un long silence ne laisse jamais le réseau dans des flottants
dénormalisés, lents à traiter. Les gains de rétroaction suivent le RT60 lissé
tous les 32 échantillons. `writeWav(path, data, sampleRate, channels)` écrit
du PCM16 little-endian mono/stéréo sur un worker.

Ce module est une référence. Votre application peut consommer les paramètres
avec ses filtres, réverbérations, spatialiseur ou middleware existants.
