---
id: limits
title: Limites et dépannage
description: Choisir une charge adaptée et diagnostiquer les échecs d’intégration.
section: Intégration
parent: overview
order: 80
kind: guide
sourceRevision: 1
---

## Inférence neuronale temps réel {#audio}

Le lecteur de paramètres préparés n’alloue pas. Depuis CyNNL 0.3,
`CpuNacSession::infer()` et `publish()` n’allouent pas non plus : ils passent par un
`cynnl::CpuInferWorkspace` réservé par `create()`/`load()`. Ce sont toujours des
appels de worker : CyNNL répartit les lots sur son pool de threads (passage de
relais bloquant). Une requête neuronale pour de nouvelles positions sur le thread
audio reste donc non prise en charge ; publiez des paramètres préparés. Un autre
thread peut [entraîner la session pendant ce temps](doc:cpu#concurrent).

## Précision acoustique {#accuracy}

Le modèle approxime ses cibles d’entraînement. Les scènes de référence
utilisent une acoustique géométrique/analytique diffuse, pas un solveur d’ondes.
Il n’existe pas d’algorithme général de graphe de portails ou de diffraction
ondulatoire. Le réseau dirigé n’impose pas exactement la réciprocité énergétique
de Helmholtz. L’ajustement RT60 dépend de la densité de rayons et souffre de
rayons qui s’arrêtent avant que le son soit éteint.

Les tests comparent le traceur à l’acoustique des salles : dans cinq pièces
rectangulaires de 50 à 6 000 m³, aux murs uniformes ou avec un tapis au sol, RT60 est à
6 % de Sabine ou d’Eyring et `wetDb` à 0,6 dB du champ diffus, avec 64 trajets moyennés
dans le temps comme avec 2048. Un réseau entraîné sur ces rayons reste à 4 % et 0,5 dB
en moyenne pour de nouvelles positions. Les pièces communicantes et l’absorption très
inégale ne relèvent ni de ces formules, ni de ces tests.

EMA lisse les poids, pas le graphe audio complet. Appliquez des rampes aux
coefficients de votre module, notamment lors des déplacements, mises à jour
manquées et changements de porte.

## Performances et plateformes {#performance}

Lite est plus petit que Desktop, qui possède deux grilles de hachage entraînables
et un MLP plus grand. Le benchmark distingue le temps d’inférence worker du temps
de copie des paramètres. Les mesures décrivent le système courant et ne sont
pas des garanties temps réel strictes. Répartissez les grandes heatmaps sur
plusieurs frames si nécessaire.

Le code utilise C++20 et Vulkan 1.3+ optionnel. Les chemins Windows x64 CPU,
NVIDIA et AMD disposent d’exécutions locales ; ARM64 natif et Lavapipe demandent
encore une validation sur cible. Le GPU FP16 utilise des tolérances, pas une
égalité bit à bit avec le CPU.

## Diagnostiquer les échecs courants {#troubleshooting}

| Symptôme | Action |
| --- | --- |
| CyNNL introuvable | Placer le checkout 0.4 à côté de CyNAC ou définir CYNNL_DIR |
| Compilateur de shaders absent | Définir CYNNL_SLANGC_PATH ou utiliser le téléchargement officiel CyNNL |
| Configuration/lot invalide | Vérifier bornes finies, capacités positives et spans correspondants |
| Le lecteur renvoie false | Garder l’ancien lot ; vérifier taille (ou utiliser le `read` qui renvoie le nombre), capacité et propriété SPSC |
| Readback non prêt | Interroger la fence de la soumission sur un worker ; ne pas bloquer l’audio |
| Arène de descripteurs épuisée | Définir `maxFramesInFlight` et appeler `beginFrame(slot)` une fois la frame de ce slot terminée |
| Acoustique inattendue | Vérifier unités, AABB ([`outOfBounds`](doc:cpu#train)), couverture d’apprentissage, poids et rayons tardifs manquants |
| Clics de réverbération | Lisser les coefficients DSP et ne pas appeler les API worker dans l’audio |

L’[API publique](doc:reference) et le [contrat Vulkan](doc:vulkan) définissent
responsabilités et synchronisation. Signalez les défauts reproductibles sur le
suivi du projet en distinguant qualité du modèle, contrats et limites de plateforme.
