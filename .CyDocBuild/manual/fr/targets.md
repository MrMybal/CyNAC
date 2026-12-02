---
id: targets
title: Rayons, matériaux et cibles
description: Produire les cibles physiques depuis des trajets analytiques ou géométriques.
section: Intégration
parent: overview
order: 50
kind: guide
sourceRevision: 1
---

## Contrat des échantillons de rayon {#rays}

Incluez `cynac/core/resolve.hpp`. Chaque `NacRaySample` contient quatre
contributions énergétiques avec leur poids Monte-Carlo, une direction d’arrivée
dans le monde, un délai en millisecondes et un indicateur `uint32_t direct`.
Une valeur non nulle désigne une contribution balistique/par portail ; zéro
désigne une énergie d’impulsion réfléchie. Des rayons identiques non pondérés
ne produisent pas une somme indépendante du nombre d’échantillons.

## Agréger les cibles {#resolve}

`resolveAcousticTargets(rays, config)` additionne transmission directe et
énergie wet réfléchie. Il construit un histogramme fixe de 128 cases, intègre
une EDC de Schroeder et ajuste la zone -5 à -35 dB pour chaque bande RT60.
Des données vides ou insuffisantes ramènent RT60 à 0,05 seconde.

La fenêtre par défaut est 4000 ms ; l’énergie par rayon est plafonnée à 100.
Les délais invalides sont ignorés, les énergies négatives/non finies retirées et
les sorties finales bornées. Il s’agit d’un filtrage des valeurs finies et d’un
plafonnement des contributions, pas d’un détecteur statistique d’aberrations.
Des trajets rares ou des décroissances tronquées à plusieurs pentes influencent
RT60. Augmentez `maxDelayMs` si une fenêtre d’impulsion plus longue est pertinente.

L’énergie directe et réfléchie arrivant dans les premières 80 ms contribue à
la direction d’arrivée. Seule l’énergie réfléchie de cette fenêtre contribue au
délai précoce.

## Matériaux et géométrie {#geometry}

`NacMaterialAbsorption` propose des exemples béton, bois, tapis et verre.
`reflectedEnergy()` applique l’absorption par bande ; `sabineRt60()`
estime la décroissance selon volume, surface et matériau.

Incluez `cynac/core/trace.hpp` pour `NacTriangle` et
`traceAcousticRays()`. Les triangles sont double face, en mètres, avec
absorption et transmission par bande. Gardez absorption + transmission ≤1.
Le traceur effectue des intersections exhaustives, rebonds diffus et connexions
d’ombre vers l’auditeur. Il ne possède pas de BVH.

`TraceConfig` propose par défaut 256 trajets, quatre rebonds et seed 42.
Allouez `paths*(maxBounces+1)` sorties par paire. La case zéro du trajet zéro
porte l’énergie directe ; la case bounce+1 sa connexion réfléchie. Les limites
de référence sont 2048 trajets et 16 rebonds ; la visibilité directe traverse
au plus 64 surfaces. Voir le [contrat des buffers GPU](doc:vulkan#buffers).

## Scène analytique à deux pièces {#simulator}

`MultiRoomSimulator` représente une pièce béton à x<0 et une pièce tapis à
x≥0. Le centre de porte par défaut vaut (0,0,1.5). Réglez `doorOpen` entre 0
et 1. `sample(query, rays, seed)` écrit dans le stockage fourni ;
`evaluate()` alloue les rayons puis résout les paramètres.

Le simulateur utilise une décroissance de Sabine, un mur dépendant de la
fréquence et un trajet analytique par la porte. C’est une démonstration
acoustique, pas une vérité terrain ondulatoire. Les générateurs CPU et GPU
emploient des PRNG déterministes différents. Votre application peut les remplacer
par ses rayons natifs et conserver l’agrégateur ainsi que l’apprentissage.
