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
ne produisent pas une somme indépendante du nombre d’échantillons. Les énergies sont
relatives au son direct à 1 m ([niveau de référence](doc:parameters#reference)) : N
trajets partant d’une source se partagent 4π.

## Agréger les cibles {#resolve}

`resolveAcousticTargets(rays, config)` additionne transmission directe et
énergie wet réfléchie. Il construit un histogramme fixe de 128 cases, intègre
une EDC de Schroeder et ajuste la zone -5 à -35 dB pour chaque bande RT60. Les
cases s’élargissent avec le temps, pour que les décroissances les plus courtes aient
elles aussi plusieurs points. Avec moins de trois points dans cette zone, RT60 vient
du délai moyen des réflexions, 13,8 fois plus petit dans une décroissance. Sans
aucune réflexion, il vaut 0,05 seconde.

`maxDelayMs` est la longueur de l’histogramme, 4000 ms par défaut. Elle ne coupe
rien : le son qui arrive plus tard compte dans l’énergie wet, et son délai moyen
prolonge la courbe. Si vos propres rayons s’arrêtent avec la fenêtre alors que la
pièce résonne encore, la fin manquante est estimée pour ajuster RT60, mais pas
ajoutée à `wetDb`. Les réflexions après 16 secondes sont ignorées.

L’énergie par rayon est plafonnée à 100.
Les délais invalides sont ignorés, les énergies négatives/non finies retirées et
les sorties finales bornées. Il s’agit d’un filtrage des valeurs finies et d’un
plafonnement des contributions, pas d’un détecteur statistique d’aberrations.
Des trajets rares ou des décroissances tronquées à plusieurs pentes influencent RT60.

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
Le traceur effectue des rebonds diffus et des connexions d’ombre vers
l’auditeur.

Construisez une `NacAcousticScene` une fois à partir de vos triangles (sur un
thread de travail : elle alloue). `NacAcousticScene::build()` les range dans un
BVH à SAH par paniers : chaque rayon coûte O(log triangles) au lieu de
O(triangles). Les sommets non finis sont refusés. Passez la scène à
`traceAcousticRays(query, scene, output, config)`. La surcharge qui prend une
liste brute de triangles est une référence exhaustive pour les petites scènes ;
les deux produisent les mêmes rayons.

`TraceConfig` propose par défaut 256 trajets, quatre rebonds et seed 42.
Le flux aléatoire de chaque trajet est dérivé de la graine par un hachage PCG.
Allouez `paths*(maxBounces+1)` sorties par paire. La case zéro du trajet zéro
porte l’énergie directe ; la case bounce+1 sa connexion réfléchie. La case zéro
des autres trajets porte la [queue de réverbération](doc:targets#tail). Les limites
de référence sont 2048 trajets et 16 rebonds ; la visibilité directe traverse
au plus 64 surfaces. Voir le [contrat des buffers GPU](doc:vulkan#buffers).

### Après le dernier rebond {#tail}

Une pièce réfléchissante résonne pendant des centaines de rebonds, bien plus qu’on
n’en suit. Le traceur calcule la suite : il mesure l’absorption moyenne et le libre
parcours moyen sur ses propres trajets, puis prolonge la décroissance avec la
**formule d’Eyring**. Une ouverture vers l’extérieur compte comme un mur totalement
absorbant. L’énergie va dans la case zéro des trajets 1, 2…, sous forme
d’échantillons réfléchis étalés jusqu’à -60 dB ; le champ étant alors diffus, ces
échantillons n’ont pas de direction d’arrivée. Il faut au moins deux trajets et un
rebond, et rien n’est ajouté quand tous les trajets ont quitté la scène.

Le résultat suit les murs, pas `maxBounces` : dans une boîte de 10 × 8 × 4 m, RT60
reste à 2 % d’Eyring pour le béton et le bois, avec 4 ou 16 rebonds. Plus de rebonds décrivent mieux les premières réflexions, et comptent quand
l’absorption est très inégale ou que des pièces communiquent : la formule suppose un
seul volume bien mélangé.

## Scène analytique à deux pièces {#simulator}

`MultiRoomSimulator` représente deux pièces séparées par le plan x=0 :
`left` (x<0, béton par défaut) et `right` (x≥0, tapis). Chaque `NacRoom` a un
volume, une surface et un matériau, qui donnent son RT60 de Sabine
(`leftRt60()`, `rightRt60()`). Le centre de porte par défaut vaut (0,0,1.5).
Réglez `doorOpen` entre 0 et 1. Le générateur GPU lit la même porte et les
mêmes pièces. `sample(query, rays, seed)` écrit dans le stockage fourni ;
`evaluate()` alloue les rayons puis résout les paramètres.

Le simulateur utilise une décroissance de Sabine, un mur dépendant de la
fréquence et un trajet analytique par la porte. C’est une démonstration
acoustique, pas une vérité terrain ondulatoire. Son énergie réverbérée est une
constante de la démonstration, pas un calcul d’après les pièces : seul le traceur suit
le [niveau de référence](doc:parameters#reference). Les générateurs CPU et GPU
emploient des PRNG déterministes différents. Votre application peut les remplacer
par ses rayons natifs et conserver l’agrégateur ainsi que l’apprentissage.
