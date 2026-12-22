---
id: parameters
title: Les 16 paramètres acoustiques
description: Lire les unités à quatre bandes et les appliquer dans votre module DSP.
section: Intégration
parent: overview
order: 20
kind: guide
sourceRevision: 1
---

## Format et unités {#layout}

`NacAcousticParams` contient exactement 16 floats, soit 64 octets. Les quatre
bandes sont centrées sur **125, 500, 2000 et 8000 Hz**, dans cet ordre.

| Champ | Floats | Unité et intervalle |
| --- | ---: | --- |
| transmission | 4 | Transmission énergétique, [0,1] |
| rt60 | 4 | Décroissance jusqu’à -60 dB, [0,05 ; 8] secondes |
| wetDb | 4 | Énergie réfléchie relative au son direct à 1 m, [-80,+20] dB |
| portalDir | 3 | Vecteur monde auditeur→source apparente ; norme ≤1 |
| earlyDelayMs | 1 | Arrivée réfléchie pondérée en énergie dans les premières 80 ms, [0,250] ms |

La direction combine les énergies directe et réfléchie précoce. Sa norme
exprime une confiance directionnelle ; l’énergie diffuse tardive ne la pilote
pas. Le son direct y compte avant l’atténuation de distance. Ne traitez pas
`portalDir` comme une orientation normalisée lorsque sa norme est proche de zéro.

### Niveau de référence {#reference}

Les énergies ont une seule référence : **le son direct de la source à 1 m, en champ
libre**. Une source d’énergie 1 à cette distance émet 4π en tout, et une pièce de
volume V (m³) et de décroissance T (s) répond par environ 312·T/V : +8 dB à 500 Hz
dans une pièce de 320 m³ en béton nu, -3 dB dans une pièce meublée. Le niveau
réverbéré est presque le même partout dans la pièce, alors que le son direct baisse
avec la distance : au-delà de quelques mètres, `wetDb` dépasse le signal dry. C’est
bien ce que fait une pièce.

La borne de +20 dB est atteinte quand les murs absorbent moins de 0,5 m² en tout : du
béton nu à 125 Hz avec moins de 34 m² de murs. `wetDb` reste alors à +20 dB.

## Appliquer la sortie {#dsp}

La transmission étant une énergie, utilisez `sqrt(transmission[band])` pour
l’amplitude. Convertissez wet en amplitude avec `pow(10, wetDb[band]/20)`.
L’atténuation de distance du signal direct reste à la charge de votre moteur : 1/d en
amplitude, égale à 1 à 1 m, pour que l’équilibre entre les deux soit juste. N’atténuez
pas la partie wet avec la distance. Si votre moteur garde le plein niveau jusqu’à une
autre distance R (gain R/d), ajoutez 20·log10(R) à `wetDb`.

Reliez RT60 à votre réverbération et la direction à votre spatialiseur. Lissez
les coefficients de filtres, réverbération et gain à la fréquence du module
consommateur. EMA lisse les poids ; il ne borne pas les variations dues au
déplacement des positions.

## Représentation neuronale {#encoding}

Les dix entrées sont les XYZ source et auditeur normalisés/bornés dans l’AABB,
la distance divisée par sa diagonale et la direction unitaire source→auditeur.
La formulation dirigée conserve le sens physique de la direction d’arrivée.
La réciprocité énergétique vient des cibles ; elle n’est pas imposée au MLP.

| Preset | Encodage de position, par extrémité | MLP |
| --- | --- | --- |
| Desktop | HashGrid3D 8 niveaux ×2 features, limite 2^13/niveau | 3×64 |
| Lite | TriangleWave 3 fréquences + identité | 2×32 |
| LiteHash | HashGrid3D 6 niveaux ×2 features, limite 2^11/niveau | 2×32 |

CompositeEncoding CyNNL ajoute OneBlob(distance) et SH de degré 2. RT60 est
appris en espace logarithmique, wet en dB et la transmission en linéaire.
`packParams()` et `unpackParams()` convertissent la représentation
d’entraînement. `sanitize()` borne les sorties et retire les valeurs non
finies. Ces fonctions ne rendent pas un modèle non entraîné acoustiquement précis.
