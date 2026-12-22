# CyNAC 0.1.0 — en développement

[English](VERSION.md)

Cette préversion en sources fournit une bibliothèque C++20 de paramètres acoustiques et un adaptateur Vulkan 1.3+ optionnel fondés sur CyNNL 0.4 inchangé. Le lecteur documentaire est CyDoc **0.2.0**, indépendamment de la version de CyNAC. Aucun téléchargement d’application CyNAC précompilée n’est proposé.

## Changements depuis la première version

Corrections de l’audit du 22 décembre 2026. Les numéros sont ceux de l’audit. L’API ne fait que s’étendre et les fichiers `.cynac` se chargent comme avant, mais **les modèles appris sur des rayons tracés sont à réapprendre** : leurs cibles étaient fausses.

- **B1 — Une pièce résonne aussi longtemps que ses murs le permettent.** Le traceur s’arrêtait après `maxBounces` rebonds, et RT60 était celui de la coupure : 0,05 s avec les 4 rebonds par défaut et environ 0,3 s avec 16, quel que soit le matériau. `traceAcousticRays` et `VkNacSession::recordTrace` prolongent maintenant la réverbération avec la formule d’Eyring, à partir de l’absorption moyenne et du libre parcours moyen mesurés sur les trajets. Dans une boîte de 10 × 8 × 4 m, le bois donne 1,04 / 1,32 / 1,61 / 2,04 s (Eyring : 1,04 / 1,33 / 1,61 / 2,03 s) au lieu de 0,37 / 0,38 / 0,39 / 0,33 s. La taille de la sortie ne change pas : la queue occupe la case 0 des trajets 1 et suivants, qui restait vide.
- **B2 — Le niveau réverbéré a une référence, et il est juste.** `wetDb` est maintenant relatif au **son direct à 1 m** ; la référence n’était écrite nulle part et le niveau tracé était trop bas d’un facteur 4π. Il monte de 11 dB pour toute pièce tracée, sur CPU et GPU, et de 11 à 18 dB avec B1. Dans une boîte de 10 × 8 × 4 m, il est à 0,5 dB de la théorie avec 16 rebonds, à 1 dB avec 4. **Si votre mixage compensait le niveau manquant, retirez cette compensation.** La norme de `portalDir` baisse dans les lieux réverbérants (de 0,96 à 0,70 dans le béton nu), car les premières réflexions ont leur vrai poids ; sa direction ne bouge pas. Le simulateur à deux pièces ne change pas.
- **A3 — Des tests face à la théorie.** Des pièces rectangulaires sont comparées à la formule de Sabine sur CPU et GPU, depuis les rayons jusqu’aux réponses d’un réseau entraîné avec eux.
- **A1 — Entraîner et répondre en même temps.** L’inférence a sa propre copie des poids, remplacée à la fin de chaque pas d’apprentissage : un thread peut appeler `infer` ou `publish` pendant qu’un autre appelle `train`, `save` ou `consumeEmaReadback`. Une réponse ne mélange plus deux pas, et aucun côté n’attend l’autre. Une session occupe trois copies de plus de ses poids d’inférence (2,5 Mio en Desktop). **Si vous changez les poids vous-même par `network()`, appelez ensuite le nouveau `syncInference()`**, sinon l’inférence garde les précédents.
- **A2 — Charger un modèle depuis la mémoire.** `CpuNacSession::loadFromMemory(bytes)` lit les octets d’un fichier `.cynac`, pour un modèle rangé dans une archive. Le format ne change pas.
- **B3 — Les RT60 courts et longs sont justes.** `resolveAcousticTargets` et `recordResolve` donnaient 0,05 s pour une décroissance de 0,08 à 0,16 s, et 5,85 s pour 6 s. Les décroissances parfaites de 0,06 à 7,5 s sont maintenant à 1 % près, quelle que soit la fenêtre. Les cases de l’histogramme s’élargissent avec le temps, et **`maxDelayMs` ne coupe plus rien** : ce qui arrive plus tard compte dans `wetDb` et dans RT60. Avec une fenêtre de 500 ms, le béton nu donnait environ 1 s au lieu de 2,3 à 8 s, et son niveau était jusqu’à 3,6 dB trop bas ; le son direct d’une source à plus de 171 m était perdu, il est maintenant entendu.
- **B4 — Les positions hors des bornes apprises sont signalées.** Elles reçoivent toujours la réponse du bord le plus proche, mais `infer(queries, output, outside)` dit lesquelles, et `outOfBounds(query, bounds)` (`nacOutOfBounds` en Slang) peut être appelée partout. Les 64 octets de `NacAcousticParams` ne changent pas.

## Disponible

- Transmission, RT60 et énergie wet à quatre bandes, direction apparente et délai précoce.
- Entraînement CPU/Vulkan via Adam et EMA CyNNL, requêtes GPU fusionnées et readback EMA.
- Lecteur SPSC sans allocation de paramètres préparés sur un worker et fichiers `.cynac`.
- Agrégation de cibles, simulateur analytique à deux pièces et porte (porte et pièces configurables), traceur sur triangles avec BVH sur CPU et GPU, et DSP/exports optionnels.
- Un paquet CMake installable (`find_package(CyNAC)`) quand CyNAC est compilé avec un CyNNL installé.
- Cibles CPU headless, tests numériques GPU, benchmark et manuel hors ligne anglais/français.

## Limites connues

- L’inférence du worker n’alloue plus (CyNNL 0.3 `CpuInferWorkspace`), mais elle utilise le pool de threads de CyNNL. Le lecteur audio lit des paramètres préparés ; il n’évalue pas de nouvelles positions depuis un snapshot de poids.
- Le premier `VkNacSession::create` sur un périphérique peut passer plusieurs minutes à compiler les pipelines CyNNL dans le pilote ; les lancements suivants utilisent son cache. Passez un `ExternalVkContext::pipelineCache` pour sortir ce coût de votre démarrage.
- Le traceur utilise l’acoustique géométrique diffuse, sans solveur général de diffraction ondulatoire/par portails. Les deux pièces restent une approximation analytique.
- EMA ne remplace pas le lissage des coefficients dans le module DSP consommateur.
- Les sorties neuronales GPU utilisent des arrondis FP16 et des tolérances. L’API ne promet ni égalité bit à bit CPU/GPU ni délai garanti sur tout processeur.
- ARM64 natif et Lavapipe nécessitent encore une validation sur leurs cibles.

Le [manuel](Documentation/Documentation.html#/fr/limits) détaille ces contrats. Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNAC/issues) pour les défauts confirmés ; cette préversion n’a pas de liste publique distincte détaillée ticket par ticket.
