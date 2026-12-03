# CyNAC 0.1.0 — en développement

[English](VERSION.md)

Cette préversion en sources fournit une bibliothèque C++20 de paramètres acoustiques et un adaptateur Vulkan 1.3+ optionnel fondés sur CyNNL 0.3 inchangé. Le lecteur documentaire est CyDoc **0.2.0**, indépendamment de la version de CyNAC. Aucun téléchargement d’application CyNAC précompilée n’est proposé.

## Disponible

- Transmission, RT60 et énergie wet à quatre bandes, direction apparente et délai précoce.
- Entraînement CPU/Vulkan via Adam et EMA CyNNL, requêtes GPU fusionnées et readback EMA.
- Lecteur SPSC sans allocation de paramètres préparés sur un worker et fichiers `.cynac`.
- Agrégation de cibles, simulateur analytique à deux pièces et porte (porte et pièces configurables), traceur sur triangles avec BVH sur CPU et GPU, et DSP/exports optionnels.
- Un paquet CMake installable (`find_package(CyNAC)`) quand CyNAC est compilé avec un CyNNL installé.
- Cibles CPU headless, tests numériques GPU, benchmark et manuel hors ligne anglais/français.

## Limites connues

- L’inférence du worker n’alloue plus (CyNNL 0.3 `CpuInferWorkspace`), mais elle utilise le pool de threads de CyNNL et lit des poids que l’entraînement modifie. Le lecteur audio lit des paramètres préparés ; il n’évalue pas de nouvelles positions depuis un snapshot de poids.
- Le premier `VkNacSession::create` sur un périphérique peut passer plusieurs minutes à compiler les pipelines CyNNL dans le pilote ; les lancements suivants utilisent son cache. Passez un `ExternalVkContext::pipelineCache` pour sortir ce coût de votre démarrage.
- Le traceur utilise l’acoustique géométrique diffuse, sans solveur général de diffraction ondulatoire/par portails. Les deux pièces restent une approximation analytique.
- EMA ne remplace pas le lissage des coefficients dans le module DSP consommateur.
- Les sorties neuronales GPU utilisent des arrondis FP16 et des tolérances. L’API ne promet ni égalité bit à bit CPU/GPU ni délai garanti sur tout processeur.
- ARM64 natif et Lavapipe nécessitent encore une validation sur leurs cibles.

Le [manuel](Documentation/Documentation.html#/fr/limits) détaille ces contrats. Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNAC/issues) pour les défauts confirmés ; cette préversion n’a pas de liste publique distincte détaillée ticket par ticket.
