<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNAC">Dépôt</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNAC</strong><br><sub>Cy Neural Acoustic Caching</sub></td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>CyNAC 0.1.0</strong></a><br><strong>EN DÉVELOPPEMENT</strong></p>
      <p><sub>Bibliothèque C++20 en sources<br>CPU · Vulkan 1.3+ optionnel</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNAC</h1>

Une bibliothèque indépendante du moteur qui apprend un champ acoustique 3D
compact et fournit des paramètres à votre module audio ou de spatialisation.
CyNAC utilise **CyNNL 0.3** pour les encodages, l’inférence neuronale, Adam et
EMA. Ces composants ne sont ni recopiés ni modifiés.

> **EN DÉVELOPPEMENT · 0.1.0**
>
> La chaîne de paramètres CPU/Vulkan est disponible. L’inférence du worker
> n’alloue plus depuis CyNNL 0.3, mais les requêtes neuronales restent **hors du
> thread audio**. Le lecteur sans verrou consomme des paramètres préparés sur un
> worker. Voir les [notes de
> version et limites connues](VERSION.fr.md).

## Intégrer CyNAC dans votre moteur

Entraînez le réseau à partir de rayons acoustiques à quatre bandes, interrogez
des paires source/auditeur et transmettez les 16 floats produits à votre module
DSP. La sortie comprend transmission énergétique, RT60, énergie wet en dB,
direction apparente d’arrivée et délai précoce. Votre moteur garde le contrôle
du périphérique, des callbacks audio et du graphe DSP.

- **Cœur CPU** : C++20, compilation headless sans Vulkan, entraînement en ligne,
  assainissement des paramètres et sérialisation `.cynac`.
- **Adaptateur Vulkan** : inférence fusionnée CyNNL, capacités train/infer
  séparées, passes Slang de préparation/agrégation et readback EMA asynchrone.
- **Lecteur de paramètres audio** : double tampon SPSC, lectures bornées sans
  allocation, mutex ni destruction liée à un comptage de références.
- **Entrées acoustiques** : quatre bandes, estimation EDC/RT60, traceur diffus
  sur triangles avec BVH (CPU et GPU) et simulateur analytique à deux pièces et
  porte mobile.
- **Exemples** : producteur de paramètres, benchmark de latence, DSP de référence
  optionnel, comparaisons WAV et champ acoustique PPM.

Le [manuel hors ligne](Documentation/Documentation.html#/fr/overview) décrit
l’intégration, les formats des buffers, les contrats de threads et l’API
publique. Clonez/téléchargez le **dossier `Documentation/` complet** pour ouvrir
son lecteur HTML localement. La vue de fichiers GitHub n’exécute pas les scripts
HTML du manuel.

---

## Installation

CyNAC est distribuée en sources. Le cœur CPU demande un compilateur C++20 et
CMake 3.23+. Node.js n’est nécessaire ni pour compiler/utiliser la bibliothèque,
ni pour lire le manuel exporté. Vulkan et Slang sont optionnels.

### Récupérer les sources

L’accès aux dépôts sources est nécessaire. Placez CyNNL à côté de CyNAC, ou définissez explicitement `CYNNL_DIR` :

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout 48208809c274b5b555663325e891bd58ecf72580
git clone https://github.com/MrMybal/CyNAC.git
cd CyNAC
```

### Compiler le cœur CPU headless

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DCYNAC_ENABLE_VULKAN=OFF -DCYNAC_ENABLE_DSP=OFF -DCYNAC_BUILD_EXAMPLES=ON
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure
```

Lancez `cynac-parameters` depuis le dossier de compilation (`Release/` pour un
générateur multi-configuration). Votre module se lie à `cynac::core`. Voir
l’[intégration CMake](Documentation/Documentation.html#/fr/build/integration).

<details>
<summary>Vulkan et sorties de démonstration optionnelles</summary>

```sh
cmake -S . -B build/vk -DCMAKE_BUILD_TYPE=Release -DCYNAC_ENABLE_VULKAN=ON
cmake --build build/vk --config Release --parallel
ctest --test-dir build/vk -C Release --output-on-failure
```

Cette compilation consomme `cynnl::vk` et son outillage. Renseignez
`CYNNL_SLANGC_PATH` pour un compilateur Slang installé, ou utilisez le
téléchargement officiel proposé par CyNNL. Liez `cynac::vk` ; le périphérique et
le contexte externes doivent survivre à la session, dont toutes les soumissions
doivent être terminées avant destruction.

Avec `CYNAC_ENABLE_DSP=ON`, `cynac-bench --dump-audio artifacts` produit quatre
WAV et `acoustic_field.ppm`. `cynac-bench --gpu` utilise les timestamps GPU. Le
chemin des exécutables dépend du générateur CMake choisi.

</details>

Pour GitHub Actions avec une dépendance CyNNL privée, configurez le secret du
dépôt `CYNNL_READ_TOKEN` avec un accès en lecture à cette dépendance. Le workflow
utilise sinon le jeton GitHub automatique lorsqu’un identifiant distinct est inutile.

## Intégration des paramètres

Un réseau neuf est initialisé, pas entraîné. Commencez par l’[exemple complet de
production de paramètres](examples/parameters.cpp), qui entraîne le modèle sur
le simulateur avant d’appeler `CpuNacSession::infer()`. Contrôlez chaque
résultat/statut avant d’accéder à la session ou de consommer une sortie.

Voir le [contrat des 16 floats](Documentation/Documentation.html#/fr/parameters),
l’[API worker](Documentation/Documentation.html#/fr/cpu) et le
[lecteur audio](Documentation/Documentation.html#/fr/realtime).

---

## Licence

CyNAC utilise la [licence MIT](LICENSE). Les notices et copyrights tiers gardent
leurs conditions d’origine. CyNAC n’utilise aucun runtime Python, CUDA ou PyTorch.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.3](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/48208809c274b5b555663325e891bd58ecf72580/LICENSE) | Cœur requis ; backend Vulkan optionnel, encodages, MLP, Adam et EMA. |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Chargeur Vulkan via la cible optionnelle de CyNNL. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/blob/v1.4.309/LICENSE.md) | En-têtes pour la compilation Vulkan optionnelle. |
| [Slang](https://github.com/shader-slang/slang) | [MIT](https://github.com/shader-slang/slang/blob/v2026.23/LICENSE) | Compilateur de shaders à la génération ; conserver ses notices tierces. |
| [CyDoc reader 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/notices/CyDoc-LICENSE.txt) | Lecteur documentaire hors ligne, séparé du runtime C++. |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | MIT | Markdown, coloration et assemblage lors de la génération du manuel. |

Ce tableau est un index, pas un remplacement des textes complets. Conservez
les notices des dépendances avec les binaires/outils distribués et livrez le
dossier de documentation complet. Voir les [notices tierces](THIRD_PARTY_NOTICES.md).

## Références et liens

- [Manuel français](Documentation/Documentation.html#/fr/overview) · [English manual](Documentation/Documentation.html#/en/overview).
- [API publique](Documentation/Documentation.html#/fr/reference) · [Limites connues](VERSION.fr.md).
- [Dépôt](https://github.com/MrMybal/CyNAC) · [Suivi des problèmes](https://github.com/MrMybal/CyNAC/issues).
