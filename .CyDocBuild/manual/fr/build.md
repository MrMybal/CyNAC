---
id: build
title: Compiler et intégrer
description: Configurer le cœur C++20 headless ou activer l’adaptateur Vulkan.
section: Intégration
parent: overview
order: 10
kind: guide
sourceRevision: 1
---

## Prérequis {#requirements}

Utilisez CMake 3.23+ et un compilateur C++20. Placez les sources CyNNL 0.3 à
côté de CyNAC, ou renseignez `-DCYNNL_DIR=/chemin/vers/CyNNL`. Un paquet CyNNL
installé convient aussi avec `-DCYNAC_USE_INSTALLED_CYNNL=ON`
(`find_package(CyNNL 0.3 CONFIG)`). La révision d’intégration épinglée est
`48208809c274b5b555663325e891bd58ecf72580` (CyNNL 0.3.0).
Le projet ne contient aucune copie de l’implémentation neuronale de CyNNL.

La compilation CPU seule ne demande ni SDK Vulkan, ni Slang, ni Node.js, ni
Python. Sous Windows, utilisez un shell développeur Visual Studio pour les
presets Ninja.

## Compilation CPU {#cpu-build}


```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DCYNAC_ENABLE_VULKAN=OFF -DCYNAC_ENABLE_DSP=OFF -DCYNAC_BUILD_EXAMPLES=ON
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure
```


Lancez `cynac-parameters` depuis le dossier de compilation. Les générateurs
multi-configuration placent les exécutables dans `Release/` ; sélectionnez
`--config Release` à la compilation. Les presets `cpu-release`, `cpu-debug`,
`vk-release` et `vk-debug` utilisent Ninja et compilent dans `build/<preset>`.

## Intégrer le module consommateur {#integration}


```cmake
set(CYNAC_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNAC_ENABLE_DSP OFF CACHE BOOL "" FORCE)
set(CYNAC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNAC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(path/to/CyNAC)
target_link_libraries(your_parameter_module PRIVATE cynac::core)
```


L’alias `cynac::core` se lie à `cynnl::core`. L’alias optionnel `cynac::vk`
se lie aussi à `cynnl::vk`. Gardez votre DSP et votre implémentation audio
dans le module consommateur, auquel vous transmettez
[NacAcousticParams](doc:parameters).

## Installer et utiliser find_package {#install}

Installez d’abord CyNNL 0.3, puis configurez CyNAC avec
`-DCYNAC_USE_INSTALLED_CYNNL=ON` (qui active `CYNAC_INSTALL`) et lancez
`cmake --install`. Le paquet installe les en-têtes, les bibliothèques, le module
public `cynac.slang` (`share/cynac/slang`, exposé par `CYNAC_PUBLIC_SLANG_DIR`)
et `lib/cmake/CyNAC` :

```cmake
find_package(CyNAC 0.1 REQUIRED)   # trouve CyNNL 0.3 comme dépendance
target_link_libraries(your_parameter_module PRIVATE cynac::core)
if(CYNAC_VULKAN_ENABLED)
  target_link_libraries(your_parameter_module PRIVATE cynac::vk)
endif()
```

Les règles d’installation exigent un CyNNL installé : les cibles exportées ne
peuvent pas référencer un CyNNL compilé avec `add_subdirectory`.

## Options {#options}

| Option | Défaut | Signification |
| --- | --- | --- |
| CYNAC_ENABLE_VULKAN | ON | Compiler Vulkan/Slang ; OFF pour la CI headless |
| CYNAC_ENABLE_DSP | ON | Compiler le DSP de référence et le producteur WAV dans le cœur |
| CYNAC_BUILD_TESTS | ON | Compiler les tests CPU et les tests GPU optionnels |
| CYNAC_BUILD_BENCHMARKS | ON | Compiler cynac-bench |
| CYNAC_BUILD_EXAMPLES | OFF | Compiler le producteur autonome de paramètres |
| CYNAC_USE_INSTALLED_CYNNL | OFF | Utiliser `find_package(CyNNL 0.3)` au lieu de `CYNNL_DIR` |
| CYNAC_INSTALL | = CYNAC_USE_INSTALLED_CYNNL | Générer les règles d’installation et le paquet CyNAC |

## Compilation Vulkan {#vulkan-build}

Activez `CYNAC_ENABLE_VULKAN=ON` dans un dossier de compilation distinct.
CyNNL configure Vulkan-Headers, volk et Slang. Renseignez `CYNNL_SLANGC_PATH`
si Slang est installé, ou autorisez le téléchargement du compilateur officiel
par CyNNL. Utilisez Vulkan 1.3+ et respectez le
[contrat de durée de vie du périphérique et de la session](doc:vulkan#lifetime).
