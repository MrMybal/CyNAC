---
id: build
title: Build and integrate
description: Configure a headless C++20 build or enable the Vulkan adapter.
section: Integration
parent: overview
order: 10
kind: guide
revision: 1
---

## Requirements {#requirements}

Use CMake 3.23+ and a C++20 compiler. Place the CyNNL 0.4 source checkout next
to CyNAC, or pass `-DCYNNL_DIR=/path/to/CyNNL`. An installed CyNNL package works
too with `-DCYNAC_USE_INSTALLED_CYNNL=ON` (`find_package(CyNNL 0.4 CONFIG)`).
The pinned integration revision is `4b3812b8ad0faa3276dbea9f70422735d066866f` (CyNNL 0.4.0). No copy of CyNNL's neural
implementation is included.

A CPU-only build needs no Vulkan SDK, Slang, Node.js or Python. On Windows,
use a Visual Studio Developer shell when building with the Ninja presets.

## CPU build {#cpu-build}


```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DCYNAC_ENABLE_VULKAN=OFF -DCYNAC_ENABLE_DSP=OFF -DCYNAC_BUILD_EXAMPLES=ON
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure
```


Run `cynac-parameters` from the build directory. Multi-configuration generators
place executables under `Release/`; select `--config Release` when building.
The `cpu-release`, `cpu-debug`, `vk-release` and `vk-debug` CMake presets use
Ninja and build into `build/<preset>`.

## Integrate a consuming module {#integration}


```cmake
set(CYNAC_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNAC_ENABLE_DSP OFF CACHE BOOL "" FORCE)
set(CYNAC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNAC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
add_subdirectory(path/to/CyNAC)
target_link_libraries(your_parameter_module PRIVATE cynac::core)
```


The `cynac::core` alias links to `cynnl::core`. The optional `cynac::vk`
alias also links to `cynnl::vk`. Keep your audio/DSP implementation in the
consuming module and pass it [NacAcousticParams](doc:parameters).

## Install and find_package {#install}

Install CyNNL 0.4 first, then configure CyNAC against it with
`-DCYNAC_USE_INSTALLED_CYNNL=ON` (which enables `CYNAC_INSTALL`) and run
`cmake --install`. The package installs the headers, the libraries, the public
`cynac.slang` module (`share/cynac/slang`, exposed as `CYNAC_PUBLIC_SLANG_DIR`)
and `lib/cmake/CyNAC`:

```cmake
find_package(CyNAC 0.1 REQUIRED)   # finds CyNNL 0.4 as a dependency
target_link_libraries(your_parameter_module PRIVATE cynac::core)
if(CYNAC_VULKAN_ENABLED)
  target_link_libraries(your_parameter_module PRIVATE cynac::vk)
endif()
```

Install rules need an installed CyNNL: exported targets cannot reference a CyNNL
built with `add_subdirectory`.

## Options {#options}

| Option | Default | Meaning |
| --- | --- | --- |
| CYNAC_ENABLE_VULKAN | ON | Build Vulkan/Slang support; set OFF for headless CI |
| CYNAC_ENABLE_DSP | ON | Compile reference DSP and WAV writer in the core |
| CYNAC_BUILD_TESTS | ON | Build CPU tests and optional GPU tests |
| CYNAC_BUILD_BENCHMARKS | ON | Build cynac-bench |
| CYNAC_BUILD_EXAMPLES | OFF | Build the standalone parameter producer |
| CYNAC_USE_INSTALLED_CYNNL | OFF | Use `find_package(CyNNL 0.4)` instead of `CYNNL_DIR` |
| CYNAC_INSTALL | = CYNAC_USE_INSTALLED_CYNNL | Generate install rules and the CyNAC package |

## Vulkan build {#vulkan-build}

Enable `CYNAC_ENABLE_VULKAN=ON` in a separate build directory. CyNNL configures
Vulkan-Headers, volk and the Slang compiler. Set `CYNNL_SLANGC_PATH` when you
already have Slang, or allow CyNNL's official prebuilt compiler download.
Use Vulkan 1.3+ and follow the [device/session lifetime contract](doc:vulkan#lifetime).
