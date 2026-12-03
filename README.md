<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNAC">Repository</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNAC</strong><br><sub>Cy Neural Acoustic Caching</sub></td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>CyNAC 0.1.0</strong></a><br><strong>IN DEVELOPMENT</strong></p>
      <p><sub>C++20 source library<br>CPU · optional Vulkan 1.3+</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNAC</h1>

An engine-independent library that learns a compact 3D acoustic field and
returns parameters for your own audio or spatialization module. CyNAC uses
**CyNNL 0.3** for encoding, neural inference, Adam and EMA. These components
are neither duplicated nor modified.

> **IN DEVELOPMENT · 0.1.0**
>
> The CPU/Vulkan parameter pipeline is available. Worker inference is
> allocation-free since CyNNL 0.3, but neural queries stay **off the audio
> thread**. The lock-free reader consumes worker-prepared parameters. See the [version notes and known
> limitations](VERSION.md).

## Use CyNAC in your engine

Train from four-band acoustic ray samples, query source/listener pairs and pass
the resulting 16 floats to your DSP module. The output contains energy
transmission, RT60, wet energy in dB, apparent arrival direction and early
reflection delay. Your engine retains control of its device, audio callbacks
and DSP graph.

- **CPU core:** C++20, Vulkan-free headless build, online training, sanitization
  and `.cynac` serialization.
- **Vulkan adapter:** fused CyNNL inference, separate train/infer capacities,
  Slang query/resolve passes and asynchronous EMA weight readback.
- **Audio parameter reader:** SPSC double buffering and bounded reads without
  allocations, mutexes or reference-counted destruction.
- **Acoustic inputs:** four frequency bands, EDC/RT60 resolution, a diffuse
  triangle tracer with a BVH (CPU and GPU) and an analytical two-room/sliding-door
  simulator.
- **Examples:** parameter producer, latency benchmark, optional reference DSP,
  WAV comparisons and a PPM acoustic field.

The [offline manual](Documentation/Documentation.html#/en/overview) includes
integration examples, buffer layouts, thread contracts and the public API.
Clone/download the **full `Documentation/` directory** to open its HTML reader
locally. GitHub's file viewer does not run the manual's HTML scripts.

---

## Installation

CyNAC is distributed as source. The CPU build needs a C++20 compiler and CMake
3.23+. Node.js is not needed to build/use the library or read the exported
manual. Vulkan and Slang are optional.

### Get the source

Access to the source repositories is required. Place CyNNL next to CyNAC, or configure `CYNNL_DIR` explicitly:

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout 48208809c274b5b555663325e891bd58ecf72580
git clone https://github.com/MrMybal/CyNAC.git
cd CyNAC
```

### Build the headless CPU library

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release -DCYNAC_ENABLE_VULKAN=OFF -DCYNAC_ENABLE_DSP=OFF -DCYNAC_BUILD_EXAMPLES=ON
cmake --build build/cpu --config Release --parallel
ctest --test-dir build/cpu -C Release --output-on-failure
```

Run `cynac-parameters` from the build directory (`Release/` for
multi-configuration generators). Link `cynac::core` from your module. See
[CMake integration](Documentation/Documentation.html#/en/build/integration).

<details>
<summary>Vulkan and optional demonstration outputs</summary>

```sh
cmake -S . -B build/vk -DCMAKE_BUILD_TYPE=Release -DCYNAC_ENABLE_VULKAN=ON
cmake --build build/vk --config Release --parallel
ctest --test-dir build/vk -C Release --output-on-failure
```

This consumes `cynnl::vk` and its toolchain. Supply `CYNNL_SLANGC_PATH` for an
installed Slang compiler, or use CyNNL's official compiler fetch. Link
`cynac::vk`; keep the external device/context alive longer than the session and
complete its submissions before destruction.

With `CYNAC_ENABLE_DSP=ON`, `cynac-bench --dump-audio artifacts` exports four WAVs
and `acoustic_field.ppm`. `cynac-bench --gpu` uses GPU timestamps. Executable
paths depend on the selected CMake generator.

</details>

For GitHub Actions with a private CyNNL dependency, configure the repository
secret `CYNNL_READ_TOKEN` with read access to that dependency. The workflow
falls back to the automatic GitHub token when a separate credential is unnecessary.

## Parameter integration

A fresh network is initialized, not trained. Start with the complete
[parameter example](examples/parameters.cpp), which trains against the simulator
before calling `CpuNacSession::infer()`. Check each result/status before accessing
the session or consuming an output.

See the [16-float contract](Documentation/Documentation.html#/en/parameters),
[worker API](Documentation/Documentation.html#/en/cpu) and
[audio reader](Documentation/Documentation.html#/en/realtime).

---

## License

CyNAC uses the [MIT license](LICENSE). Third-party notices and copyrights retain
their original terms. No Python, CUDA or PyTorch runtime is used by CyNAC.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.3](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/48208809c274b5b555663325e891bd58ecf72580/LICENSE) | Required core; optional Vulkan backend, encodings, MLP, Adam and EMA. |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/vulkan-sdk-1.4.309.0/LICENSE.md) | Vulkan loader through the optional CyNNL target. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/blob/v1.4.309/LICENSE.md) | Headers for the optional Vulkan build. |
| [Slang](https://github.com/shader-slang/slang) | [MIT](https://github.com/shader-slang/slang/blob/v2026.23/LICENSE) | Build-time shader compiler; retain its component notices. |
| [CyDoc reader 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/notices/CyDoc-LICENSE.txt) | Offline documentation reader, separate from the C++ runtime. |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | MIT | Markdown, highlighting and bundling at documentation generation time. |

This table is an index, not a replacement for full license texts. Preserve
dependency notices with the binaries/tools you distribute and ship the complete
documentation directory. See [third-party notices](THIRD_PARTY_NOTICES.md).

## References and links

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel en français](Documentation/Documentation.html#/fr/overview).
- [Public API](Documentation/Documentation.html#/en/reference) · [Known limitations](VERSION.md).
- [Repository](https://github.com/MrMybal/CyNAC) · [Issue tracker](https://github.com/MrMybal/CyNAC/issues).
