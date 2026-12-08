# Third-party notices

CyNAC's own code is distributed under [MIT](LICENSE). Dependencies retain their
copyrights and original license terms.

## C++ library and optional GPU build

CyNNL 0.4 is consumed as a separate source dependency, not copied into CyNAC.
Its full MIT notice is also included in the documentation's
[notice directory](Documentation/DocData/assets/notices/CyNNL-LICENSE.txt).

The optional CyNNL Vulkan build uses volk (MIT), Vulkan-Headers (MIT/Apache-2.0
licensing as specified in its distribution) and the official Slang compiler
(MIT with additional component notices). volk and Vulkan-Headers are bundled in
CyNNL's `third_party/` directory; the Slang compiler is found or downloaded by
CyNNL's build configuration. This repository does not redistribute their
compiler/tool packages; retain the complete notices from those distributions
when packaging them or distributing linked dependencies.

## Offline documentation

The committed reader is generated with CyDoc **0.2.0**. Its
[full MIT license](Documentation/DocData/assets/notices/CyDoc-LICENSE.txt)
must remain with the complete Documentation directory.

Generation uses marked, PrismJS and esbuild. The source notice copies are in
`.CyDocBuild/assets/notices/` and are copied into the exported manual:

- [marked license](Documentation/DocData/assets/notices/marked-LICENSE.txt)
- [PrismJS license](Documentation/DocData/assets/notices/PrismJS-LICENSE.txt)
- [esbuild license](Documentation/DocData/assets/notices/esbuild-LICENSE.txt)

Node.js/npm and any tools used to build the CyDoc package are authoring
requirements, not CyNAC runtime dependencies. The exported manual uses classic
local scripts and does not require Node.js, a server, CDN or remote fonts.
No optional Three.js mesh reader is included in this manual.
