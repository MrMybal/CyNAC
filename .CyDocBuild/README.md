# Documentation authoring

This workspace builds the English/French manual with **CyDoc reader 0.2.0**.
It is separate from the C++ library and its runtime. Node.js 22+ is required
only for generating documentation. The complete generated `Documentation/`
directory is committed and opens without Node.js or an HTTP server.

CyDoc 0.2.0 is not distributed through the npm registry. Use the official
[CyDoc source repository](https://github.com/MrMybal/CyDoc) and its integration
instructions. From a built checkout whose root `package.json` says `0.2.0`,
create its local package using `npm pack`. Install that archive here:

```sh
npm install --no-save --package-lock=false /path/to/cydoc-0.2.0.tgz
npm run build
npm run check
```

`run.mjs` rejects any other reader package version. Both commands regenerate
the export. Edit `manual/en/` and fully translate matching IDs/anchors in
`manual/fr/`, then regenerate. Do not edit compiled reader data. The generator
and package archive stay local under ignored `node_modules/` and `vendor/`.
Preserve the complete generated third-party notices when distributing the reader.

Keep working notes and verification reports under ignored `internal/`, outside
the public manual roots. The manual describes CyNAC integration and public APIs;
it does not contain build histories, authoring procedures or raw implementation
listings. The generated `Documentation/DocAI.md` is a separate agent sidecar.
