# Wave-Field Software Renderer

Python wave-field renderer: software raster/compute pipeline, ray tracing, fusion charts, GPGPU benchmarks and the waveflow model.

> One repository, one subproject. Part of a fine-grained portfolio extracted
> from the WeaveSummer monorepo (source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`).

## What is in here

| Component | Files | Size |
|---|---:|---:|
| `(root)` | 13 | 302 KiB |
| `qcviz_rs` | 3 | 3 KiB |

16 files, 0.3 MiB.

## Quick start

```bash
git clone https://github.com/yuhang997613/wave-renderer.git
cd wave-renderer
python verify.py
```

## Verification

`python verify.py` checks every file hash in `PROVENANCE.json`, compiles the
Python sources and resolves README links. CI runs the same check.

## Provenance

Extracted from the WeaveSummer monorepo at commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`. Every file's
source path, source hash and export hash is recorded in `PROVENANCE.json`.

## License

MIT.
