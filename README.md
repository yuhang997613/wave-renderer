# Wave-Field Software Renderer

[![CI](https://github.com/yuhang997613/wave-renderer/actions/workflows/ci.yml/badge.svg)](https://github.com/yuhang997613/wave-renderer/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A pure-Python **wave-field** rendering stack: a scalar field (`psi`) is decoded,
smoothed, shaded through named render passes, post-processed and written to a
swappable frame buffer — plus a CPU ray tracer, a heat/wave fusion tracer and a
set of hardware-performance models.

> One repository, one subproject — part of the [open research portfolio](https://github.com/yuhang997613/research-portfolio). Extracted from the WeaveSummer monorepo at
> source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`. Every exported file
> and its SHA-256 is recorded in [PROVENANCE.json](PROVENANCE.json).

- **Status:** research / portfolio artifact — self-checking demo scripts, no
  packaging, no unit-test framework, no image-file output.
- **Verified:** `python verify.py` exits 0 on Python 3.13.5 (Windows, numpy
  2.1.3). Of the eight root `weave_*.py` modules only `weave_render` and
  `weave_rt_render` are usable standalone; five raise `ModuleNotFoundError` on
  import and `weave_fusion_charts` only draws figures (and writes them into the
  checkout at import). See [Limitations](#limitations).
- **Docs:** [Architecture](docs/ARCHITECTURE.md) ·
  [Review](docs/REVIEW.md) · [Layout](docs/LAYOUT.md)

---

## What it is

The repository implements one idea in several guises: **render by manipulating a
wave field**, not by shading triangles.

| Layer | Idea | Where |
|---|---|---|
| 2D raster/compute | a pixel buffer *is* a complex amplitude field; "decoding" is a wavelet/quantum-transform op stream | `weave_render.py` |
| 3D ray tracing | the same field idea applied per ray: Whitted, Monte-Carlo path tracing, AO, all over a BVH | `weave_rt_render.py` |
| Fusion | heat state + wave state traced together, fused by coherence, steered by a text-conditioned attention map | `weave_fusion_render.py` |
| Adaptive pipeline | tile-importance sampling, foveated multi-resolution, delta re-render | `weave_render_pipeline_v2.py` |
| Reasoning | cross-attention over patch tokens, rendered back as a heat map | `weave_visual_reason.py` |
| Models/benchmarks | analytical GPGPU roofline, WATT-LLM fixed-point inference, gaming FPS/power models | `benchmarks/`, `weave_gaming_perf.py` |

Every operation is emitted as a **QIS instruction** (`Q-OP.QWT`, `WOP.WCONV`,
`WPOOL`, `WATT`, `WMIX`, `Q-OP.QQT`, `Q-OP.QRN`). The Python code is the
reference interpreter of that stream; `to_qis()` prints the stream so it can be
handed to an accelerator or simulator.

## Why it exists

1. **One uniform interface for very different inputs.** JPEG, PNG, H.264, OBJ,
   glTF, SVG, font outlines, screen surfaces and raw `psi` all reduce to the same
   `RenderConfig` + `RenderStats` pair, so cost models and ladders are comparable
   across formats (`weave_render.py`, `FORMAT_LIST`).
2. **A reference for a proposed accelerator.** The QIS op stream, the LOD ladder,
   the VRR/frame-pacing model and the GPGPU roofline exist to answer "what would
   this cost on the ZEUS PCU array?" without fabricating timing numbers
   (`benchmarks/weave_gpgpu_benchmark.py` is explicit that it is an analytical
   model, not a measurement).
3. **A test bed for rendering techniques.** Adaptive sampling, foveation, delta
   rendering, fusion integrators and attention-guided scattering are cheap to
   prototype when a "pixel" is a Python float.

## Pipeline

### 2D wave-field path (`weave_render.py`)

```
source (bytes | list | dict | None)   fmt = jpeg|png|h264|obj|gltf|svg|curve|font|screen|psi
        │
        ▼  _decode()          emits Q-OP.QWT / Q-OP.QQT / WOP.WCONV / WPOOL / WATT / WMIX
   psi: List[float], length W*H, nominal range 0..1
        │
        ▼  _smooth()          WOP.WCONV gaussian
        ▼  execute_all_passes()  geometry → lighting → post_fx → tone_map → composite
        ▼  post_process()     bloom → tonemap(ACES/Reinhard/Filmic/linear) → gamma
        │                      → saturation → contrast → vignette → motion-blur/sharpen flags
        ▼  _output()          Q-OP.QRN quantise, push to frame_buffers[current], swap
   image surface: double or triple buffered psi  →  to_qis() / to_json() / to_screen() / stats
```

### 3D path (`weave_rt_render.py`)

```
Scene (spheres/triangles/meshes/disks + Material)  →  BVHNode (median split, AABB culling)
        │
Camera.get_ray(u, v)  (pinhole + optional thin-lens aperture)
        │
RayTracer.trace_pixel()  ── mode ──►  _whitted      (reflection/refraction, depth-limited)
        │                     ├─────►  _path_trace   (Russian roulette after bounce 3)
        │                     └─────►  _ao           (hemisphere sampling, 2.0 max distance)
        ▼
np.float64 (H, W, 3)  →  RTStats / RTComparer reports  (rays/s, hit rate, px/s ladders)
```

Fusion (`weave_fusion_render.py`) replaces the RGB payload with a `HeatWaveState`
(heat, phase, amplitude, coherence, Bayesian prior, Crane attention, interference)
and fuses the two buffers by coherence weight.

## Feature surface

| Feature | Symbol | Module | Runs here |
|---|---|---|:--:|
| Format-agnostic decode → QIS ops | `Weave_render._decode`, `FORMAT_LIST` | `weave_render.py` | ✅ |
| Named render passes + cost model | `RENDER_PASSES`, `RenderPass`, `Weave_render.execute_pass` | `weave_render.py` | ✅ |
| Post FX (bloom, ACES/Reinhard/Filmic, gamma, saturation, contrast, vignette) | `PostProcessConfig`, `post_process` | `weave_render.py` | ✅ |
| LOD ladder + auto-LOD from frame times | `LOD_LEVELS`, `set_lod`, `auto_lod`, `lod_ladder` | `weave_render.py` | ✅ |
| Color-space conversion (sRGB/DisplayP3/AdobeRGB/BT.2020/BT.2100/ACEScg/Linear) | `COLOR_SPACES`, `convert_color_space` | `weave_render.py` | ✅ |
| VRR / frame pacing model | `simulate_vrr`, `frame_pacing_stats` | `weave_render.py` | ✅ |
| Double/triple buffering + buffer stats | `_init_buffers`, `_swap_buffers`, `buffer_usage` | `weave_render.py` | ✅ |
| Resolution ladder, AA comparison, bandwidth/fill-rate estimates | `render_resolution_ladder`, `render_aa_comparison`, `estimate_*` | `weave_render.py` | ✅ |
| BVH-accelerated ray tracing (Whitted) | `Scene`, `BVHNode`, `RayTracer._whitted` | `weave_rt_render.py` | ✅ |
| Monte-Carlo path tracing with RR | `RayTracer._path_trace` | `weave_rt_render.py` | ✅ |
| Ambient occlusion integrator | `RayTracer._ao` | `weave_rt_render.py` | ✅ |
| Material system (metal/glass/diffuse/light, Schlick Fresnel, IOR) | `Material` | `weave_rt_render.py` | ✅ |
| Scene presets (three spheres, Cornell box, 20-sphere complex) | `Scene.three_spheres`, `Scene.cornell_box`, `Scene.complex_scene` | `weave_rt_render.py` | ✅ |
| 2D-vs-3D comparison harness | `RTComparer` | `weave_rt_render.py` | ✅ |
| Heat+wave fusion tracer | `HeatWavePathTracer`, `FusionMode`, `FusionQuality` | `weave_fusion_render.py` | ⚠️ |
| Bayesian wave-field prior | `BayesianWaveField` | `weave_fusion_render.py` | ⚠️ |
| Text-conditioned visual reasoning / attention maps | `VisualReasoner`, `WaveAttention`, `AttentionMap` | `weave_visual_reason.py` | ⚠️ |
| Adaptive / foveated / delta pipeline | `AdaptiveSampler`, `FoveatedRenderer`, `FrameBuffer`, `UnifiedRenderPipeline` | `weave_render_pipeline_v2.py` | ⚠️ |
| Fusion benchmark suite | `bench_*`, `main` | `weave_render_benchmark.py` | ⚠️ |
| Comparison charts (PNG) | module-level matplotlib script | `weave_fusion_charts.py` | ⚠️ |
| Gaming FPS/power model | `GamingGPU`, `WeaveConfig`, `gen_charts`, `gen_report` | `weave_gaming_perf.py` | ⚠️ |
| GPGPU roofline model | `HARDWARE_DB`, `estimate_runtime` | `benchmarks/weave_gpgpu_benchmark.py` | ✅ |
| WATT-LLM Q8.8 inference + self-test | `WATTLLM`, `WATTBlock`, `wconv/watt/wpool`, `self_test` | `benchmarks/watt_llm.py` | ✅ |
| WaveFlow torch model | `WaveFlowModel`, `AttentionWave`, `FrequencyWave` | `benchmarks/waveflow.py` | ⚠️ |
| Quantum-circuit → Rust SVG chain | `main` | `benchmarks/run_qcviz.py` | ⚠️ |

✅ runs in this checkout · ⚠️ needs a package or binary that is not in this repo,
or is a script with side effects — see [Limitations](#limitations).

## Quick start

No installation, no packaging, no third-party dependency for the core 2D engine.
Tested with CPython 3.13.5 only; `numpy` is needed for the ray tracer and the
models.

```bash
git clone https://github.com/yuhang997613/wave-renderer.git
cd wave-renderer
python verify.py
```

Verified output (Python 3.13.5, Windows, exit code 0):

```
ok   provenance
ok   python-compile
ok   readme-links
PASS
```

Import smoke — the modules that are self-contained, exit code 0:

```bash
python -c "import weave_render, weave_rt_render, benchmarks.weave_gpgpu_benchmark, benchmarks.watt_llm; print('import-smoke OK')"
```

```
import-smoke OK
```

Render a frame with the ray tracer (exit code 0):

```bash
python -c "from weave_rt_render import Scene, RayTracer, RTQuality; s=Scene.three_spheres(); t=RayTracer(s, RTQuality.DRAFT); img=t.render(80,45); print('image', img.shape, 'rays', t.stats['total_rays'])"
```

```
image (45, 80, 3) rays 7599
```

The ray count moves by a few between runs: `trace_pixel` jitters samples through
the unseeded global RNG, so the number of reflection bounces varies. 3,600 of
those rays are the primary samples (one per pixel); the rest are bounces.

`img` is a `numpy.float64` array of linear RGB, `(H, W, 3)`. There is **no
built-in image writer** — the repo writes PNG only through matplotlib chart
scripts. To inspect pixels you must serialise the array yourself; the review did
this out-of-tree with a stdlib `zlib` PNG writer and confirmed both engines
produce real images (three shaded spheres on a ground plane for the ray tracer; a
16-pixel checker through the pass stack for the wave field).

Preview the 2D field as ASCII (exit code 0):

```bash
python -c "from weave_render import Weave_render; r=Weave_render(48,12); r.psi=r.post_process(r._generate_psi('checker')); print(r.to_screen())"
```

```
                ****************
                ****************
                ... (12 rows)
```

Run the self-checking demos (both exit 0; ~10 s and ~28 s):

```bash
python weave_render.py
python weave_rt_render.py      # ~28 s, builds BVHs, runs 6 RT modes and 2 deep compares
```

Run the bounded benchmarks used below:

```bash
python benchmarks/weave_gpgpu_benchmark.py     # analytical, no numpy, ~0.6 s
PYTHONIOENCODING=utf-8 python benchmarks/watt_llm.py   # self-test + benchmark, ~0.9 s
```

## Verified results

All numbers below were produced by commands run in this checkout on **one**
machine: Windows 10/11, Python 3.13.5 (Anaconda, 64-bit), numpy 2.1.3,
matplotlib 3.10.0, no GPU. They are wall-clock measurements of a Python
interpreter, not projections. Ray counts and timings vary by a few percent
between runs (unseeded RNG, no warm-up, single frame).

| Command | Exit | Measured |
|---|:--:|---|
| `python verify.py` | 0 | 3 checks passed (provenance, compile, README links) |
| import smoke (4 modules) | 0 | `import-smoke OK` |
| 160×90 Whitted, `RTQuality.DRAFT` | 0 | 577 ms · 30,403 rays · 19,990 hits · PNG 3,688 B |
| 160×90 wave field, 13 QIS ops, passes + post | 0 | 11 ms · PNG 2,283 B |
| `python weave_render.py` | 0 | 9.65 s end-to-end; 1080p passes 346.7 ms + post 686.3 ms per frame |
| `python weave_rt_render.py` | 0 | 27.66 s; whitted 0.03 MRays/s, path trace 0.01 MRays/s |
| `python benchmarks/weave_gpgpu_benchmark.py` | 0 | 0.61 s, 252 lines, 9 devices × 8 workloads |
| `PYTHONIOENCODING=utf-8 python benchmarks/watt_llm.py` | 0 | 0.87 s; 18,880 Q8.8 params; 142 tok/s decode (Python CPU) |
| `python benchmarks/watt_llm.py` (cp936 console) | 1 | `UnicodeEncodeError: 'gbk' codec can't encode character '\xb2'` |

## Benchmarks

| Workload | Setting | Result |
|---|---|---|
| 2D `render()` (decode+smooth+output only) | 1920×1080, 100 frames | 8.22 ms/frame · 121.6 FPS · 252 MP/s · 4.04 Gbps |
| 2D full passes + post | 1920×1080, single frame | 1.04 s/frame (passes 0.35 s, post 0.69 s) |
| 2D LOD ladder | 1080p, `ultra`→`min` | 113.7 / 114.0 / 147.6 / 105.6 / 121.0 FPS — **not monotonic**; LOD does not resize the 2D field (see review F8) |
| Resolution ladder | 240p → 8K | 218.5 FPS @240p … 8.9 FPS @8K; 8K allocates a 33.2 M-element list |
| Whitted RT | 200×112, DRAFT | 47,191 rays in 0.910 s (0.05 MRays/s) |
| Path trace | 160×90, LOW (4 spp, depth 8) | 4.91 s |
| AO | 160×90, LOW | 5.79 s |
| WATT-LLM Q8.8 | 6 layers, d=16, vocab 256, seq 8 | 6.56 ms avg latency; 18,880 params = 36.9 KB |
| GPGPU model | ZEUS PC 65,536 PCU vs i9/4090/H100 | analytical only: "320× vs i9, 17.8× vs RTX 4090, 24.6× vs H100" for SGEMM N=2048 |

The GPGPU and gaming numbers are **model output**, not measurements: see the
`[NOTE]` the benchmark prints itself. Treat them as design-space arithmetic.

## Applications

- **Reference implementation / ISA test vector generator** for the Wave-PCU
  pipeline: the QIS op stream is small enough to diff between versions.
- **Teaching and prototyping ray tracing** — a readable Whitted + path tracer in
  ~1.4 kLOC with BVH, materials, and a comparison harness.
- **Cost modelling** — bandwidth, fill-rate, pass-cost, GOPs/frame and VRR
  arithmetic for a resolution/AA/LOD/color-space matrix, without a GPU.
- **Quantized transformer experiments** — `benchmarks/watt_llm.py` is a
  self-contained Q8.8 attention/conv/pool LLM with asserts.
- **Roofline studies** — `benchmarks/weave_gpgpu_benchmark.py` compares 8
  workloads across 9 CPU/GPU/PCU configurations.

It is **not** suitable as a production renderer: no threads, no SIMD, no image
I/O, and the fusion/reasoning layers do not import without their sibling
packages.

## Limitations

1. **Five of eight renderer modules do not import here.** `weave_fusion_render`,
   `weave_visual_reason`, `weave_render_pipeline_v2`, `weave_render_benchmark`,
   `weave_gaming_perf` need `word2wave`, `wave_train`, `crane_v3`,
   `pcu_wavefield_accel`, `weave_multidomain_crane`; `benchmarks/waveflow.py`
   needs `torch` + `neurocognitive.*`; `benchmarks/run_qcviz.py` needs the
   `qcviz-render` Rust binary. `python verify.py` still passes because it only
   compiles, never imports. Full inventory in [docs/LAYOUT.md](docs/LAYOUT.md).
2. **Single-threaded.** No `threading`, `multiprocessing`, `asyncio` or worker
   pool anywhere; ray tracing is a nested Python loop (0.03 MRays/s).
3. **No image output.** Pixels live in `list[float]` / `np.ndarray` / QIS text.
   The only file writers are the chart scripts (`weave_fusion_charts.py`,
   `weave_gaming_perf.py`, `benchmarks/waveflow.py`) and `benchmarks/run_qcviz.py`
   for its spec/SVG artifacts.
4. **Windows console encoding.** `benchmarks/watt_llm.py` prints `²` and crashes
   on a cp936/cp1252 console; set `PYTHONIOENCODING=utf-8`.
5. **`weave_fusion_charts.py` writes into the repo at import time** (`charts/`).
6. **No tests.** `verify.py` is a hash/compile/link check; the only assertions are
   inside `benchmarks/watt_llm.py::self_test`. Several statistical outputs are
   demonstrably wrong (hit-rate > 100 %, AA score ordering); see
   [docs/REVIEW.md](docs/REVIEW.md).
7. **No packaging.** No `pyproject.toml`, no `setup.py`, no dependency pins
   beyond this README.

## Provenance

`PROVENANCE.json` lists **16 files / 312,400 bytes** with `source_path`,
`source_sha256` and export `sha256` for each. `python verify.py` re-hashes every
listed file (line endings normalised to LF for text suffixes), so any post-export
edit to a provenance-tracked file fails the build. The files added *after* export
(`README.md`, `verify.py`, `Makefile`, `docs/`, `.github/`, `LICENSE`,
`.gitignore`, `.gitattributes`) are deliberately outside the manifest.

8 of 16 export hashes differ from their recorded source hash — all four
`benchmarks/*` files (each carries an export-time `sys.path` shim for its new
depth) plus `fix_watt.py` and the three `qcviz_rs/out/*` artifacts. Their bytes
still match the export hash exactly; see [docs/REVIEW.md](docs/REVIEW.md) F15.

## License

MIT — see [LICENSE](LICENSE).
