# Layout — Wave-Field Software Renderer

Complete inventory of the checkout: what each file is, how big it is, whether it
runs, and what it writes. Sizes and line counts were measured in this checkout
(CPython 3.13.5); they include no generated files.

## 1. Tree

```
wave-renderer/
├── README.md                                    rewritten (see §6)
├── PROVENANCE.json                4,758 B   122 lines   16-file export manifest (do not edit)
├── LICENSE                        1,090 B    21 lines   MIT, "Copyright (c) 2026 Weave Summer"
├── Makefile                          28 B     2 lines   verify target only
├── verify.py                      4,108 B   116 lines   self-check: hashes + compile + links
├── .gitattributes                   145 B     7 lines   `* -text`, binary suffixes
├── .gitignore                       136 B    13 lines   __pycache__, /out/, venv, caches
│
├── .github/workflows/ci.yml         285 B    12 lines   verify on push/PR
├── docs/
│   ├── ARCHITECTURE.md                          system design (this pass)
│   ├── REVIEW.md                                deep review (this pass)
│   └── LAYOUT.md                                this file
│
├── weave_render.py               40,686 B  1,037 lines   L1 · 2D wave-field pipeline      ✅ runs
├── weave_rt_render.py            57,241 B  1,392 lines   L2 · ray tracer + BVH            ✅ runs
├── weave_fusion_render.py        37,450 B    893 lines   L3 · heat+wave fusion tracer     ⚠️ needs word2wave
├── weave_visual_reason.py        27,156 B    690 lines   L3 · attention / reasoning       ⚠️ needs word2wave
├── weave_render_pipeline_v2.py   24,787 B    603 lines   L4 · adaptive/foveated/delta     ⚠️ needs fusion
├── weave_render_benchmark.py     13,369 B    289 lines   L4 · fusion benchmark suite      ⚠️ needs fusion + PCU
├── weave_fusion_charts.py        10,567 B    253 lines   chart script (import side effect) ⚠️ writes charts/
├── weave_gaming_perf.py          24,410 B    487 lines   gaming FPS/power model           ⚠️ needs weave_multidomain_crane
├── fix_watt.py                      330 B      7 lines   one-off cru_watt.v patcher       ❌ target file absent
│
├── benchmarks/
│   ├── weave_gpgpu_benchmark.py  25,628 B    643 lines   analytical roofline model        ✅ runs
│   ├── watt_llm.py               18,196 B    516 lines   Q8.8 WATT-LLM + self-test        ✅ runs
│   ├── waveflow.py               25,810 B    882 lines   torch wave model                 ⚠️ needs torch + neurocognitive
│   └── run_qcviz.py               3,901 B     88 lines   circuit → Rust SVG chain         ⚠️ needs truecore + qcviz-render.exe
│
└── qcviz_rs/out/
    ├── circuit_bell.spec.txt         166 B      7 lines   input spec for the Rust renderer
    ├── circuit_wave.spec.txt         308 B     14 lines   input spec for the Rust renderer
    └── viewer.html                 2,395 B     26 lines   self-contained SVG viewer (artifact)
```

Totals: **16** provenance-tracked files / **312,400 B**; **14** Python files
(13 outside `verify.py`); **7,780** lines of Python outside `verify.py`.

## 2. File roles

| File | Role | Public surface | Imports | Writes |
|---|---|---|---|---|
| `weave_render.py` | 2D wave-field decoder / pass stack / post FX / stats | `Weave_render`, `RenderConfig`, `RenderStats`, `RENDER_PASSES`, `COLOR_SPACES`, `LOD_LEVELS`, `RESOLUTION_PRESETS`, `AA_MODES`, `FORMAT_LIST`, `format_report`, `format_resolution_ladder` | stdlib only | nothing |
| `weave_rt_render.py` | CPU ray tracer, BVH, materials, comparison harness | `Vec3`, `Ray`, `AABB`, `Material`, `Hittable`, `BVHNode`, `Camera`, `Scene`, `RayTracer`, `RTQuality`, `RayMode`, `RTStats`, `RTComparer`, `format_rt_results` | stdlib, `numpy`, `weave_render` | nothing |
| `weave_fusion_render.py` | heat/wave fusion integrator + mode/quality grid | `FusionMode`, `FusionQuality`, `HeatWaveState`, `BayesianWaveField`, `HeatWavePathTracer`, `FusionRenderer`, `format_fusion_results` | `numpy`, `weave_render`, `weave_rt_render`, `weave_visual_reason`, `pcu_wavefield_accel` (guarded) | nothing |
| `weave_visual_reason.py` | patch attention, feature pyramid, text-conditioned reasoning | `VisualReasonConfig`, `AttentionMap`, `WaveAttention`, `VisualFeatureExtractor`, `VisualReasoner`, `format_reason_report` | `numpy`, `word2wave`, `wave_train`, `crane_v3`, `weave_render` | nothing |
| `weave_render_pipeline_v2.py` | adaptive sampling, foveation, delta re-render | `AdaptiveSampler`, `FoveatedRenderer`, `FrameBuffer`, `UnifiedRenderPipeline`, `format_pipeline_report` | `numpy`, `weave_render`, `weave_rt_render`, `weave_fusion_render` | nothing |
| `weave_render_benchmark.py` | PCU / fusion / quality / adaptive / end-to-end benches | `bench_*`, `main` | `numpy`, fusion, `pcu_wavefield_accel`, pipeline v2 | nothing |
| `weave_fusion_charts.py` | four matplotlib figures for the fusion story | none (script) | `matplotlib`, `numpy` | `charts/*.png` **at import** |
| `weave_gaming_perf.py` | GPU vs Weave FPS/power/cost roofline + report | `GamingGPU`, `WeaveConfig`, `GameWL`, `gpu_fps`, `weave_fps`, `gen_charts`, `gen_report` | `numpy`, `matplotlib`, `weave_multidomain_crane` | `weave_gaming_perf.txt` + 4 PNGs |
| `fix_watt.py` | rewrite one line of `cru_watt.v` in cwd | none | stdlib | overwrites `./cru_watt.v` |
| `benchmarks/weave_gpgpu_benchmark.py` | 9 devices × 8 workloads roofline | `HardwareSpec`, `HARDWARE_DB`, `WorkloadSpec`, `WORKLOADS`, `estimate_runtime`, `main` | stdlib | nothing |
| `benchmarks/watt_llm.py` | Q8.8 fixed-point WATT LLM, self-test, H100 compare | `wconv`, `watt`, `wpool`, `WATTConfig`, `WATTBlock`, `WATTLLM`, `self_test`, `benchmark_watt_llm`, `compare_with_h100` | stdlib | nothing |
| `benchmarks/waveflow.py` | torch Wave/TF-style focused-wave model + visualiser | `WaveConfig`, `WaveFlowModel`, `AttentionWave`, `FrequencyWave`, `NeurocognitiveWave`, `WaveVisualizer`, `create_sample_data` | `torch`, `numpy`, `matplotlib`, `neurocognitive.*` | `*.png` in cwd via `plt.savefig` |
| `benchmarks/run_qcviz.py` | builds spec files, shells out to the Rust SVG renderer | `main` | stdlib; lazily `truecore`, `qbase`, `circuits` | `qcviz_rs/out/*` |
| `verify.py` | self-check | `main` | stdlib | temp `.pyc` only (cleaned up) |

## 3. Entry points

Every file is a **script first**: `if __name__ == "__main__":` runs a
self-checking demo that prints `[PASS]` and exits 0 (or raises).

| Command | What it does | Time here | Exit |
|---|---|---|:--:|
| `python verify.py` | hash + compile + link checks | <1 s | 0 |
| `python weave_render.py` | 5 formats, timed frame, passes, post FX, LOD ladder, VRR, 10-step resolution ladder to 8K, 9-way AA table, 100-frame bench, quality score | 9.65 s | 0 |
| `python weave_rt_render.py` | 2 scenes, 2 integrators, 6-row mode grid, 2D ladder, two deep compares | 27.66 s | 0 |
| `python benchmarks/weave_gpgpu_benchmark.py` | roofline tables + key findings | 0.61 s | 0 |
| `python benchmarks/watt_llm.py` | 7 self-test asserts + inference bench (needs UTF-8 console) | 0.87 s | 0 / 1 |
| `python weave_fusion_render.py` | fusion demo | — | 1 (import) |
| `python weave_render_pipeline_v2.py` | adaptive/foveated/delta demo | — | 1 (import) |
| `python weave_render_benchmark.py` | full fusion benchmark | — | 1 (import) |
| `python weave_fusion_charts.py` | writes 4 PNGs | — | 0 (needs matplotlib) |
| `python weave_visual_reason.py` | reasoning demo | — | 1 (import) |
| `python weave_gaming_perf.py` | writes report + charts | — | 1 (import) |
| `python benchmarks/waveflow.py` | torch training demo | — | 1 (import) |
| `python benchmarks/run_qcviz.py` | circuit → SVG chain | — | 1 (missing deps) |
| `python fix_watt.py` | patches `cru_watt.v` in cwd | — | 1 (`FileNotFoundError`) |

## 4. Generated and ignored artifacts

| Path | Produced by | Ignored? |
|---|---|---|
| `__pycache__/`, `benchmarks/__pycache__/` | any import | yes (`.gitignore`) |
| `charts/*.png` | importing/running `weave_fusion_charts.py` | **no** — untracked, pollutes `git status` |
| `weave_gaming_perf.txt`, `weave_gaming_perf*.png` | `python weave_gaming_perf.py` | **no** |
| `qcviz_rs/out/*.svg` | `benchmarks/run_qcviz.py` | **no** (`/out/` only matches repo-root `out/`) |
| `*.png` in cwd | `benchmarks/waveflow.py` (`attention_*.png`, `wave_state_*.png`, `training_history_*.png`) | **no** |
| `/target/` | the absent Rust crate | yes |

`.gitignore` patterns are: `__pycache__/`, `*.py[cod]`, `.pytest_cache/`,
`.ruff_cache/`, `.mypy_cache/`, `.venv/`, `venv/`, `/build/`, `/dist/`, `/out/`,
`*.log`, `/target/`, `.DS_Store`.

## 5. Naming conventions

- **Modules:** `weave_<domain>[_<variant>].py`; benchmarks live under
  `benchmarks/` and drop the prefix (`watt_llm.py`, `waveflow.py`).
- **Layers by number:** `weave_render` (2D) → `weave_rt_render` (3D) →
  `weave_fusion_render` / `weave_visual_reason` (fusion) →
  `weave_render_pipeline_v2` (orchestration).
- **QIS opcodes:** `Q-OP.*` for transform/quantise ops, `W*` for wave ops
  (`WPOOL`, `WMIX`, `WATT`, `WOP.WCONV`).
- **Docs/comments are bilingual:** console tables and comments use Chinese
  headings (`格式`, `分辨率`, `模式`) mixed with English identifiers. Any tooling
  that captures stdout must tolerate UTF-8 (F2 in
  [REVIEW.md](REVIEW.md)).
- **Reports:** `list[dict]` + `format_*(…) -> str`; no schema, no versioning.

## 6. What this pass changed

Only documentation, the Makefile and CI — no Python source, no manifest:

| File | Change |
|---|---|
| `README.md` | rewritten: what/why, pipeline diagrams, verified quick start with exit codes, measured results, applications, limitations, provenance |
| `docs/ARCHITECTURE.md` | was a 3-line placeholder → module layers, `psi` contract, pass registry, integrators, buffers, threading, extension points, CI |
| `docs/REVIEW.md` | new: 19 findings, evidence ledger, dependency survey, test-coverage reality, recommendations |
| `docs/LAYOUT.md` | new: this inventory |
| `Makefile` | `verify` only → `help`, `verify`, `smoke`, `demo`, `bench`, `clean` |
| `.github/workflows/ci.yml` | verify only → verify + import smoke (no demos, no network beyond numpy) |

`PROVENANCE.json` was read, never written. Its 16 hashes still verify (E1 in
[REVIEW.md](REVIEW.md)).
