# Architecture — Wave-Field Software Renderer

This document describes how the pieces fit, the data that crosses each boundary,
the threading model (there is none), and the exact extension points. It reflects
the code as exported in this repository, not the parent monorepo.

Verified against commit `0b0ceb9` (export of WeaveSummer
`a68ec4a0...`) on CPython 3.13.5 / Windows. See
[REVIEW.md](REVIEW.md) for defects and [LAYOUT.md](LAYOUT.md) for the file map.

---

## 1. The one shared abstraction: `psi`

Everything in the 2D stack is a **wave field**, `psi`: a flat sequence of scalars
in row-major order, index `y * W + x`, nominal amplitude range `0.0 .. 1.0`.

| Property | Value | Source |
|---|---|---|
| Type | `list[float]` | `Weave_render._to_psi`, `_generate_psi` |
| Length | `W * H` | `Weave_render.pixels` |
| Index | `y * W + x` | `_generate_psi`, `to_screen`, `post_process` vignette |
| Range in 2D path | `0.0 .. 1.0` (models may exceed; `post_process` does not clamp) | `_generate_psi`, `_decode` |
| Range in RT path | `0.0 .. 50.0`, clamped per sample | `RayTracer._whitted`, `_path_trace` |
| Range in fusion path | `0.0 .. 50.0`, clamped after fusion | `HeatWavePathTracer._fuse_heat_wave` |

The 3D layers use their own typed buffers and only convert to `psi` at the edge
(`RayTracer.render_to_psi`, `HeatWavePathTracer.to_psi`) so a 2D consumer can
reuse an RT frame as an input field.

## 2. Module layers

```
                    ┌──────────────────────────────┐
                    │  verify.py  (hash/compile)   │   no imports of the stack
                    └──────────────────────────────┘

  demos/benches     weave_render.py      weave_rt_render.py      weave_fusion_charts.py
  (not importable)  weave_render_benchmark.py  weave_gaming_perf.py
                    weave_render_pipeline_v2.py  benchmarks/*

  ── dependency direction (imports point down) ───────────────────────────────

  layer 4  weave_render_pipeline_v2.py   UnifiedRenderPipeline
             │  (needs numpy + fusion)
  layer 3  weave_fusion_render.py        HeatWavePathTracer, FusionRenderer
             │  (needs numpy + weave_visual_reason + pcu_wavefield_accel[opt])
  layer 3  weave_visual_reason.py        VisualReasoner, WaveAttention
             │  (needs numpy + word2wave + wave_train + crane_v3)
  layer 2  weave_rt_render.py            Scene, BVHNode, RayTracer, RTComparer
             │  (needs numpy)
  layer 1  weave_render.py               Weave_render, RenderConfig, RenderStats
             │  (stdlib only)
  layer 0  QIS op vocabulary + report formatting (strings, dicts)
```

Layer 1 and layer 2 are the only layers that import and run in this checkout.
Layers 3–4 are present as source but raise `ModuleNotFoundError` on import: the
first failure is `from word2wave import Word2Wave` at the top of
`weave_visual_reason.py`, which `weave_fusion_render.py` imports in turn, which
`weave_render_pipeline_v2.py` and `weave_render_benchmark.py` import in turn.
`weave_fusion_charts.py` is separate: it imports only matplotlib/numpy, but it
executes its figure-building code at import time, so "importing" it produces PNG
files instead of a module.

## 3. Execution model (2D path)

`Weave_render` owns seven pieces of state:

| Attribute | Meaning |
|---|---|
| `config: RenderConfig` | resolution, scale, AA, LOD, color space, VRR, pass list, `PostProcessConfig` |
| `psi` | last output field |
| `qis_ops: list[tuple[str, dict]]` | the recorded QIS instruction stream |
| `frame_buffers: list[list[float] \| None]` | 2 (double) or 3 (triple) swap slots |
| `current_buffer: int` | write index, advanced by `_swap_buffers()` |
| `depth_buffer` | `[0.0] * pixels`, materialised only by the disabled `shadow` pass |
| `stats: RenderStats`, `frame_times`, `total_frames_rendered` | measurement state |

Three entry points, in increasing cost:

```python
r.render(source, fmt)                # decode → smooth → output            (+ resets qis_ops)
r.render_timed(source, fmt)          # same, returns RenderStats          (does NOT reset qis_ops)
r.render_with_passes(source, fmt)    # + execute_all_passes + post_process
r.render_with_passes_timed(source, fmt)  # per-stage ns dict + frame-time record
```

`_decode` never decodes bytes: it **classifies** the input and appends the
matching QIS ops, then returns `_to_psi(source)` for `bytes`/`list` inputs and
`[0.5] * pixels` for `None`/dict inputs. That is why the demo can "render" a JPEG
that does not exist — it produces the instruction stream and the statistics, not
the pixels. This is the single most important thing to understand about the 2D
module.

### Pass registry

`RENDER_PASSES` is an `OrderedDict[str, RenderPass]`:

| Key | `RenderPass.name` | `op_type` | args | enabled | `cost_factor` |
|---|---|---|---|---|---|
| `geometry` | Geometry | `Q-OP.QWT` | `mode=transform, stage=vertex` | yes | 1.0 |
| `lighting` | Lighting | `WATT` | `mode=light, dim=4` | yes | 1.5 |
| `shadow` | Shadow | `WPOOL` | `mode=depth, target=shadowmap` | **no** | 2.0 |
| `post_fx` | PostFX | `WOP.WCONV` | `kernel=bloom` | yes | 0.8 |
| `tone_map` | ToneMap | `Q-OP.QQT` | `mode=tonemap, curve=ACES` | yes | 0.3 |
| `composite` | Composite | `WMIX` | `src=[color,bloom,ui]` | yes | 0.5 |

`RenderConfig.passes` selects and orders the subset to run
(`execute_all_passes` iterates that list, not the registry). `RenderPass.cost()`
is `pixels * cost_factor`; `RenderConfig.total_pass_cost` sums the enabled
factors and divides by the LOD scale — these are **models** used by
`estimate_passes`, not measurements.

`execute_pass` is a dispatcher: it emits the op, then applies a hard-coded effect
for two op/arg pairs (`WOP.WCONV kernel=bloom` → in-place bloom, `Q-OP.QQT
mode=tonemap` → `_apply_tonemap`). Everything else is recorded but not applied, so
the field is unchanged for `geometry`, `lighting`, and `composite`.

### Post-processing order

`post_process` is a fixed pipeline (not configurable):

```
bloom (add) → tonemap → gamma^(1/g) → saturation → contrast → vignette → (flags for motion blur / sharpen)
```

Tone-map curves: `ACES` (`v·e/(v·e+1)`), `Reinhard` (same expression, different
name), `Filmic` (`(6.2v+0.5)/(6.2v+1.7) − 0.06`), anything else = `min(1, v·e)`.
Note `ACES` and `Reinhard` are numerically identical in this implementation.

## 4. Execution model (3D path)

### Geometry and acceleration

`Hittable` is a tagged union over `GeometryType` (`SPHERE`, `TRIANGLE`, `MESH`,
`DISK`, `PLANE`, `CYLINDER`; the last two are declared but not implemented in
`hit()`). Constructors: `make_sphere`, `make_triangle`, `make_mesh`, `make_disk`.

`BVHNode._build` is a **median split on the widest extent of the union of object
AABBs**: it computes the surrounding box of all object boxes, picks the axis with
the largest extent, sorts objects by `bbox.min[axis] + bbox.max[axis]` and splits
at the midpoint index. Leaves hold one object. `Scene.build_bvh()` invalidates on
mutation (`_bvh = None`) and is called lazily by `Scene.hit`. Node statistics are
`total_nodes`, `leaf_nodes`, `inner_nodes`, `max_depth`.

### Camera

Pinhole with an optional thin lens: `Camera.get_ray(s, t)` samples a disk of
radius `aperture/2` and offsets the origin, so `aperture > 0` gives depth of
field. `update()` recomputes `u/v/w`, viewport and `lower_left` from `origin`,
`look_at`, `up`, `fov`, and crucially from `W`/`H` — set the resolution with
`set_resolution(w, h)` before tracing, otherwise the aspect ratio is stale.
`orbit(deg)` and `dolly(d)` mutate and re-derive.

### Integrators

| `RayMode` | Method | Cost per sample | Notes |
|---|---|---|---|
| `WHITTED` | `_whitted` | depth-bounded recursion, +1 shadow ray per light | reflection if `metallic>0 or specular>0` and Fresnel `>0.05`; refraction if `transparency>0` |
| `PATH_TRACE` | `_path_trace` | iterative, Russian roulette after bounce 3 | cosine-ish scattering via `Material.scatter_direction` |
| `AMBIENT_OCCLUSION` | `_ao` | `quality.shadow_rays` hemisphere samples, `t_max=2.0` | returns albedo × occlusion |
| `HYBRID`, `SHADOW_MAP` | — | falls through to `_whitted` | declared, not distinct |

`RTQuality` is an enum carrying `(spp, max_depth, shadow_rays)`:
`DRAFT(1,4,2)`, `LOW(4,8,4)`, `MEDIUM(16,16,8)`, `HIGH(64,32,16)`,
`ULTRA(256,64,32)`, `CINEMATIC(1024,128,64)`. `trace_pixel` averages `spp`
jittered samples.

Output is `np.zeros((H, W, 3), dtype=np.float64)` filled **bottom-up**
(`image[H - 1 - y, x]`), so `image[0]` is the top row of the picture. Values are
linear RGB, not gamma-encoded; `Vec3.to_color_255()` is the only gamma-aware
conversion (γ = 1/2.2).

### Comparison harness

`RTComparer` owns one `Scene` and produces dict-based reports:
`compare_2d_render` (2D ladder), `compare_rt_modes` (quality × mode grid),
`compare_resolution_ladder`, `deep_compare`, `full_performance_compare`. Reports
are consumed by `format_*` functions that render fixed-width console tables with
CJK headers. Adding a metric means adding a key in the dict and a column in the
formatter — there is no schema object.

## 5. Fusion layer (source only)

`HeatWaveState` is the payload that replaces RGB: `heat: Vec3`, `wave_phase`,
`wave_amplitude`, `wave_coherence`, `bayesian_prior`, `crane_attention`,
`wavelength`, `temperature_k`, `interference_term`, with four mutators:

- `apply_bayesian_update(observed, prior_weight)` — convex combination, then
  coherence shrinks by `0.5 + 0.5·prior`;
- `apply_crane_focus(attention, boost)` — scales amplitude and heat by attention;
- `compute_interference(other)` — `coherence_product · cos(2π·Δphase)`;
- `blend_heat_wave(alpha)` — luminance blend.

`BayesianWaveField` holds three parallel fields (`prior`, `posterior`, `phase`)
of length `W·H`; with `pcu_wavefield_accel` present it delegates generation,
phase and Bayesian update to the PCU tile engine, otherwise it computes
`sin(2π·posterior + 0.01·i)` in Python.

`HeatWavePathTracer._trace_heat_wave` is a recursive integrator: per hit it
accumulates emission into heat, adds wave-modulated direct light
(`0.5 + 0.5·|cos(2π·phase + 0.01·distance)|`), optionally biases the scatter
direction toward the Crane attention map, applies a Bayesian update sampled at
`(x·W/10, y·H/10)`, and recurses with `depth - 1`. Buffers are `heat (H,W,3)`,
`wave (H,W,3)`, `coherence (H,W)`; `_fuse_heat_wave` blends with a mode-dependent
`alpha` (0.0 heat-only … 1.0 wave-only).

`FusionQuality` adds a fourth tuple slot, `crane_weight` (0.3 … 1.0).

## 6. Adaptive pipeline (source only)

`weave_render_pipeline_v2.py` composes three independent accelerators:

| Class | State | What it claims to save |
|---|---|---|
| `AdaptiveSampler` | per-tile `variance`, `brightness`, `edge_score`, `importance`, `spp` (`n_tiles_x = W//tile_size`) | rays: low-importance tiles get fewer samples |
| `FoveatedRenderer` | level masks, fovea `(x,y)`, per-level scale factors | pixels: periphery rendered at ¼ or less |
| `FrameBuffer` | previous frame, dirty-tile mask, temporal accumulation | tiles: only changed tiles re-rendered |

`UnifiedRenderPipeline` wires them and exposes `render_2d_adaptive`,
`render_foveated(render_fn, cx, cy)`, `render_delta(render_fn, new_frame)`, plus
`full_pipeline_report()`. The render callback contract is
`fn(width, height) -> np.ndarray (h, w, 3)`; the demo passes
`np.random.random`.

## 7. Threading and I/O

- **No concurrency.** No `threading`, `multiprocessing`, `concurrent.futures`,
  `asyncio` or worker pools anywhere in the repository (grep-verified). Every loop
  is single-threaded CPython.
- **No file I/O in library paths.** `weave_render.py` and `weave_rt_render.py`
  never open a file. File writes exist only in chart scripts and
  `weave_gaming_perf.py` (`weave_gaming_perf.txt`).
- **`sys.path` mutation.** `weave_fusion_render`, `weave_rt_render`,
  `weave_visual_reason`, `weave_render_pipeline_v2` each do
  `sys.path.insert(0, str(Path(__file__).parent))`; the four `benchmarks/*`
  scripts insert `parents[1]`. This is why they work as scripts but why importing
  them from an arbitrary cwd has ordering side effects.
- **Global RNG.** `random.random()` is used unseeded in sampling and in
  `_generate_psi('noise')`; runs are not reproducible without
  `random.seed()` / `np.random.seed()`.

## 8. Buffer and report formats

| Artifact | Representation | Where consumed |
|---|---|---|
| `psi` | `list[float]`, `W·H` | `post_process`, `to_screen`, `to_json`, `render_to_psi` |
| frame buffer | list of 2–3 `psi` or `None` | `buffer_usage()`, `_swap_buffers()` |
| depth buffer | `list[float]` | `execute_pass('shadow', …)` (pass disabled) |
| RT image | `np.float64 (H, W, 3)`, linear, bottom-up | PNG/analysis by the caller |
| fusion buffers | `heat (H,W,3)`, `wave (H,W,3)`, `coherence (H,W)` | `to_psi`, `to_heatmap` |
| QIS stream | `list[(op: str, args: dict)]`; text via `to_qis()` | external ISA consumer |
| stats | `RenderStats` / `RTStats` dataclasses, `.to_dict()` | reports, JSON |
| reports | `list[dict]` + `format_*(…) -> str` | console |

QIS ops observed in a single `render_with_passes(None, 'curve')` run, in order
(13 ops, measured):

```
Q-OP.QRN b=16
WOP.WCONV kernel=gaussian
WPOOL target=(160, 90)
WPOOL mode=aa_resolve factor=2
Q-OP.QQT mode=dither
WOP.WCONV kernel=gaussian
Q-OP.QWT mode=transform stage=vertex
WATT mode=light dim=4
WOP.WCONV kernel=bloom
Q-OP.QQT mode=tonemap curve=ACES
WMIX src=['color', 'bloom', 'ui']
WOP.WCONV kernel=bloom threshold=0.8 intensity=0.5
Q-OP.QRN b=8
```

Opcode vocabulary: `Q-OP.QWT` (wavelet transform), `Q-OP.QQT` (quantum
transform / color / tonemap / dither), `Q-OP.QRN` (quantise/round to `b` bits),
`WOP.WCONV` (wave convolution), `WPOOL` (pool / resolve / depth), `WATT` (wave
attention / lighting), `WMIX` (mix). `WNORM` appears only in the gaming model's
prose, not in emitted ops.

## 9. Extension points

| To add… | Touch | Notes |
|---|---|---|
| a render pass | append to `RENDER_PASSES` with a `RenderPass`, add the key to `RenderConfig.passes`, and — if it must *alter* pixels — add a branch in `Weave_render.execute_pass` | registry order ≠ execution order; execution follows `config.passes` |
| a post effect | add a field to `PostProcessConfig`, a block in `post_process`, and a cost line in `estimate_post_processing` | keep the order stable; bloom must stay first |
| a colour space | add an entry to `COLOR_SPACES` (`gamma`, `primaries`, `range`) | `convert_color_space` only uses `gamma` |
| an LOD level | add to `LOD_LEVELS` (`name → scale`) | `auto_lod` walks the ordered keys |
| a resolvable format | add to `FORMAT_LIST` and add an `elif` branch in `_decode` | unknown formats raise `ValueError` |
| a geometry type | add to `GeometryType`, a `_hit_*` method, a `make_*` constructor, and a `bbox()` case | `PLANE`/`CYLINDER` are the existing stubs |
| a material | use `Material.create(...)` or add a presets factory (`metal`, `glass`, `light`, `diffuse`) | unused fields: `specular_tint`, `subsurface`, `anisotropic`, `sheen`, `sheen_tint`, `clearcoat*` |
| an integrator | add to `RayMode` and a dispatch branch in `RayTracer.trace_pixel` | `_whitted`/`_path_trace`/`_ao` are the templates |
| a scene preset | `@staticmethod` on `Scene` returning a configured scene, then call `build_bvh()` | `three_spheres`, `cornell_box`, `complex_scene` |
| a fusion mode | add to `FusionMode` and an `alpha` branch in `_fuse_heat_wave`; extend `_trace_heat_wave` if the mode needs different transport | |
| a report | new `format_*(…) -> str` next to the existing ones | reports are plain strings |
| CI coverage | `.github/workflows/ci.yml` (verify + import smoke only) | see §10 |

## 10. Verification and CI

`verify.py` performs three checks, in this order:

1. **provenance** — `PROVENANCE.json` parses, every listed path exists, and its
   SHA-256 equals the recorded export hash. Text suffixes (`.py`, `.md`, `.json`,
   `.html`, `.txt`, `.yml`, …) are normalised `CRLF/CR → LF` before hashing
   (`digest()`), so a Windows checkout still passes; binary suffixes (`.png`,
   `.qsl`, …) are hashed as-is.
2. **python-compile** — every `*.py` under the root is `py_compile`d into a
   temporary directory (`--skip-python` disables). `verify.py` itself is skipped.
3. **readme-links** — every markdown link target in `README.md` that is not
   `http(s)`/`mailto` and not a bare `#anchor` must resolve relative to the repo
   root.

CI (`.github/workflows/ci.yml`) runs `python verify.py` and an import smoke over
the self-contained modules, and tolerates `ImportError` only for the modules that
are documented as needing absent siblings. It deliberately does **not** run the
demos: they are slow, write charts into the checkout, and depend on console
encoding.

### Invariants worth preserving

- `len(psi) == W · H` for every field handed to `post_process`/`to_screen`.
- `qis_ops` is append-only between resets; `render()` resets it, `render_timed()`
  does not (see review F7 — the asymmetry shows up as a growing op count).
- `frame_buffers` length is 2 or 3 and `current_buffer` stays in range.
- `PROVENANCE.json` hashes must not be "fixed" by editing the manifest; a
  post-export edit means the export is stale.
- Library modules must stay import-safe (no work at import time). The known
  violation is `weave_fusion_charts.py`.
