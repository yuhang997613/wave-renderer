# Deep Review — Wave-Field Software Renderer

**Verdict: PASS with reservations.** The repository is internally consistent and
its self-check plus two demo scripts run clean, but only 2 of 8 renderer modules
are usable without packages that were not extracted, and several reported metrics
are provably wrong. Treat it as a readable reference implementation, not as a
validated benchmark.

- **Reviewed:** `dist/repos-v2/wave-renderer`, commit `0b0ceb9` (export of
  WeaveSummer `a68ec4a0ce57ee1e455592095faafa563aa9da41`).
- **Environment:** Windows, CPython 3.13.5 (Anaconda, 64-bit), numpy 2.1.3,
  matplotlib 3.10.0, no GPU, cp936 console unless noted.
- **Method:** read every module; ran `verify.py`, an import smoke over the 12
  stack modules (8 root `weave_*` + 4 benchmarks; `fix_watt.py` was skipped because
  it executes file I/O at import), two demos, two benchmarks, and two 160×90
  renders written to `%TEMP%`; probed specific suspected defects with small
  out-of-tree scripts.
- **Scope limit:** per the task's hard rules, **no source file was modified**.
  Everything below is report-only; the only changes in this pass are
  `README.md`, `docs/*.md`, `Makefile` and `.github/workflows/ci.yml`.

---

## 1. Evidence ledger

Every row was produced in this session; exit codes are the process exit status.

| # | Command | Exit | Observed |
|---|---|:--:|---|
| E1 | `python verify.py` | 0 | `ok provenance` / `ok python-compile` / `ok readme-links` / `PASS` |
| E2 | `python -c "import weave_render, weave_rt_render, benchmarks.weave_gpgpu_benchmark, benchmarks.watt_llm; print('import-smoke OK')"` | 0 | `import-smoke OK` |
| E3 | `python -c "import weave_fusion_render"` | 1 | `ModuleNotFoundError: No module named 'word2wave'` |
| E4 | `python -c "import weave_visual_reason"` | 1 | `ModuleNotFoundError: No module named 'word2wave'` |
| E5 | `python -c "import weave_render_benchmark"` | 1 | `ModuleNotFoundError: No module named 'word2wave'` (via fusion) |
| E6 | `python -c "import weave_render_pipeline_v2"` | 1 | `ModuleNotFoundError: No module named 'word2wave'` (via fusion) |
| E7 | `python -c "import weave_gaming_perf"` | 1 | `ModuleNotFoundError: No module named 'weave_multidomain_crane'` |
| E8 | `python -c "import benchmarks.waveflow"` | 1 | `ModuleNotFoundError: No module named 'neurocognitive'` |
| E9 | `python -c "import benchmarks.run_qcviz"` | 0 | imports; `main()` needs `truecore`, `qbase`, `circuits` + `target/debug/qcviz-render.exe` |
| E10 | `python -c "import weave_fusion_charts"` | 0 | **writes** `charts/{adaptive_savings,bottleneck_migration,fusion_render_performance,fusion_waterfall}.png` into the repo |
| E11 | `python weave_render.py` | 0 | 9.65 s wall; ends `[PASS] Weave Render v2.1` |
| E12 | `python weave_rt_render.py` | 0 | 27.66 s wall; ends `[PASS] Weave RT Render v1.0` |
| E13 | `python benchmarks/weave_gpgpu_benchmark.py` | 0 | 0.61 s, 252 lines, analytical roofline |
| E14 | `python benchmarks/watt_llm.py` | 1 | `UnicodeEncodeError: 'gbk' codec can't encode character '\xb2' in position 46` at `watt_llm.py:399` |
| E15 | `PYTHONIOENCODING=utf-8 python benchmarks/watt_llm.py` | 0 | self-test 7/7 PASS + benchmark, 0.87 s |
| E16 | 160×90 Whitted render to `%TEMP%` (out-of-tree driver) | 0 | 577 ms, 30,403 rays, 19,990 hits, PNG 3,688 B — real image: three shaded spheres on a plane |
| E17 | 160×90 wave-field render to `%TEMP%` (checker, passes + post) | 0 | 11 ms, 13 QIS ops, PNG 2,283 B — 16 px checker |
| E18 | probe: `quality_score()` for 9 AA modes | 0 | `ssaa_4x → 15`, `msaa_4x → 15`, `ssaa_2x → 10` (see F5) |
| E19 | probe: 4× `render_timed()` | 0 | `qis_ops` = 6, 12, 18, 24 (see F7) |
| E20 | probe: `set_lod('medium')` then `_decode(None,'curve')` | 0 | `render_scale=0.5`, `psi_len=2304` = `W·H` (see F8) |
| E21 | probe: `_decode(_generate_psi('gradient'))` | 0 | `min=0.0 max=0.496875` — never reaches 1.0 (see F4) |
| E22 | probe: wave field through `execute_all_passes` | 0 | `max=0.0`, all pixels zero after the `post_fx` pass (see F2) |
| E23 | probe: provenance hash agreement | 0 | 8/16 export hashes ≠ source hashes (see F15) |
| E24 | `python -c "import weave_render; ...; print(r.to_screen())"` | 0 | ASCII preview, 48×12 |

Cleanup note: E10 created an untracked `charts/` directory and the runs created
`__pycache__/`; both were removed after the review. `git status --porcelain` was
empty at the end except for the documentation changes made deliberately.

## 2. Findings

Severity: **High** = wrong result or blocks a documented feature; **Medium** =
misleading measurement or operational hazard; **Low** = cosmetic/maintainability.

### F1 · High · Six modules cannot be imported in this repository

`weave_visual_reason.py` requires `word2wave`, `wave_train`, `crane_v3`;
`weave_fusion_render.py` imports `weave_visual_reason` and optionally
`pcu_wavefield_accel`; `weave_render_pipeline_v2.py` and
`weave_render_benchmark.py` import the fusion layer; `weave_gaming_perf.py`
requires `weave_multidomain_crane`; `benchmarks/waveflow.py` requires `torch`
and five `neurocognitive.*` modules.

*Evidence:* E3–E8. *Impact:* the "fusion charts", "visual reasoning", "adaptive
pipeline" and "gaming perf" feature surfaces advertised by the file list are dead
in this checkout, and `verify.py` cannot notice (F17). *Fix:* either extract the
missing modules into this repo, or guard the imports (`try/except ImportError`
with an `_AVAILABLE` flag, as `weave_fusion_render` already does for
`pcu_wavefield_accel`) and raise a clear error at call time.

### F2 · High · The `post_fx` pass destroys the image instead of adding bloom

`Weave_render.execute_pass` replaces the field with the bloom *only* result:

```python
psi = [(v * (1.0 if v >= self.config.post.bloom_threshold else 0.0))
       * self.config.post.bloom_intensity for v in psi]
```

whereas `post_process()` *adds* bloom to the source. With the default threshold
`0.8` and any field whose peak is below `0.8`, `render_with_passes()` returns an
all-zero image.

*Evidence:* E22 (`max=0.0` after the pass stack, on a field with peak 1.0 from
the checker generator: values ≥ 0.8 survive but are scaled to 0.5 × 0.3… then
`tone_map` and the second bloom in `post_process` zero them again), and E11's
`to_screen` output being blank for `render_with_passes(None,'curve')`.
*Impact:* the flagship "passes + post" entry point silently produces black
frames; two code paths that claim to be the same effect disagree.
*Fix:* make the pass additive (`psi = [min(1.0, v + bloom) …]`) and share one
bloom implementation with `post_process`.

### F3 · Medium · `weave_fusion_charts.py` executes at import time

The module builds four matplotlib figures and writes them into
`Path(__file__).parent / "charts"` at import (`OUT.mkdir`, `fig.savefig`). It is a
script masquerading as a module.

*Evidence:* E10 — importing it created the directory and four PNGs.
*Impact:* cannot be imported by a smoke test without dirtying the checkout;
breaks the "library modules are import-safe" invariant.
*Fix:* wrap the body in `def main()` under `if __name__ == "__main__":`, or move
the output directory behind an argument.

### F4 · Medium · `_generate_psi('gradient')` uses the wrong row term

```python
((x % self.W) / self.W * 0.5 + (y // self.W) / self.H * 0.5)
```

`y // self.W` is integer division by the *width*, so for `y < W` the vertical
term is 0 and the field is a horizontal ramp capped at 0.5.

*Evidence:* E21 — `max = 0.496875` for a 160×90 field; the intended range is
0..1.
*Impact:* every demo that uses `gradient` (LOD ladder, `BayesianWaveField`, the
fusion tracer's prior) works with a half-range field; any "gradient" illustration
is wrong.
*Fix:* `(y / self.H)`.

### F5 · Medium · `quality_score()` AA branch order is wrong

The chain tests `'4x' in aa_mode` before `'8x'`, `'msaa'` and `'ssaa'`, so
`ssaa_4x` and `msaa_4x` both hit the generic `4x` branch.

*Evidence:* E18 — `ssaa_4x → 15` (the later `'ssaa'` branch intends 20),
`msaa_4x → 15` (the `msaa_4x` map intends 12), `ssaa_2x → 10` (intends 20).
*Impact:* the quality score / grade is order-dependent and the `ssaa` branch is
unreachable.
*Fix:* test exact modes first (`if aa_mode == 'ssaa_4x': … elif aa_mode in
('msaa_4x', …)`), or use a lookup dict keyed by mode.

### F6 · Medium · Ray statistics mix units, so hit rate exceeds 100 %

`_whitted` and `_path_trace` increment `total_rays` and `total_hits` per *bounce*,
while a "ray" for the purpose of the report is a primary sample;
`RayTracer._ao` increments neither. `RTComparer` then prints
`total_hits / total_rays * 100` as "hit rate".

*Evidence:* E12 — path tracing rows report `152.6 %`, `161.3 %`, `152.0 %`
hit rates; AO rows report `0.0 %` with `total_rays = 0`.
*Impact:* the "hit rate" and "MRays/s" columns of every RT table are not
comparable across modes; AO appears free.
*Fix:* count primary rays in `trace_pixel`, keep bounce counters separate, and
report `hits/primary_rays` (≤ 100 %) plus `bounces/ray`.

### F7 · Low · `render_timed()` never resets `qis_ops`

`render()` starts with `self.qis_ops = []`; `render_timed()`,
`render_with_passes_timed()` and `benchmark*()` do not, so the op list grows
across calls and `RenderStats.qis_ops_count` reports the accumulated total.

*Evidence:* E19 — 6, 12, 18, 24 ops over four calls; E11's AA table shows QIS
counts climbing 119 → 175 monotonically across nine unrelated renders.
*Impact:* "QIS ops" comparisons (including the AA table discussed in F11) are
meaningless when more than one render precedes them.
*Fix:* reset in every entry point, or count per-call ops locally.

### F8 · Medium · LOD does not resize the 2D field

`Weave_render.pixels` is `self.W * self.H`, ignoring `config.render_scale`, and
`_decode` allocates `[0.5] * self.pixels`. `set_lod()` changes
`config.render_scale` (and therefore `config.pixels`) but not the work actually
done.

*Evidence:* E20 — `render_scale=0.5` with `psi_len` still 2304; E11's LOD ladder
reports 113.7 / 114.0 / 147.6 / 105.6 / 121.0 FPS — non-monotonic noise, not a
scaling law.
*Impact:* the LOD ladder and `auto_lod` are measuring timer noise; the reported
"savings" are fiction.
*Fix:* derive `psi` length from `config.pixels` (i.e. `int(W·scale) × int(H·scale)`)
or document that LOD only affects the cost model.

### F9 · Medium · Benchmark loops swallow failures and skip real inputs

`benchmark_all_formats` wraps every format in `try: … except Exception: pass`, and
`benchmark()` is called with `source=None` for all but `obj`/`gltf`. The resulting
"FPS by format" table therefore measures `[0.5] * pixels` allocation plus op
emission, not decoding.

*Evidence:* E11 — nine formats differ only by op count (3–7 ops) at 112–132 FPS;
`jpeg`/`png`/`h264` are indistinguishable from `screen`/`psi`.
*Impact:* the format benchmark is unfalsifiable: a broken decoder still scores.
*Fix:* fail loudly, synthesise minimal real inputs (a 1×1 PNG/JPEG byte string),
and label the table "op-stream cost", not "decode".

### F10 · Medium · No image output path

Pixels live in `list[float]`, `np.ndarray` or a QIS string; `to_screen()` is an
80×40 ASCII preview. The only PNG writers are matplotlib chart scripts: one is a
side-effecting script (F3) and the other needs an absent sibling package (F1).

*Evidence:* E16/E17 required an out-of-tree driver with a hand-written `zlib`
PNG encoder to prove the engines produce real pixels.
*Impact:* "renderer" cannot render to a file, which undercuts the repository's
premise and makes visual regression testing impossible.
*Fix:* add a 30-line PPM/PNG writer (stdlib `zlib` + `struct`) and a
`Weave_render.save_png(path)` / `RayTracer.save_png(path)` helper.

### F11 · Low · Report tables are not comparable across runs

Single-frame timings at 1080p vary by 5× between adjacent rows in the AA table
(`aa_none 48.16 ms/frame` vs `aa_4x 9.41 ms/frame`), because each row is one
frame of a garbage-collected Python process, and `qis_ops` accumulates (F7).

*Evidence:* E11 AA table.
*Impact:* readers will draw wrong conclusions from the console output.
*Fix:* warm up, repeat N frames, report median and p95 (the class already has
`frame_pacing_stats`).

### F12 · Low · `RayTracer.render(tile_size=64)` ignores `tile_size`

The parameter is accepted and never used; `render_region` exists but nothing
tiles, schedules or parallelises.

*Evidence:* source read: `render()` loops `for y … for x …` and only uses
`tile_size` in the signature. E16 shows 0.05 MRays/s, consistent with a
single-threaded interpreter loop.
*Impact:* misleading API; a caller who asks for 16-pixel tiles gets none.
*Fix:* implement tiling (and optionally a thread pool) or drop the parameter.

### F13 · Low · Unused material parameters

`Material.specular_tint`, `subsurface`, `anisotropic`, `sheen`, `sheen_tint`,
`clearcoat`, `clearcoat_roughness` are declared, defaulted and serialised by
`to_dict()`, but no integrator reads them.

*Evidence:* grep over `*.py` returns only the declarations and `to_dict`.
*Impact:* `to_dict()` reports a shading model the renderer does not implement.
*Fix:* implement or delete; at minimum mark as reserved in the docstring.

### F14 · Medium · Runtime scripts write into the repository

`weave_gaming_perf.py` writes `weave_gaming_perf.txt` and four PNGs next to
itself; `weave_fusion_charts.py` writes `charts/` (F3). Neither path is
configurable, and `.gitignore` only excludes `/out/`.

*Evidence:* E10; source read of `weave_gaming_perf.py:478-486`.
*Impact:* running a demo mutates the tree — which would also break
`verify.py` only if the written file were provenance-tracked (it is not, today).
*Fix:* take `--out DIR`, default to a temp directory.

### F15 · Info · 8 of 16 export hashes differ from the recorded source hashes

`fix_watt.py`, the three `qcviz_rs/out/*` artifacts and all four
`benchmarks/*` files have `sha256 != source_sha256`. The four benchmark files
begin with a `sys.path.insert(parents[1])` shim that is consistent with an
export-time path fix after moving them one level deeper; the others are content
edits whose origin is not recorded.

*Evidence:* E23; raw bytes hash exactly to the export hash for all 16 files, so
this is a provenance-record question, not a corruption.
*Impact:* the manifest cannot be used to audit "what changed during extraction"
without a diff against the monorepo.
*Fix:* record a `note` field per file (`"export-patched: sys.path shim"`), or
recompute `source_sha256` from the same normalisation the export used.

### F16 · Low · `fix_watt.py` is a dead one-off patch

It reads and rewrites `cru_watt.v` in the current directory (a Verilog file that
is not in this repository), with a substring replace and no backup or check.

*Evidence:* source read; `cru_watt.v` absent from the tree.
*Impact:* any user who runs it in a directory containing their own `cru_watt.v`
silently modifies it.
*Fix:* delete it, or turn it into a documented codemod with `--dry-run`.

### F17 · High · `verify.py` cannot see the dependency breakage

`check_python()` runs `py_compile`, which validates syntax only. A module with an
unresolvable top-level import compiles fine.

*Evidence:* E1 passes while E3–E8 fail — same tree, same interpreter.
*Impact:* CI was green on a repository where 6/12 modules cannot be imported.
*Fix (implemented in this pass):* the workflow now adds an import smoke that
imports the self-contained modules and requires `ImportError` (and only
`ImportError`) from the documented-missing ones. `verify.py` itself is
provenance-adjacent and was left untouched.

### F18 · Low · `benchmarks/run_qcviz.py` cannot succeed here

It imports `truecore`, `qbase`, `circuits` lazily and then executes
`target/debug/qcviz-render.exe`, a Rust binary built from `qcviz_rs/` — but only
`qcviz_rs/out/` artifacts were extracted, not the crate.

*Evidence:* E9 (import OK), source read of `main()`.
*Impact:* the "quantum-circuit → SVG" demo is non-reproducible.
*Fix:* extract `qcviz_rs/src` + `Cargo.toml`, or document the command as
"artifacts only".

### F19 · Info · The GPGPU/gaming numbers are a model, not a measurement

`benchmarks/weave_gpgpu_benchmark.py` says so itself (`[NOTE] … analytical
model`), and `weave_gaming_perf.py` is a roofline sheet. Numbers such as
"24.6× faster than H100" follow from the assumed PCU spec, not from execution.

*Evidence:* E13 output; the docstring at the top of the file.
*Impact:* quoting these as benchmarks misrepresents the repository.
*Fix:* keep the in-output disclaimer (it exists) and never surface the numbers
without it; README now labels them explicitly.

### F20 · Medium · `benchmarks/watt_llm.py` exits 1 on a non-UTF-8 console

With no arguments the script runs `self_test()` and then `benchmark_watt_llm()`,
which prints `d²` (U+00B2) inside its comparison table. On a Windows cp936
console `print` raises `UnicodeEncodeError` and the process dies after the
self-test has already passed.

*Evidence:* E14 (`... encode character '\xb2' ...` at `watt_llm.py:399`, exit 1)
versus E15 (identical command with `PYTHONIOENCODING=utf-8`, exit 0).
*Impact:* the "self-test passes, then the script fails" output pattern is
confusing; on a Chinese/Japanese Windows install the documented default command
looks broken.
*Fix:* replace `²` with `^2`, or `sys.stdout.reconfigure(encoding='utf-8')` at
the top of `__main__`.

## 3. Dependency survey

| Symbol imported | Package/module | In repo? | Needed by |
|---|---|:--:|---|
| `Weave_render`, `RenderConfig`, `RenderStats`, `COLOR_SPACES`, `RENDER_PASSES` | `weave_render` | ✅ | rt, fusion, pipeline, visual_reason |
| `numpy` | third-party | env | rt, fusion, visual_reason, pipeline, charts |
| `matplotlib` | third-party | env | `weave_fusion_charts`, `weave_gaming_perf` |
| `word2wave` (`Word2Wave`) | monorepo | ❌ | `weave_visual_reason` → fusion → pipeline/benchmark |
| `wave_train` (`WaveTrainer`) | monorepo | ❌ | `weave_visual_reason` |
| `crane_v3` (`CraneV3`) | monorepo | ❌ | `weave_visual_reason` |
| `pcu_wavefield_accel` (`WaveFieldPCU`, `WaveFieldAccelEngine`) | monorepo | ❌ (optional, guarded in fusion; unguarded in `weave_render_benchmark`) | fusion accel, render benchmarks |
| `weave_multidomain_crane` (`run_domain_analysis`, `SCALE_NAMES`) | monorepo | ❌ | `weave_gaming_perf` |
| `truecore`, `qbase`, `circuits` | monorepo | ❌ | `benchmarks/run_qcviz` `main()` |
| `torch`, `neurocognitive.*` | third-party + monorepo | ❌ | `benchmarks/waveflow` |
| `target/debug/qcviz-render.exe` | Rust build | ❌ | `benchmarks/run_qcviz` `main()` |

## 4. Test coverage reality

- No pytest/unittest, no fixtures, no golden images, no `tests/` directory.
- `verify.py` = hash + compile + link check (E1). It cannot fail on behaviour.
- Self-checking demo scripts: `weave_render.py`, `weave_rt_render.py`,
  `weave_fusion_render.py`, `weave_render_pipeline_v2.py` print `[PASS]` lines but
  assert nothing; they would pass with wrong pixels.
- Real assertions exist only in `benchmarks/watt_llm.py::self_test` (7 asserts,
  E15) and they verify tensor shapes/non-zero, not correctness of values.
- The only "does it produce a plausible image" evidence in this review came from
  out-of-tree PNG rendering (E16, E17), which is not part of the repo.

**Suggested minimal suite** (would have caught F2, F4, F5, F6, F7, F8):
`test_psi_length`, `test_gradient_range` (max ≈ 1.0), `test_passes_preserve_energy`
(bloom must not zero a mid-grey field), `test_quality_score_monotonic`,
`test_qis_ops_reset`, `test_lod_changes_work_size`, `test_rt_hit_rate_le_100`.

## 5. What is verified, inferred, assumed

| Claim | Register |
|---|---|
| `verify.py` exits 0 and checks three things | **observed** (E1) |
| 5 required modules import; 6 fail with `ModuleNotFoundError`; `weave_fusion_charts` imports but writes files | **observed** (E2–E10) |
| Both engines produce non-trivial images | **observed** (E16, E17) |
| `render_with_passes` can return an all-black field | **observed** (E22) |
| AA score is order-dependent | **observed** (E18) |
| LOD does not resize the field | **observed** (E20) |
| `tile_size` is unused | **observed** by source read; **inferred** that no hidden tiling path exists (single call site) |
| 2D `render()` benchmark is 121.6 FPS locally | **observed**, machine-specific |
| "0.03 MRays/s is representative of the engine's ceiling" | **inferred** — one machine, one interpreter, unseeded RNG |
| Missing-sibling modules worked in the monorepo | **assumed** — not testable from this extract |
| `fix_watt.py`/qcviz hash deltas came from export normalisation | **assumed** (F15) |

## 6. Recommendations, ranked

1. **Guard or extract the missing sibling imports** (F1). One `try/except
   ImportError` per module converts six hard failures into six clear runtime
   errors.
2. **Fix the `post_fx` pass and unify bloom** (F2) — it is the difference between
   a black frame and a rendered one on the main entry point.
3. **Fix the gradient row term** (F4) — one character, affects every demo.
4. **Separate primary-ray and bounce counters** (F6) — otherwise every RT table
   lies.
5. **Add the import smoke to CI** (F17 — done here) and a tiny pytest suite (§4).
6. **Add an image writer** (F10) so output can be inspected and diffed.
7. **Make report generation honest**: reset `qis_ops` (F7), fix LOD sizing (F8),
   stop swallowing format errors (F9), repeat measurements (F11), and make the
   console output encoding-proof (F20).
8. **Move side-effecting scripts behind `main()` + `--out`** (F3, F14) and delete
   `fix_watt.py` (F16).
9. **Annotate provenance deltas** (F15) so the manifest is auditable.
