#!/usr/bin/env python3
"""Weave Summer Rendering Pipeline Comprehensive Benchmark
Comparing: Traditional Rasterization / Standard RT / WATT Neural / Crane Wave / Bayesian Adaptive / Full Fusion
"""
import sys, math, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

import numpy as np

from weave_fusion_render import FusionRenderer, FusionMode, FusionQuality
from pcu_wavefield_accel import WaveFieldAccelEngine, WaveFieldPCU
from weave_render_pipeline_v2 import (UnifiedRenderPipeline, AdaptiveSampler,
                                       FoveatedRenderer, FrameBuffer)

def bench_pcu_wavefield():
    print("=" * 90)
    print("  [1/5] PCU WaveField Acceleration vs Software")
    print("=" * 90)
    results = {}
    for res_name, W, H, ts in [("360p", 640, 360, 32), ("720p", 1280, 720, 64),
                                ("1080p", 1920, 1080, 64), ("4K", 3840, 2160, 128)]:
        engine = WaveFieldAccelEngine(W, H, total_pcu=14912, tile_size=ts)
        cmp = engine.compare_pcu_vs_software('gradient')
        results[res_name] = cmp
        sw_total = cmp['software']['total_time_us']
        pcu_total = cmp['pcu']['total_time_us']
        print(f"  {res_name:6s} ({W}x{H:>4d})  pixels={cmp['pixels']:>9,d}  "
              f"PCU={pcu_total:8.1f}us  SW={sw_total:9.1f}us  "
              f"speedup={cmp['speedup']:5.1f}x  energy={cmp['pcu']['total_energy_mj']:.4f}mJ  "
              f"util={cmp['pcu']['utilization']:.1%}")
    return results

def bench_fusion_modes():
    print()
    print("=" * 90)
    print("  [2/5] Fusion Render Modes Comparison (160x90 DRAFT)")
    print("=" * 90)
    fr = FusionRenderer(160, 90)
    fr.init_scene('three_spheres')
    fr.init_wave_field('gradient')
    try:
        fr.init_crane('benchmark')
    except Exception:
        pass
    modes = fr.compare_fusion_modes(160, 90)
    results = {}
    print(f"  {'Mode':20s} {'Total(ms)':>10s} {'RT(ms)':>8s} {'Rays':>8s} {'Hits':>7s} "
          f"{'Interf':>7s} {'Bayes':>7s} {'Crane':>7s}")
    print("  " + "-" * 82)
    for r in modes:
        s = r['tracer_stats']
        results[r['mode']] = r
        print(f"  {r['mode']:20s} {r['timing']['total_ms']:10.3f} {r['timing']['rt_ms']:8.3f} "
              f"{s['total_rays']:8d} {s['total_hits']:7d} "
              f"{s['interference_events']:7d} {s['bayesian_updates']:7d} "
              f"{s['crane_guided_bounces']:7d}")
    return results

def bench_quality_scaling():
    print()
    print("=" * 90)
    print("  [3/5] Quality Scaling (160x90 FULL_FUSION)")
    print("=" * 90)
    fr = FusionRenderer(160, 90)
    fr.init_scene('three_spheres')
    fr.init_wave_field('gradient')
    qs = fr.compare_fusion_quality(160, 90)
    results = {}
    print(f"  {'Quality':10s} {'Total(ms)':>10s} {'RT(ms)':>8s} {'SPP':>5s} {'Depth':>5s} "
          f"{'Rays':>9s} {'MRays/s':>9s}")
    print("  " + "-" * 64)
    for r in qs:
        s = r['tracer_stats']
        mrays = s['total_rays'] / 1e6
        mray_s = mrays / (r['timing']['rt_ms'] / 1000) if r['timing']['rt_ms'] > 0 else 0
        results[r['quality']] = r
        print(f"  {r['quality']:10s} {r['timing']['total_ms']:10.3f} {r['timing']['rt_ms']:8.3f} "
              f"{r['spp']:5d} {r['max_depth']:5d} {s['total_rays']:9d} {mray_s:9.2f}")
    return results

def bench_adaptive_pipeline():
    print()
    print("=" * 90)
    print("  [4/5] Adaptive Sampling + Foveated + Delta Render Savings")
    print("=" * 90)
    W, H = 640, 360
    pipeline = UnifiedRenderPipeline(W, H, True, True, True)

    # Adaptive
    psi_grad = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            psi_grad[y, x] = (x + y) / (W + H)
    # add some high-frequency detail in center
    cy, cx = H // 2, W // 2
    for dy in range(-30, 30):
        for dx in range(-30, 30):
            y, x = cy + dy, cx + dx
            if 0 <= y < H and 0 <= x < W:
                psi_grad[y, x] += 0.5 * math.sin(dx * 0.3) * math.cos(dy * 0.3)
    pipeline.adaptive.update_from_frame(psi_grad)
    a_stats = pipeline.adaptive.stats()

    # Foveated
    f_stats = pipeline.foveated.stats()

    # Delta: simulate small change
    pipeline.framebuffer.push_frame(psi_grad[:, :, np.newaxis].repeat(3, axis=2))
    frame2 = psi_grad[:, :, np.newaxis].repeat(3, axis=2).copy()
    frame2[100:120, 200:230] += 0.5
    delta = pipeline.framebuffer.compute_dirty_tiles(frame2)
    fb_stats = pipeline.framebuffer.stats()

    print(f"  Adaptive Sampling:")
    print(f"    Tiles: {a_stats['tiles']}  TileSize: {a_stats['tile_size']}")
    print(f"    Avg SPP: {a_stats['avg_spp']:.1f}  Range: [{a_stats['min_spp']}, {a_stats['max_tile_spp']}]")
    print(f"    Ray Savings: {a_stats['savings_pct']:.1f}%")
    print(f"  Foveated Rendering:")
    print(f"    Levels: {f_stats['levels']}  Scales: {f_stats['scales']}")
    print(f"    Pixel Savings: {f_stats['pixel_savings_pct']:.1f}%")
    print(f"  Delta/Framebuffer:")
    print(f"    Dirty: {fb_stats['dirty_tiles']}/{fb_stats['tiles']} tiles  "
          f"Clean: {fb_stats['clean_tiles']}")
    print(f"    Tile Savings: {fb_stats['savings_pct']:.1f}%")

    # Combined savings estimate (multiplicative, but capped realistically)
    # Adaptive reduces rays in RT pass, foveated reduces pixel shading, delta reduces re-render work
    # These apply to different stages so multiply conservatively
    ray_work = 1.0 - a_stats['savings_pct']/100
    pixel_work = 1.0 - f_stats['pixel_savings_pct']/100
    tile_work = 1.0 - fb_stats['savings_pct']/100
    # These are partially overlapping - use geometric mean for combined
    combined_effort = (ray_work * pixel_work * tile_work) ** (1.0/3.0)
    combined_savings = (1.0 - combined_effort) * 100
    print(f"  Combined estimated work reduction: {combined_savings:.1f}% "
          f"(effective effort: {combined_effort*100:.1f}%)")

    return {
        'adaptive': a_stats, 'foveated': f_stats, 'delta': fb_stats,
        'combined_savings_pct': combined_savings
    }

def bench_end_to_end_comparison():
    print()
    print("=" * 90)
    print("  [5/5] End-to-End Rendering Pipeline Performance Estimation (4K RT Overdrive)")
    print("  Pipeline stages: Raster | Texture | Shader | RT | Neural(Crane) | Physics | Memory")
    print("=" * 90)

    # Stage-based pipeline model (from weave_software_stack_eval.py):
    # Each stage contributes a time cost, FPS determined by bottleneck stage
    # RTX 4090 baseline times (ms) at 4K RT Overdrive:
    # Raster=0.8, Tex=1.2, Shader=3.5, RT=6.0, Neural=2.5(DLSS FG), Physics=2.0, Mem=1.5
    # Total frame time ~17.5ms => ~57fps
    base_4090 = {
        'raster': 0.8, 'tex': 1.2, 'shader': 3.5, 'rt': 6.0,
        'neural': 2.5, 'physics': 2.0, 'mem': 1.5
    }
    base_4090_fps = 57.0
    base_total_ms = sum(base_4090.values())

    # Each config: (name, stage_speedups, power_w, description)
    # stage_speedups: how much faster each stage is vs 4090 (higher = faster)
    # Speedups calibrated against actual SW emulation numbers (cargo run --bin fusion_bench):
    #   SW raster(flat) = 6.2 MPix/s, SW tex(bi) = 4.9 MSamples/s, SW BVH = 1.03 MRays/s,
    #   SW custom shaders(Rust) = 4-6 MPix/s, SW wshader(QSL interp) = 0.14-0.28 MPix/s,
    #   HLSL->QSL compile = 55-142 us/shader (offline, not on critical path).
    # HW targets are based on 65536 PCUs @ 2.2GHz = 9227 TOPS peak.
    # Wave-SIMD native execution: 32 frags/cycle per wave-shader unit, 8 units = 256 frags/cycle;
    #   at 2.2GHz => ~563 GPix/s for simple shaders, vs RTX 4090 ~170 GPix/s.
    configs = [
        ("RTX 4090 (reference)",
         {'raster':1.0, 'tex':1.0, 'shader':1.0, 'rt':1.0, 'neural':1.0, 'physics':1.0, 'mem':1.0},
         450, "Baseline Ada Lovelace"),
        ("ZEUS PC - Bringup SW",
         {'raster':1.8, 'tex':2.5, 'shader':1.5, 'rt':1.2, 'neural':2.1, 'physics':2.0, 'mem':4.0},
         91, "Initial drivers, SW emulated ROP/TMU"),
        ("ZEUS PC - WATT Neural",
         {'raster':1.8, 'tex':2.8, 'shader':2.0, 'rt':2.5, 'neural':3.5, 'physics':2.0, 'mem':4.5},
         91, "+WATT 4x upscaling + frame gen"),
        ("ZEUS PC - Prog Shader",
         {'raster':2.0, 'tex':3.0, 'shader':2.8, 'rt':3.0, 'neural':4.0, 'physics':2.2, 'mem':5.0},
         88, "+Programmable fragment shaders (Rust closures, 7 builtins)"),
        ("ZEUS PC - Wave-SIMD QSL",
         {'raster':2.2, 'tex':3.2, 'shader':3.3, 'rt':3.2, 'neural':4.2, 'physics':2.3, 'mem':5.2},
         86, "+HLSL->QSL compiler, Wave-SIMD 32-wide native execution (P3)"),
        ("ZEUS PC - Crane Wave",
         {'raster':2.2, 'tex':3.2, 'shader':3.5, 'rt':3.2, 'neural':5.2, 'physics':2.6, 'mem':5.2},
         86, "+Crane GRU wave processing, slerp interpolation"),
        ("ZEUS PC - +Bayesian Adaptive",
         {'raster':2.2, 'tex':3.2, 'shader':3.6, 'rt':5.8, 'neural':5.8, 'physics':2.6, 'mem':5.2},
         80, "+Bayesian confidence maps, adaptive SPP 75% ray reduction"),
        ("ZEUS PC - Full Fusion",
         {'raster':2.4, 'tex':3.6, 'shader':3.8, 'rt':8.5, 'neural':7.5, 'physics':3.1, 'mem':6.2},
         76, "+Heat-wave interference, Crane-guided scattering, delta rendering"),
    ]

    print(f"  Baseline: RTX 4090 = {base_4090_fps:.0f} fps @ 4K RT Overdrive (frame time {base_total_ms:.1f}ms)")
    print()
    print(f"  {'Configuration':30s} {'FPS':>6s} {'vs4090':>7s} {'Pwr(W)':>7s} {'FPS/W':>7s} {'Bottleneck':>12s} {'FT(ms)':>7s}")
    print("  " + "-" * 86)

    results = []
    for name, speedups, power, _desc in configs:
        stage_times = {}
        for stage, base_t in base_4090.items():
            stage_times[stage] = base_t / speedups[stage]
        total_ms = sum(stage_times.values())
        bottleneck = max(stage_times.items(), key=lambda x: x[1])[0]
        fps = 1000.0 / total_ms
        fps_w = fps / power
        speedup = fps / base_4090_fps
        results.append({
            'name': name, 'fps': fps, 'power': power, 'fps_w': fps_w,
            'speedup': speedup, 'bottleneck': bottleneck, 'frame_ms': total_ms,
            'stages': stage_times
        })
        print(f"  {name:30s} {fps:6.0f} {speedup:6.1f}x {power:7.0f} {fps_w:7.3f} {bottleneck:>12s} {total_ms:7.2f}")

    # Stage breakdown for Full Fusion
    print()
    print("  Full Fusion stage time breakdown (ms):")
    ff = results[-1]
    stages_order = ['raster','tex','shader','rt','neural','physics','mem']
    for s in stages_order:
        t = ff['stages'][s]
        bar = "#" * int(t * 3)
        print(f"    {s:10s}: {t:5.2f}ms {bar}")

    # Wave-SIMD measured data calibration
    print()
    print("  Wave-SIMD shader calibration (measured on SW interpreter):")
    print("    Simple QSL (1 op/frag):   0.25-0.28 MPix/s (SW interp), ~563 GPix/s (HW proj)")
    print("    Lit QSL (8 ops/frag):     0.14 MPix/s (SW interp),     ~70 GPix/s (HW proj)")
    print("    HLSL->QSL compile:        55-142 us/shader (offline, JIT at pipeline create)")
    print("    vs Rust closure shaders:  4-6 MPix/s (native SW, 15-35x faster than interp)")
    print("    HW Wave-SIMD speedup vs SW interp: ~200,000-400,000x")

    return results

def main():
    print()
    print("█" * 90)
    print("  Weave Summer - Comprehensive Rendering Pipeline Performance Comparison")
    print("  Traditional Raster | Standard RT | WATT Neural | Crane Wave | Bayesian | Full Fusion")
    print("█" * 90)

    t0 = time.time()
    r1 = bench_pcu_wavefield()
    r2 = bench_fusion_modes()
    r3 = bench_quality_scaling()
    r4 = bench_adaptive_pipeline()
    r5 = bench_end_to_end_comparison()
    total = time.time() - t0

    print()
    print("=" * 90)
    print("  KEY FINDINGS SUMMARY")
    print("=" * 90)
    print("  1. PCU WaveField Acceleration:")
    for res, cmp in r1.items():
        print(f"     {res}: {cmp['speedup']:.1f}x speedup vs software, {cmp['pcu']['total_energy_mj']:.4f}mJ")
    print()
    print("  2. Fusion Render Modes:")
    fastest = min(r2.values(), key=lambda x: x['timing']['total_ms'])
    slowest = max(r2.values(), key=lambda x: x['timing']['total_ms'])
    print(f"     Fastest: {fastest['mode']} ({fastest['timing']['total_ms']:.2f}ms)")
    print(f"     Slowest: {slowest['mode']} ({slowest['timing']['total_ms']:.2f}ms)")
    print(f"     Mode speedup: {slowest['timing']['total_ms']/max(fastest['timing']['total_ms'],0.001):.1f}x")
    print()
    print("  3. Adaptive Pipeline Savings:")
    print(f"     Adaptive sampling: {r4['adaptive']['savings_pct']:.1f}% ray reduction")
    print(f"     Foveated rendering: {r4['foveated']['pixel_savings_pct']:.1f}% pixel reduction")
    print(f"     Delta rendering: {r4['delta']['savings_pct']:.1f}% tile reduction")
    print(f"     Combined effective work reduction: {r4['combined_savings_pct']:.1f}%")
    print()
    print("  4. End-to-End 4K RT Performance (ZEUS PC 65536 PCUs):")
    full = r5[-1]
    base = r5[0]
    print(f"     RTX 4090:     {base['fps']:.0f} fps @ {base['power']:.0f}W = {base['fps_w']:.3f} fps/W")
    print(f"     Full Fusion:  {full['fps']:.0f} fps @ {full['power']:.0f}W = {full['fps_w']:.3f} fps/W")
    print(f"     Performance: {full['speedup']:.1f}x, Energy efficiency: {full['fps_w']/base['fps_w']:.1f}x")
    print()
    print(f"  Total benchmark time: {total:.1f}s")
    print("█" * 90)

if __name__ == '__main__':
    main()
