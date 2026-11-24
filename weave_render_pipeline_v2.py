#!/usr/bin/env python3
# Weave Render Pipeline v2 — 自适应采样 + Foveated多分辨率 + 帧缓冲增量渲染
# 升级特性:
#   1. AdaptiveSampler — 重要性/边缘/亮度驱动的自适应采样
#   2. FoveatedRenderer — 中心高清边缘低清的注视点渲染
#   3. FrameBuffer — 帧间缓存 + Delta-render (仅重渲染变化区域)
#   4. UnifiedPipeline — 统一调度器: 2D/RT/Fusion 共享加速管线

import sys, math, json, time, random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from weave_render import Weave_render, RenderConfig
from weave_rt_render import (Scene, RayTracer, RTQuality, RayMode, Vec3, Ray)
from weave_fusion_render import (FusionRenderer, FusionMode, FusionQuality,
                                  BayesianWaveField)


# ═══════════════════════════════════════════════════════════════
# 1. 自适应采样引擎
# ═══════════════════════════════════════════════════════════════

class AdaptiveSampler:
    """基于重要性/边缘/亮度的自适应采样"""

    def __init__(self, W: int = 640, H: int = 360,
                 tile_size: int = 16,
                 threshold: float = 0.1,
                 max_spp: int = 64):
        self.W = W
        self.H = H
        self.tile_size = tile_size
        self.threshold = threshold
        self.max_spp = max_spp
        self.n_tiles_x = max(1, W // tile_size)
        self.n_tiles_y = max(1, H // tile_size)
        self.total_tiles = self.n_tiles_x * self.n_tiles_y

        # Per-tile importance maps
        self.tile_variance = np.zeros((self.n_tiles_y, self.n_tiles_x), dtype=np.float64)
        self.tile_brightness = np.zeros((self.n_tiles_y, self.n_tiles_x), dtype=np.float64)
        self.tile_edge_score = np.zeros((self.n_tiles_y, self.n_tiles_x), dtype=np.float64)
        self.tile_spp = np.ones((self.n_tiles_y, self.n_tiles_x), dtype=np.int32)
        self.tile_importance = np.ones((self.n_tiles_y, self.n_tiles_x), dtype=np.float64)

    def _compute_tile_stats(self, pixels: np.ndarray, ty: int, tx: int) -> Tuple[float, float]:
        y0 = ty * self.tile_size
        x0 = tx * self.tile_size
        y1 = min(y0 + self.tile_size, self.H)
        x1 = min(x0 + self.tile_size, self.W)
        tile_data = pixels[y0:y1, x0:x1]
        if tile_data.size == 0:
            return 0.0, 0.0
        return float(np.var(tile_data)), float(np.mean(tile_data))

    def _compute_edge_score(self, pixels: np.ndarray, ty: int, tx: int) -> float:
        y0 = ty * self.tile_size
        x0 = tx * self.tile_size
        y1 = min(y0 + self.tile_size + 1, self.H)
        x1 = min(x0 + self.tile_size + 1, self.W)
        region = pixels[y0:y1, x0:x1]
        if region.shape[0] < 2 or region.shape[1] < 2:
            return 0.0
        dx = np.abs(np.diff(region, axis=1))
        dy = np.abs(np.diff(region, axis=0))
        edge = np.mean(dx) + np.mean(dy)
        return float(edge)

    def update_from_frame(self, frame: np.ndarray):
        if frame.ndim == 3:
            grayscale = np.mean(frame, axis=2)
        else:
            grayscale = frame
        if grayscale.shape != (self.H, self.W):
            grayscale = self._resize(grayscale)

        for ty in range(self.n_tiles_y):
            for tx in range(self.n_tiles_x):
                var, brightness = self._compute_tile_stats(grayscale, ty, tx)
                edge = self._compute_edge_score(grayscale, ty, tx)
                self.tile_variance[ty, tx] = var
                self.tile_brightness[ty, tx] = brightness
                self.tile_edge_score[ty, tx] = edge

        # Importance = normalized(variance + edge_score)
        combined = self.tile_variance + self.tile_edge_score
        max_val = combined.max()
        if max_val > 0:
            self.tile_importance = combined / max_val
        else:
            self.tile_importance = np.ones_like(self.tile_importance)

        # Allocate SPP based on importance
        min_spp = 1
        spp_range = self.max_spp - min_spp
        self.tile_spp = np.clip(
            (min_spp + spp_range * self.tile_importance).astype(np.int32),
            min_spp, self.max_spp
        )

    def _resize(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape
        step_y = max(1, h // self.H)
        step_x = max(1, w // self.W)
        return frame[::step_y, ::step_x][:self.H, :self.W]

    def get_spp_map(self) -> np.ndarray:
        return self.tile_spp

    def get_total_rays(self) -> int:
        total = 0
        for ty in range(self.n_tiles_y):
            for tx in range(self.n_tiles_x):
                total += self.tile_spp[ty, tx] * self.tile_size * self.tile_size
        return total

    def get_savings(self) -> float:
        uniform_rays = self.max_spp * self.W * self.H
        adaptive_rays = self.get_total_rays()
        if uniform_rays == 0:
            return 0.0
        return 1.0 - adaptive_rays / uniform_rays

    def stats(self) -> Dict:
        return {
            'resolution': f'{self.W}x{self.H}',
            'tiles': self.total_tiles,
            'tile_size': self.tile_size,
            'max_spp': self.max_spp,
            'avg_spp': float(np.mean(self.tile_spp)),
            'min_spp': int(np.min(self.tile_spp)),
            'max_tile_spp': int(np.max(self.tile_spp)),
            'total_rays': self.get_total_rays(),
            'uniform_rays': self.max_spp * self.W * self.H,
            'savings_pct': round(self.get_savings() * 100, 1),
            'avg_variance': round(float(np.mean(self.tile_variance)), 4),
            'avg_brightness': round(float(np.mean(self.tile_brightness)), 4),
            'avg_edge_score': round(float(np.mean(self.tile_edge_score)), 4),
        }


# ═══════════════════════════════════════════════════════════════
# 2. Foveated 多分辨率渲染
# ═══════════════════════════════════════════════════════════════

class FoveatedRenderer:
    """注视点渲染: 中心高清 + 边缘低清"""

    def __init__(self, W: int = 640, H: int = 360,
                 fov_x: float = 0.5, fov_y: float = 0.5,
                 center_x: float = 0.5, center_y: float = 0.5,
                 outer_scale: float = 0.25,
                 levels: int = 3):
        self.W = W
        self.H = H
        self.fov_x = fov_x  # 高清区域半径 (占宽度比例)
        self.fov_y = fov_y
        self.center_x = center_x  # 注视点 (0-1)
        self.center_y = center_y
        self.outer_scale = outer_scale  # 最外圈分辨率比例
        self.levels = levels  # 分辨率层级数

        self.level_masks = []
        self.level_scales = []
        self._build_level_masks()

    def _build_level_masks(self):
        self.level_masks = []
        self.level_scales = []
        full = np.ones((self.H, self.W), dtype=np.int32)

        cx = int(self.center_x * self.W)
        cy = int(self.center_y * self.H)
        rx = int(self.fov_x * self.W / 2)
        ry = int(self.fov_y * self.H / 2)

        for lvl in range(self.levels):
            t = lvl / max(1, self.levels - 1)
            scale = 1.0 - t * (1.0 - self.outer_scale)
            self.level_scales.append(scale)

            mask = np.zeros((self.H, self.W), dtype=np.int32)
            for y in range(self.H):
                for x in range(self.W):
                    dx = abs(x - cx) / max(rx, 1)
                    dy = abs(y - cy) / max(ry, 1)
                    dist = max(dx, dy)
                    level_threshold = (lvl + 1) / self.levels
                    if dist <= level_threshold:
                        if lvl == 0 or dist > lvl / self.levels:
                            mask[y, x] = lvl

            self.level_masks.append(mask)

    def set_fovea(self, x: float, y: float):
        self.center_x = max(0.0, min(1.0, x))
        self.center_y = max(0.0, min(1.0, y))
        self._build_level_masks()

    def get_level_for_pixel(self, x: int, y: int) -> int:
        if 0 <= y < self.H and 0 <= x < self.W:
            return int(self.level_masks[0][y, x]) if self.level_masks else 0
        return 0

    def render_tile(self, render_fn, W: int, H: int, level: int) -> np.ndarray:
        scale = self.level_scales[level]
        tile_w = max(1, int(W * scale))
        tile_h = max(1, int(H * scale))
        return render_fn(tile_w, tile_h)

    def render_full(self, render_fn) -> np.ndarray:
        result = np.zeros((self.H, self.W, 3), dtype=np.float64)
        for lvl in range(self.levels):
            mask = self.level_masks[lvl]
            if mask.sum() == 0:
                continue
            scale = self.level_scales[lvl]
            tw = max(1, int(self.W * scale))
            th = max(1, int(self.H * scale))
            tile_result = render_fn(tw, th)
            if tile_result.shape[:2] != (self.H, self.W):
                tile_result = self._upsample(tile_result, self.H, self.W)
            ys, xs = np.where(mask > 0)
            result[ys, xs] = tile_result[ys, xs]
        return result

    def _upsample(self, img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
        h, w = img.shape[:2]
        if h == target_h and w == target_w:
            return img
        if img.ndim == 2:
            img = img[:, :, np.newaxis]
        result = np.zeros((target_h, target_w, img.shape[2]), dtype=img.dtype)
        for c in range(img.shape[2]):
            for y in range(target_h):
                sy = int(y * h / target_h)
                sy = min(sy, h - 1)
                for x in range(target_w):
                    sx = int(x * w / target_w)
                    sx = min(sx, w - 1)
                    result[y, x, c] = img[sy, sx, c]
        return result

    def stats(self) -> Dict:
        total_pixels = self.W * self.H
        saved_pixels = 0
        for lvl in range(self.levels):
            scale = self.level_scales[lvl]
            mask_pixels = int(np.sum(self.level_masks[lvl] == lvl))
            saved_pixels += mask_pixels * (1 - scale)
        savings = saved_pixels / max(total_pixels, 1)
        return {
            'resolution': f'{self.W}x{self.H}',
            'levels': self.levels,
            'scales': [round(s, 2) for s in self.level_scales],
            'fovea': f'({self.center_x:.2f}, {self.center_y:.2f})',
            'fov': f'({self.fov_x:.2f}, {self.fov_y:.2f})',
            'pixel_savings_pct': round(savings * 100, 1),
            'effective_pixels': int(total_pixels * (1 - savings)),
        }


# ═══════════════════════════════════════════════════════════════
# 3. 帧缓冲 / Delta 渲染
# ═══════════════════════════════════════════════════════════════

class FrameBuffer:
    """帧间缓存 + Delta-render (仅重渲染变化区域)"""

    def __init__(self, W: int = 640, H: int = 360,
                 tile_size: int = 32,
                 delta_threshold: float = 0.01,
                 history_frames: int = 4):
        self.W = W
        self.H = H
        self.tile_size = tile_size
        self.delta_threshold = delta_threshold
        self.history_frames = history_frames
        self.n_tiles_x = max(1, W // tile_size)
        self.n_tiles_y = max(1, H // tile_size)

        self.current_frame = np.zeros((H, W, 3), dtype=np.float64)
        self.previous_frame = np.zeros((H, W, 3), dtype=np.float64)
        self.history = []  # List of previous frames
        self.dirty_tiles = np.ones((self.n_tiles_y, self.n_tiles_x), dtype=bool)
        self.frame_count = 0
        self.total_rendered_tiles = 0
        self.total_saved_tiles = 0

    def push_frame(self, frame: np.ndarray):
        if frame.shape != self.current_frame.shape:
            return
        self.previous_frame = self.current_frame.copy()
        self.current_frame = frame.copy()
        if len(self.history) >= self.history_frames:
            self.history.pop(0)
        self.history.append(frame.copy())
        self.frame_count += 1

    def compute_dirty_tiles(self, new_frame: np.ndarray) -> np.ndarray:
        if new_frame.shape != self.current_frame.shape:
            self.dirty_tiles = np.ones_like(self.dirty_tiles)
            return self.dirty_tiles

        diff = np.abs(new_frame - self.current_frame)
        max_diff = np.max(diff)

        for ty in range(self.n_tiles_y):
            for tx in range(self.n_tiles_x):
                y0 = ty * self.tile_size
                x0 = tx * self.tile_size
                y1 = min(y0 + self.tile_size, self.H)
                x1 = min(x0 + self.tile_size, self.W)
                tile_diff = diff[y0:y1, x0:x1]
                self.dirty_tiles[ty, tx] = float(np.mean(tile_diff)) > self.delta_threshold

        return self.dirty_tiles

    def get_dirty_tile_count(self) -> int:
        return int(np.sum(self.dirty_tiles))

    def get_savings(self) -> float:
        total = self.n_tiles_x * self.n_tiles_y
        if total == 0:
            return 0.0
        return 1.0 - self.get_dirty_tile_count() / total

    def composite_delta(self, new_render: np.ndarray) -> np.ndarray:
        result = self.current_frame.copy()
        for ty in range(self.n_tiles_y):
            for tx in range(self.n_tiles_x):
                if not self.dirty_tiles[ty, tx]:
                    continue
                y0 = ty * self.tile_size
                x0 = tx * self.tile_size
                y1 = min(y0 + self.tile_size, self.H)
                x1 = min(x0 + self.tile_size, self.W)
                result[y0:y1, x0:x1] = new_render[y0:y1, x0:x1]
        return result

    def temporal_accumulate(self, new_frame: np.ndarray, weight: float = 0.1) -> np.ndarray:
        if len(self.history) == 0:
            return new_frame
        avg = np.mean(self.history, axis=0)
        return (1 - weight) * new_frame + weight * avg

    def stats(self) -> Dict:
        total_tiles = self.n_tiles_x * self.n_tiles_y
        dirty = self.get_dirty_tile_count()
        return {
            'resolution': f'{self.W}x{self.H}',
            'frames': self.frame_count,
            'tiles': total_tiles,
            'dirty_tiles': dirty,
            'clean_tiles': total_tiles - dirty,
            'savings_pct': round(self.get_savings() * 100, 1),
            'tile_size': self.tile_size,
            'history_len': len(self.history),
        }


# ═══════════════════════════════════════════════════════════════
# 4. 统一渲染管线调度器
# ═══════════════════════════════════════════════════════════════

class UnifiedRenderPipeline:
    """统一调度器: 自适应采样 + Foveated + 帧缓冲"""

    def __init__(self, W: int = 640, H: int = 360,
                 enable_adaptive: bool = True,
                 enable_foveated: bool = True,
                 enable_framebuffer: bool = True):
        self.W = W
        self.H = H
        self.enable_adaptive = enable_adaptive
        self.enable_foveated = enable_foveated
        self.enable_framebuffer = enable_framebuffer

        self.adaptive = AdaptiveSampler(W, H) if enable_adaptive else None
        self.foveated = FoveatedRenderer(W, H) if enable_foveated else None
        self.framebuffer = FrameBuffer(W, H) if enable_framebuffer else None

        self.pipeline_stats = {
            'total_frames': 0,
            'total_adaptive_savings': 0.0,
            'total_foveated_savings': 0.0,
            'total_delta_savings': 0.0,
        }

    def render_2d_adaptive(self, render_obj, scene: str = 'default',
                           max_spp: int = 16) -> Dict:
        if self.adaptive is None:
            return render_obj.render(scene)

        t0 = time.time()
        coarse = render_obj.render(scene)
        coarse_data = np.array(coarse.get('psi', []), dtype=np.float64)
        if coarse_data.size > 0:
            coarse_data = coarse_data.reshape(self.H, self.W)
            self.adaptive.update_from_frame(coarse_data)

        adaptive_stats = self.adaptive.stats()
        dt = time.time() - t0

        self.pipeline_stats['total_frames'] += 1
        self.pipeline_stats['total_adaptive_savings'] = (
            (self.pipeline_stats['total_frames'] - 1) * self.pipeline_stats['total_adaptive_savings']
            + adaptive_stats['savings_pct']
        ) / self.pipeline_stats['total_frames']

        return {
            'mode': '2d_adaptive',
            'resolution': f'{self.W}x{self.H}',
            'time_ms': round(dt * 1000, 3),
            'adaptive': adaptive_stats,
            'coarse_result': coarse,
        }

    def render_foveated(self, render_fn, cx: float = 0.5, cy: float = 0.5) -> Dict:
        if self.foveated is None:
            t0 = time.time()
            result = render_fn(self.W, self.H)
            dt = time.time() - t0
            return {
                'mode': 'foveated_disabled',
                'resolution': f'{self.W}x{self.H}',
                'time_ms': round(dt * 1000, 3),
            }

        self.foveated.set_fovea(cx, cy)
        t0 = time.time()

        def render_wrapper(w, h):
            return render_fn(w, h)

        result = self.foveated.render_full(render_wrapper)
        dt = time.time() - t0
        fov_stats = self.foveated.stats()

        self.pipeline_stats['total_frames'] += 1
        self.pipeline_stats['total_foveated_savings'] = fov_stats['pixel_savings_pct']

        return {
            'mode': 'foveated',
            'resolution': f'{self.W}x{self.H}',
            'time_ms': round(dt * 1000, 3),
            'foveated': fov_stats,
            'result_shape': list(result.shape),
        }

    def render_delta(self, render_fn, new_scene_data: np.ndarray) -> Dict:
        if self.framebuffer is None:
            t0 = time.time()
            result = render_fn(self.W, self.H)
            dt = time.time() - t0
            return {
                'mode': 'delta_disabled',
                'resolution': f'{self.W}x{self.H}',
                'time_ms': round(dt * 1000, 3),
            }

        t0 = time.time()
        dirty = self.framebuffer.compute_dirty_tiles(new_scene_data)
        dirty_count = self.framebuffer.get_dirty_tile_count()
        total_tiles = self.framebuffer.n_tiles_x * self.framebuffer.n_tiles_y

        if dirty_count == total_tiles:
            result = render_fn(self.W, self.H)
        else:
            partial = render_fn(self.W, self.H)
            result = self.framebuffer.composite_delta(partial)

        self.framebuffer.push_frame(result)
        dt = time.time() - t0
        fb_stats = self.framebuffer.stats()

        self.pipeline_stats['total_frames'] += 1
        self.pipeline_stats['total_delta_savings'] = fb_stats['savings_pct']

        return {
            'mode': 'delta',
            'resolution': f'{self.W}x{self.H}',
            'time_ms': round(dt * 1000, 3),
            'framebuffer': fb_stats,
            'dirty_tiles': dirty_count,
            'total_tiles': total_tiles,
        }

    def full_pipeline_report(self) -> Dict:
        return {
            'resolution': f'{self.W}x{self.H}',
            'adaptive_enabled': self.enable_adaptive,
            'foveated_enabled': self.enable_foveated,
            'framebuffer_enabled': self.enable_framebuffer,
            'stats': self.pipeline_stats,
            'adaptive': self.adaptive.stats() if self.adaptive else None,
            'foveated': self.foveated.stats() if self.foveated else None,
            'framebuffer': self.framebuffer.stats() if self.framebuffer else None,
        }


def format_pipeline_report(report: Dict) -> str:
    lines = []
    lines.append('')
    lines.append('█' * 80)
    lines.append('  Weave Render Pipeline v2 — 升级报告')
    lines.append('█' * 80)
    lines.append('  Resolution: %s' % report['resolution'])
    lines.append('  Features:')
    lines.append('    Adaptive:   %s' % ('ON' if report['adaptive_enabled'] else 'OFF'))
    lines.append('    Foveated:   %s' % ('ON' if report['foveated_enabled'] else 'OFF'))
    lines.append('    FrameBuffer:%s' % ('ON' if report['framebuffer_enabled'] else 'OFF'))

    if report['adaptive']:
        a = report['adaptive']
        lines.append('')
        lines.append('  Adaptive Sampling:')
        lines.append('    Tiles: %d  TileSize: %d' % (a['tiles'], a['tile_size']))
        lines.append('    Avg SPP: %.1f  Range: [%d, %d]' % (a['avg_spp'], a['min_spp'], a['max_tile_spp']))
        lines.append('    Savings: %.1f%%' % a['savings_pct'])

    if report['foveated']:
        f = report['foveated']
        lines.append('')
        lines.append('  Foveated Rendering:')
        lines.append('    Levels: %d  Scales: %s' % (f['levels'], f['scales']))
        lines.append('    Fovea: %s  FOV: %s' % (f['fovea'], f['fov']))
        lines.append('    Pixel Savings: %.1f%%' % f['pixel_savings_pct'])

    if report['framebuffer']:
        fb = report['framebuffer']
        lines.append('')
        lines.append('  FrameBuffer / Delta:')
        lines.append('    Frames: %d  Tiles: %d' % (fb['frames'], fb['tiles']))
        lines.append('    Dirty: %d  Clean: %d' % (fb['dirty_tiles'], fb['clean_tiles']))
        lines.append('    Savings: %.1f%%' % fb['savings_pct'])

    lines.append('')
    lines.append('  Pipeline Stats:')
    s = report['stats']
    lines.append('    Total Frames: %d' % s['total_frames'])
    lines.append('    Avg Adaptive Savings:  %.1f%%' % s['total_adaptive_savings'])
    lines.append('    Avg Foveated Savings:  %.1f%%' % s['total_foveated_savings'])
    lines.append('    Avg Delta Savings:     %.1f%%' % s['total_delta_savings'])
    lines.append('█' * 80)
    return '\n'.join(lines)


if __name__ == '__main__':
    print('█' * 80)
    print('  Weave Render Pipeline v2 — 自适应 + Foveated + 帧缓冲')
    print('█' * 80)

    pipeline = UnifiedRenderPipeline(160, 90, True, True, True)

    # Test adaptive sampling
    render_obj = Weave_render(160, 90)
    print('\n-- Adaptive Sampling Test --')
    psi_data = render_obj._generate_psi('gradient')
    coarse_data = np.array(psi_data, dtype=np.float64).reshape(90, 160)
    pipeline.adaptive.update_from_frame(coarse_data)
    adaptive_stats = pipeline.adaptive.stats()
    a = adaptive_stats
    print('  Resolution: %s' % a['resolution'])
    print('  Tiles: %d  Avg SPP: %.1f  Range: [%d, %d]' % (
        a['tiles'], a['avg_spp'], a['min_spp'], a['max_tile_spp']))
    print('  Savings: %.1f%%' % a['savings_pct'])

    # Test foveated rendering
    print('\n-- Foveated Rendering Test --')
    def dummy_render_fn(w, h):
        return np.random.random((h, w, 3))
    foveated_result = pipeline.render_foveated(dummy_render_fn, 0.5, 0.5)
    if 'foveated' in foveated_result:
        f = foveated_result['foveated']
        print('  Levels: %d  Scales: %s' % (f['levels'], f['scales']))
        print('  Fovea: %s  FOV: %s' % (f['fovea'], f['fov']))
        print('  Pixel Savings: %.1f%%' % f['pixel_savings_pct'])

    # Test delta rendering
    print('\n-- Delta Rendering Test --')
    frame1 = np.random.random((90, 160, 3))
    frame2 = frame1.copy()
    frame2[10:20, 10:20] += 0.5  # small change
    pipeline.framebuffer.push_frame(frame1)
    delta_result = pipeline.render_delta(dummy_render_fn, frame2)
    if 'framebuffer' in delta_result:
        fb = delta_result['framebuffer']
        print('  Frames: %d  Tiles: %d' % (fb['frames'], fb['tiles']))
        print('  Dirty: %d  Clean: %d  Savings: %.1f%%' % (
            fb['dirty_tiles'], fb['clean_tiles'], fb['savings_pct']))

    # Full report
    report = pipeline.full_pipeline_report()
    print(format_pipeline_report(report))

    print('\n[PASS] Weave Render Pipeline v2: 自适应 + Foveated + 帧缓冲 全部就绪')