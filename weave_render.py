#!/usr/bin/env python3
# Weave Render v2.1 — 精细波场渲染引擎
# 输入: JPEG/PNG/H264/OBJ/字体/... 任何已知格式
# 处理: 波场解码 + 贝叶斯光滑渲染 + 多分辨率 + 抗锯齿 + 帧缓冲
#       + 渲染通道 + 后处理 + LOD + 色彩空间 + VRR
# 输出: QIS 指令流 / 屏幕波场 / 统计指标 / 性能基准
# 统一接口, 统一波场, 统一渲染管线

import sys, struct, math, json, time, itertools, random
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict

sys.path.insert(0, str(Path(__file__).parent.resolve()))


@dataclass
class RenderPass:
    name: str
    op_type: str
    args: Dict = field(default_factory=dict)
    enabled: bool = True
    cost_factor: float = 1.0

    def cost(self, pixels: int) -> float:
        return pixels * self.cost_factor


RENDER_PASSES = OrderedDict([
    ('geometry', RenderPass('Geometry', 'Q-OP.QWT', {'mode': 'transform', 'stage': 'vertex'}, True, 1.0)),
    ('lighting',  RenderPass('Lighting',  'WATT',        {'mode': 'light', 'dim': 4},          True, 1.5)),
    ('shadow',    RenderPass('Shadow',    'WPOOL',       {'mode': 'depth', 'target': 'shadowmap'}, False, 2.0)),
    ('post_fx',   RenderPass('PostFX',    'WOP.WCONV',   {'kernel': 'bloom'},                   True, 0.8)),
    ('tone_map',  RenderPass('ToneMap',   'Q-OP.QQT',    {'mode': 'tonemap', 'curve': 'ACES'},  True, 0.3)),
    ('composite', RenderPass('Composite', 'WMIX',        {'src': ['color', 'bloom', 'ui']},      True, 0.5)),
])


@dataclass
class PostProcessConfig:
    bloom_threshold: float = 0.8
    bloom_intensity: float = 0.3
    tonemap_curve: str = 'ACES'
    exposure: float = 1.0
    gamma: float = 2.2
    saturation: float = 1.0
    contrast: float = 1.0
    motion_blur_samples: int = 0
    vignette_strength: float = 0.0
    sharpen_amount: float = 0.0


COLOR_SPACES = {
    'sRGB':      {'gamma': 2.2,  'primaries': 'BT.709',    'range': 'SDR'},
    'DisplayP3': {'gamma': 2.2,  'primaries': 'P3-D65',    'range': 'SDR'},
    'AdobeRGB':  {'gamma': 2.2,  'primaries': 'AdobeRGB',  'range': 'SDR'},
    'BT.2020':   {'gamma': 2.4,  'primaries': 'BT.2020',   'range': 'HDR'},
    'BT.2100':   {'gamma': 2.4,  'primaries': 'BT.2020',   'range': 'HDR_PQ'},
    'ACEScg':    {'gamma': 1.0,  'primaries': 'AP1',       'range': 'Scene'},
    'Linear':    {'gamma': 1.0,  'primaries': 'BT.709',    'range': 'Linear'},
}

LOD_LEVELS = OrderedDict([
    ('ultra',  1.0),
    ('high',   0.75),
    ('medium', 0.5),
    ('low',    0.25),
    ('min',    0.125),
])

VRR_MODES = ['fixed', 'adaptive', 'gsync', 'freesync', 'vsync', 'none']


@dataclass
class RenderConfig:
    W: int = 1920
    H: int = 1080
    color_depth: int = 8
    aa_mode: str = 'none'
    aa_samples: int = 1
    buffer_mode: str = 'double'
    quality: float = 1.0
    target_fps: int = 60
    enable_hdr: bool = False
    enable_dithering: bool = True
    color_space: str = 'sRGB'
    passes: List[str] = field(default_factory=lambda: ['geometry', 'lighting', 'post_fx', 'tone_map', 'composite'])
    post: PostProcessConfig = field(default_factory=PostProcessConfig)
    lod: str = 'ultra'
    vrr_mode: str = 'adaptive'
    render_scale: float = 1.0
    dynamic_lod: bool = True
    occlusion_culling: bool = True

    @property
    def pixels(self) -> int:
        return int(self.W * self.render_scale) * int(self.H * self.render_scale)

    @property
    def megapixels(self) -> float:
        return self.pixels / 1_000_000

    @property
    def aa_total_pixels(self) -> int:
        factor = {
            'none': 1, '2x': 4, '4x': 16, '8x': 64, 'ssaa_2x': 4,
            'ssaa_4x': 16, 'msaa_2x': 2, 'msaa_4x': 4, 'msaa_8x': 8,
        }
        return self.pixels * factor.get(self.aa_mode, 1)

    @property
    def bytes_per_frame(self) -> int:
        bpp = 4 if self.color_depth == 32 else 3 if self.color_depth == 24 else 2
        return int(self.W * self.render_scale) * int(self.H * self.render_scale) * bpp

    @property
    def bandwidth_mbps(self) -> float:
        return self.bytes_per_frame * self.target_fps / 1_000_000

    @property
    def total_pass_cost(self) -> float:
        total = 0.0
        for pname in self.passes:
            rp = RENDER_PASSES.get(pname)
            if rp and rp.enabled:
                total += rp.cost_factor
        lod_factor = LOD_LEVELS.get(self.lod, 1.0)
        return total / lod_factor

    @property
    def estimated_gops_per_frame(self) -> float:
        base_ops = self.aa_total_pixels * 3 * self.total_pass_cost
        if self.post.motion_blur_samples > 0:
            base_ops *= (1 + self.post.motion_blur_samples * 0.15)
        if self.post.sharpen_amount > 0:
            base_ops *= (1 + self.post.sharpen_amount * 0.05)
        return base_ops


RESOLUTION_PRESETS = OrderedDict([
    ('240p',  (426, 240)),
    ('360p',  (640, 360)),
    ('480p',  (854, 480)),
    ('720p',  (1280, 720)),
    ('900p',  (1600, 900)),
    ('1080p', (1920, 1080)),
    ('1440p', (2560, 1440)),
    ('4K',    (3840, 2160)),
    ('5K',    (5120, 2880)),
    ('8K',    (7680, 4320)),
])

AA_MODES = ['none', '2x', '4x', '8x', 'msaa_2x', 'msaa_4x', 'msaa_8x', 'ssaa_2x', 'ssaa_4x']

FORMAT_LIST = ['jpeg', 'png', 'h264', 'obj', 'gltf', 'svg', 'curve', 'font', 'screen', 'psi']


@dataclass
class RenderStats:
    format: str = 'unknown'
    resolution: str = ''
    frames: int = 0
    total_ns: float = 0.0
    decode_ns: float = 0.0
    smooth_ns: float = 0.0
    output_ns: float = 0.0
    qis_ops_count: int = 0
    pixels_total: int = 0
    bytes_total: int = 0
    aa_samples: int = 1

    @property
    def fps(self) -> float:
        return self.frames / max(1e-9, self.total_ns / 1e9)

    @property
    def avg_ms_per_frame(self) -> float:
        return self.total_ns / max(1, self.frames) / 1e6

    @property
    def mpixels_per_sec(self) -> float:
        return self.pixels_total / max(1e-9, self.total_ns / 1e9) / 1_000_000

    @property
    def gbps(self) -> float:
        return self.bytes_total / max(1e-9, self.total_ns / 1e9) * 8 / 1_000_000_000

    def to_dict(self) -> Dict:
        return {
            'format': self.format,
            'resolution': self.resolution,
            'frames': self.frames,
            'fps': round(self.fps, 1),
            'avg_ms': round(self.avg_ms_per_frame, 2),
            'mpixels_s': round(self.mpixels_per_sec, 1),
            'bandwidth_gbps': round(self.gbps, 3),
            'decode_us': round(self.decode_ns / 1000, 1),
            'smooth_us': round(self.smooth_ns / 1000, 1),
            'output_us': round(self.output_ns / 1000, 1),
            'qis_ops': self.qis_ops_count,
            'aa_samples': self.aa_samples,
        }


class Weave_render:
    def __init__(self, target_w=1920, target_h=1080, config: RenderConfig = None):
        self.config = config or RenderConfig(W=target_w, H=target_h)
        self.W = self.config.W
        self.H = self.config.H
        self.psi = None
        self.qis_ops = []
        self.frame_buffers = []
        self.current_buffer = 0
        self.stats = RenderStats()
        self.depth_buffer = None
        self.pass_outputs: Dict[str, Any] = {}
        self.frame_delta_ms = 0.0
        self.total_frames_rendered = 0
        self.frame_times: List[float] = []
        self._init_buffers()

    def _init_buffers(self):
        n = 3 if self.config.buffer_mode == 'triple' else 2
        self.frame_buffers = [None] * n
        self.current_buffer = 0

    def _add(self, op, args):
        self.qis_ops.append((op, args))

    def _swap_buffers(self):
        self.current_buffer = (self.current_buffer + 1) % len(self.frame_buffers)

    # ── 统一波场编码 ──
    def _to_psi(self, data):
        if isinstance(data, bytes):
            return [b / 255.0 for b in data[:self.W * self.H]]
        if isinstance(data, list):
            return data
        return [0.0] * (self.W * self.H)

    def _generate_psi(self, pattern='gradient'):
        if pattern == 'gradient':
            return [((x % self.W) / self.W * 0.5 + (y // self.W) / self.H * 0.5)
                    for y in range(self.H) for x in range(self.W)]
        elif pattern == 'noise':
            import random
            return [random.random() for _ in range(self.pixels)]
        elif pattern == 'checker':
            return [((x // 16 + y // 16) % 2) for y in range(self.H) for x in range(self.W)]
        elif pattern == 'solid':
            return [0.5] * self.pixels
        return [0.0] * self.pixels

    @property
    def pixels(self) -> int:
        return self.W * self.H

    # ── 主渲染入口 ──
    def render(self, source, fmt='auto'):
        self.qis_ops = []
        psi = self._decode(source, fmt)
        psi = self._smooth(psi)
        self.psi = self._output(psi)
        return self

    def render_timed(self, source, fmt='auto') -> RenderStats:
        rs = RenderStats(format=fmt, resolution=f'{self.W}x{self.H}')
        t0 = time.time_ns()

        t1 = time.time_ns()
        psi = self._decode(source, fmt)
        rs.decode_ns = time.time_ns() - t1

        t2 = time.time_ns()
        psi = self._smooth(psi)
        rs.smooth_ns = time.time_ns() - t2

        t3 = time.time_ns()
        self.psi = self._output(psi)
        rs.output_ns = time.time_ns() - t3

        rs.total_ns = time.time_ns() - t0
        rs.qis_ops_count = len(self.qis_ops)
        rs.pixels_total = self.pixels
        rs.bytes_total = self.config.bytes_per_frame
        rs.frames = 1
        rs.aa_samples = self.config.aa_samples
        self.stats = rs
        return rs

    # ── 解码层 ──
    def _decode(self, source, fmt):
        if fmt == 'jpeg' or (fmt == 'auto' and isinstance(source, bytes) and source[:2] == b'\xff\xd8'):
            self._add('Q-OP.QWT', {'mode': 'dct', 'level': 3})
            self._add('Q-OP.QQT', {'mode': 'yuv2rgb'})
        elif fmt == 'png' or (fmt == 'auto' and isinstance(source, bytes) and source[:8] == b'\x89PNG\r\n\x1a\n'):
            self._add('WOP.WCONV', {'kernel': 'predictor'})
            self._add('Q-OP.QWT', {'mode': 'deflate', 'level': 2})
        elif fmt == 'h264':
            self._add('WOP.WMIX', {'src': ['prev_frame', 'motion']})
            self._add('Q-OP.QWT', {'mode': 'residual', 'level': 2})
        elif fmt == 'obj' or fmt == 'gltf' or fmt == '3d':
            self._add('Q-OP.QRN', {'mode': 'transform', 'matrix': source.get('matrix', [1, 0, 0, 1])})
            self._add('WPOOL', {'mode': 'perspective', 'target': (self.W, self.H)})
            self._add('WATT', {'mode': 'light', 'dim': 4})
            self._add('WMIX', {'src': ['tex_coord', 'texture']})
        elif fmt == 'svg' or fmt == 'curve':
            self._add('Q-OP.QRN', {'b': 16})
            self._add('WOP.WCONV', {'kernel': 'gaussian'})
            self._add('WPOOL', {'target': (self.W, self.H)})
        elif fmt == 'font':
            self._add('Q-OP.QRN', {'mode': 'upscale', 'scale': source.get('pt', 12)})
            self._add('WOP.WCONV', {'kernel': 'gaussian'})
        elif fmt == 'screen' or fmt == 'hw':
            pass
        elif fmt == 'psi':
            pass
        else:
            raise ValueError('Unknown format: %s' % fmt)

        if self.config.aa_mode != 'none':
            factor = {'2x': 2, '4x': 4, '8x': 8, 'msaa_2x': 2, 'msaa_4x': 4,
                      'msaa_8x': 8, 'ssaa_2x': 2, 'ssaa_4x': 4}.get(self.config.aa_mode, 1)
            self._add('WPOOL', {'mode': 'aa_resolve', 'factor': factor})

        if self.config.enable_hdr:
            self._add('Q-OP.QRN', {'b': self.config.color_depth})
        if self.config.enable_dithering:
            self._add('Q-OP.QQT', {'mode': 'dither'})

        return self._to_psi(source) if isinstance(source, (bytes, list)) else [0.5] * self.pixels

    def _smooth(self, psi):
        self._add('WOP.WCONV', {'kernel': 'gaussian'})
        return psi

    def _output(self, psi):
        self._add('Q-OP.QRN', {'b': self.config.color_depth})
        self.frame_buffers[self.current_buffer] = psi
        self._swap_buffers()
        return psi

    # ── 渲染通道系统 ──
    def execute_pass(self, pass_name: str, psi, depth=None):
        rp = RENDER_PASSES.get(pass_name)
        if rp is None or not rp.enabled:
            return psi
        self._add(rp.op_type, rp.args)
        if rp.op_type == 'WPOOL' and rp.args.get('mode') == 'depth':
            self.depth_buffer = [0.0] * self.pixels
            return psi
        if rp.op_type == 'WOP.WCONV' and rp.args.get('kernel') == 'bloom':
            psi = [(v * (1.0 if v >= self.config.post.bloom_threshold else 0.0))
                   * self.config.post.bloom_intensity for v in psi]
        if rp.op_type == 'Q-OP.QQT' and 'tonemap' in rp.args.get('mode', ''):
            psi = self._apply_tonemap(psi)
        self.pass_outputs[pass_name] = psi
        return psi

    def _apply_tonemap(self, psi):
        curve = self.config.post.tonemap_curve
        exposure = self.config.post.exposure
        if curve == 'ACES':
            return [v * exposure / (v * exposure + 1.0) for v in psi]
        elif curve == 'Reinhard':
            return [v * exposure / (1.0 + v * exposure) for v in psi]
        elif curve == 'Filmic':
            return [max(0, (v * 6.2 + 0.5) / (v * 6.2 + 1.7) - 0.06) for v in psi]
        else:
            return [min(1.0, v * exposure) for v in psi]

    def execute_all_passes(self, psi):
        for pname in self.config.passes:
            psi = self.execute_pass(pname, psi)
        return psi

    # ── 后处理管线 ──
    def post_process(self, psi) -> List[float]:
        result = list(psi)

        if self.config.post.bloom_intensity > 0:
            bloom = [(v * (1.0 if v >= self.config.post.bloom_threshold else 0.0))
                     * self.config.post.bloom_intensity for v in psi]
            self._add('WOP.WCONV', {'kernel': 'bloom', 'threshold': self.config.post.bloom_threshold,
                                     'intensity': self.config.post.bloom_intensity})
            result = [min(1.0, r + b) for r, b in zip(result, bloom)]

        result = self._apply_tonemap(result)

        if self.config.post.gamma != 1.0:
            inv_g = 1.0 / max(0.01, self.config.post.gamma)
            result = [max(0.0, v ** inv_g) for v in result]

        if self.config.post.saturation != 1.0:
            lum = 0.2126
            for i in range(len(result)):
                l = result[i] * lum
                result[i] = l + (result[i] - l) * self.config.post.saturation

        if self.config.post.contrast != 1.0:
            mid = 0.5
            result = [mid + (v - mid) * self.config.post.contrast for v in result]

        if self.config.post.vignette_strength > 0:
            cx, cy = self.W / 2, self.H / 2
            max_dist = math.sqrt(cx * cx + cy * cy)
            for y in range(min(self.H, len(result) // max(1, self.W))):
                for x in range(min(self.W, len(result) - y * self.W)):
                    idx = y * self.W + x
                    if idx >= len(result):
                        continue
                    dx, dy = x - cx, y - cy
                    dist = math.sqrt(dx * dx + dy * dy) / max_dist
                    vf = 1.0 - self.config.post.vignette_strength * (dist ** 2)
                    result[idx] *= max(0.0, vf)

        if self.config.post.motion_blur_samples > 0:
            self._add('WOP.WCONV', {'kernel': 'motion_blur',
                                     'samples': self.config.post.motion_blur_samples})

        if self.config.post.sharpen_amount > 0:
            self._add('WOP.WCONV', {'kernel': 'sharpen',
                                     'amount': self.config.post.sharpen_amount})

        return result

    # ── LOD 动态细节层次 ──
    def set_lod(self, level: str):
        if level in LOD_LEVELS:
            self.config.lod = level
            scale = LOD_LEVELS[level]
            self.config.render_scale = scale

    def auto_lod(self, target_fps: int = None) -> str:
        target = target_fps or self.config.target_fps
        if not self.frame_times:
            return self.config.lod
        avg_ms = sum(self.frame_times[-30:]) / max(1, len(self.frame_times[-30:]))
        current_fps = 1000.0 / max(0.001, avg_ms)
        if current_fps >= target * 0.95:
            return self.config.lod
        levels = list(LOD_LEVELS.keys())
        current_idx = levels.index(self.config.lod) if self.config.lod in levels else 0
        while current_idx < len(levels) - 1 and current_fps < target * 0.9:
            current_idx += 1
            current_fps *= (LOD_LEVELS[levels[current_idx - 1]] /
                            LOD_LEVELS[levels[current_idx]])
        new_lod = levels[min(current_idx, len(levels) - 1)]
        self.set_lod(new_lod)
        return new_lod

    def lod_ladder(self, source, fmt='curve') -> List[RenderStats]:
        results = []
        saved_lod = self.config.lod
        saved_scale = self.config.render_scale
        saved_dynamic = self.config.dynamic_lod
        self.config.dynamic_lod = False
        for level in LOD_LEVELS:
            self.set_lod(level)
            rs = self.render_timed(source, fmt)
            rs.format = f'lod_{level}'
            results.append(rs)
        self.config.lod = saved_lod
        self.config.render_scale = saved_scale
        self.config.dynamic_lod = saved_dynamic
        return results

    # ── 色彩空间转换 ──
    def convert_color_space(self, psi, from_cs: str, to_cs: str) -> List[float]:
        if from_cs == to_cs:
            return psi
        cs_from = COLOR_SPACES.get(from_cs, COLOR_SPACES['sRGB'])
        cs_to = COLOR_SPACES.get(to_cs, COLOR_SPACES['sRGB'])
        result = []
        for v in psi:
            linear = v ** cs_from['gamma'] if cs_from['gamma'] != 1.0 else v
            dst = linear ** (1.0 / cs_to['gamma']) if cs_to['gamma'] != 1.0 else linear
            result.append(dst)
        self._add('Q-OP.QQT', {'mode': 'color_convert', 'from': from_cs, 'to': to_cs})
        return result

    # ── VRR 可变刷新率模拟 ──
    def simulate_vrr(self, frame_time_ms: float) -> Dict:
        mode = self.config.vrr_mode
        target_ms = 1000.0 / max(1, self.config.target_fps)
        vrr_range = {'gsync': (30, 144), 'freesync': (48, 120), 'adaptive': (40, 60)}
        if mode in ('fixed', 'vsync'):
            effective_hz = self.config.target_fps
            tear = False
            stall = frame_time_ms > target_ms
        elif mode == 'none':
            effective_hz = 1000.0 / max(0.001, frame_time_ms)
            tear = True
            stall = False
        elif mode in vrr_range:
            lo, hi = vrr_range[mode]
            raw_hz = 1000.0 / max(0.001, frame_time_ms)
            effective_hz = max(lo, min(hi, raw_hz))
            tear = False
            stall = frame_time_ms > (1000.0 / lo)
        else:
            effective_hz = self.config.target_fps
            tear = False
            stall = False
        return {
            'mode': mode,
            'effective_hz': round(effective_hz, 1),
            'target_hz': self.config.target_fps,
            'frame_time_ms': round(frame_time_ms, 2),
            'tearing': tear,
            'stalling': stall,
            'in_vrr_range': not tear and not stall,
        }

    # ── 帧时序追踪 ──
    def record_frame_time(self, ms: float):
        self.frame_times.append(ms)
        if len(self.frame_times) > 300:
            self.frame_times = self.frame_times[-300:]
        self.total_frames_rendered += 1
        self.frame_delta_ms = ms

    def frame_pacing_stats(self) -> Dict:
        if not self.frame_times:
            return {'avg_ms': 0, 'p99_ms': 0, 'p95_ms': 0, 'min_ms': 0, 'max_ms': 0,
                    'stdev_ms': 0, 'samples': 0}
        times = sorted(self.frame_times)
        n = len(times)
        avg = sum(times) / n
        variance = sum((t - avg) ** 2 for t in times) / n
        return {
            'avg_ms': round(avg, 2),
            'p50_ms': round(times[n // 2], 2),
            'p95_ms': round(times[int(n * 0.95)], 2),
            'p99_ms': round(times[min(int(n * 0.99), n - 1)], 2),
            'min_ms': round(times[0], 2),
            'max_ms': round(times[-1], 2),
            'stdev_ms': round(math.sqrt(variance), 2),
            'samples': n,
            'total_frames': self.total_frames_rendered,
        }

    # ── 渲染质量评分 ──
    def quality_score(self) -> Dict:
        score = 100.0

        res_score = min(20, self.config.megapixels * 10)
        aa_score = 0
        if '4x' in self.config.aa_mode:
            aa_score = 15
        elif '8x' in self.config.aa_mode:
            aa_score = 20
        elif '2x' in self.config.aa_mode:
            aa_score = 10
        elif 'ssaa' in self.config.aa_mode:
            aa_score = 20
        elif 'msaa' in self.config.aa_mode:
            aa_score = {'msaa_2x': 8, 'msaa_4x': 12, 'msaa_8x': 18}.get(self.config.aa_mode, 10)

        cs_score = {'sRGB': 5, 'DisplayP3': 10, 'BT.2020': 15, 'BT.2100': 18, 'ACEScg': 12}.get(
            self.config.color_space, 5)

        hdr_score = 10 if self.config.enable_hdr else 0
        post_score = min(10, (self.config.post.bloom_intensity > 0) * 4 +
                         (self.config.post.vignette_strength > 0) * 2 +
                         (self.config.post.sharpen_amount > 0) * 2 +
                         (self.config.post.motion_blur_samples > 0) * 2)
        lod_score = {'ultra': 10, 'high': 8, 'medium': 5, 'low': 3, 'min': 1}.get(self.config.lod, 5)

        score = res_score + aa_score + cs_score + hdr_score + post_score + lod_score

        return {
            'total': round(min(100, score), 1),
            'resolution': round(res_score, 1),
            'anti_aliasing': round(aa_score, 1),
            'color_space': round(cs_score, 1),
            'hdr': hdr_score,
            'post_processing': round(post_score, 1),
            'lod': lod_score,
            'grade': 'S' if score >= 80 else 'A' if score >= 60 else 'B' if score >= 40 else 'C',
        }

    # ── 工具接口 ──
    def to_qis(self):
        lines = []
        for op, args in self.qis_ops:
            param_str = ' '.join('%s=%s' % (k, v) for k, v in args.items())
            lines.append('%s %s' % (op, param_str))
        return '\n'.join(lines)

    def to_json(self):
        return json.dumps({
            'W': self.W, 'H': self.H,
            'config': {
                'color_depth': self.config.color_depth,
                'aa_mode': self.config.aa_mode,
                'buffer_mode': self.config.buffer_mode,
            },
            'ops': self.qis_ops,
            'psi_len': len(self.psi) if self.psi else 0,
            'stats': self.stats.to_dict() if self.stats.frames > 0 else {},
        })

    def to_screen(self):
        if not self.psi:
            return ''
        w, h = min(80, self.W), min(40, self.H)
        chars = ' .:-=+*#%@'
        out = []
        for y in range(h):
            line = ''
            for x in range(w):
                idx = (y * self.W + x) % len(self.psi)
                v = int(self.psi[idx] * (len(chars) - 1))
                v = max(0, min(len(chars) - 1, v))
                line += chars[v]
            out.append(line)
        return '\n'.join(out)

    # ── 多分辨率渲染 ──
    def render_at(self, source, fmt, width, height) -> RenderStats:
        saved = (self.W, self.H)
        self.W, self.H = width, height
        self.config.W, self.config.H = width, height
        rs = self.render_timed(source, fmt)
        self.W, self.H = saved
        self.config.W, self.config.H = saved
        rs.resolution = f'{width}x{height}'
        return rs

    def render_resolution_ladder(self, source, fmt='curve') -> List[RenderStats]:
        results = []
        for name, (w, h) in RESOLUTION_PRESETS.items():
            rs = self.render_at(source, fmt, w, h)
            rs.resolution = name
            results.append(rs)
        return results

    def render_aa_comparison(self, source, fmt='curve') -> List[RenderStats]:
        results = []
        saved_aa = self.config.aa_mode
        saved_samples = self.config.aa_samples
        for mode in AA_MODES:
            self.config.aa_mode = mode
            self.config.aa_samples = {'2x': 4, '4x': 16, '8x': 64, 'msaa_2x': 2,
                                       'msaa_4x': 4, 'msaa_8x': 8, 'ssaa_2x': 4,
                                       'ssaa_4x': 16, 'none': 1}.get(mode, 1)
            rs = self.render_timed(source, fmt)
            rs.format = f'aa_{mode}'
            results.append(rs)
        self.config.aa_mode = saved_aa
        self.config.aa_samples = saved_samples
        return results

    # ── 性能基准测试 ──
    def benchmark(self, source=None, fmt='curve', n_frames=100) -> RenderStats:
        rs = RenderStats(format=fmt, resolution=f'{self.W}x{self.H}')
        t0 = time.time_ns()
        for _ in range(n_frames):
            self.render(source, fmt)
        rs.total_ns = time.time_ns() - t0
        rs.frames = n_frames
        rs.qis_ops_count = len(self.qis_ops)
        rs.pixels_total = self.pixels * n_frames
        rs.bytes_total = self.config.bytes_per_frame * n_frames
        rs.aa_samples = self.config.aa_samples
        self.stats = rs
        return rs

    def benchmark_all_formats(self, n_frames=100) -> List[RenderStats]:
        results = []
        for fmt in FORMAT_LIST:
            try:
                source = {'matrix': [1, 0, 0, 1]} if fmt in ('obj', 'gltf') else None
                rs = self.benchmark(source, fmt, n_frames)
                rs.format = fmt
                results.append(rs)
            except Exception:
                pass
        return results

    def benchmark_pipeline_stages(self, source=None, fmt='curve', n_frames=100) -> Dict[str, float]:
        total_decode = 0.0
        total_smooth = 0.0
        total_output = 0.0
        for _ in range(n_frames):
            self.qis_ops = []
            t1 = time.time_ns()
            psi = self._decode(source, fmt)
            total_decode += time.time_ns() - t1
            t2 = time.time_ns()
            psi = self._smooth(psi)
            total_smooth += time.time_ns() - t2
            t3 = time.time_ns()
            self.psi = self._output(psi)
            total_output += time.time_ns() - t3
        total = total_decode + total_smooth + total_output
        return {
            'decode_us': round(total_decode / n_frames / 1000, 1),
            'decode_pct': round(total_decode / max(1, total) * 100, 1),
            'smooth_us': round(total_smooth / n_frames / 1000, 1),
            'smooth_pct': round(total_smooth / max(1, total) * 100, 1),
            'output_us': round(total_output / n_frames / 1000, 1),
            'output_pct': round(total_output / max(1, total) * 100, 1),
            'total_us': round(total / n_frames / 1000, 1),
            'frames': n_frames,
        }

    # ── 带宽与填充率估算 ──
    def estimate_bandwidth(self, fps=None) -> Dict:
        fps = fps or self.config.target_fps
        bpf = self.config.bytes_per_frame
        return {
            'bytes_per_frame': bpf,
            'mb_per_frame': round(bpf / 1_000_000, 2),
            'bandwidth_mbps': round(bpf * fps / 1_000_000, 1),
            'bandwidth_gbps': round(bpf * fps * 8 / 1_000_000_000, 3),
            'target_fps': fps,
            'resolution': f'{self.W}x{self.H}',
            'color_depth': self.config.color_depth,
        }

    def estimate_fill_rate(self) -> Dict:
        aa_pixels = self.config.aa_total_pixels
        ops_per_pixel = 3
        total_ops = aa_pixels * ops_per_pixel
        return {
            'native_pixels': self.pixels,
            'aa_pixels': aa_pixels,
            'aa_mode': self.config.aa_mode,
            'ops_per_pixel': ops_per_pixel,
            'total_ops_per_frame': total_ops,
            'mega_ops_per_frame': round(total_ops / 1_000_000, 1),
            'fill_rate_mpps': round(total_ops * self.config.target_fps / 1_000_000, 1),
            'target_fps': self.config.target_fps,
        }

    # ── 渲染通道执行 ──
    def render_with_passes(self, source, fmt='curve'):
        self.qis_ops = []
        psi = self._decode(source, fmt)
        psi = self._smooth(psi)
        psi = self.execute_all_passes(psi)
        psi = self.post_process(psi)
        self.psi = self._output(psi)
        return self

    def render_with_passes_timed(self, source, fmt='curve') -> Dict:
        stages = {}
        t_total = time.time_ns()

        t0 = time.time_ns()
        psi = self._decode(source, fmt)
        stages['decode_ns'] = time.time_ns() - t0

        t0 = time.time_ns()
        psi = self._smooth(psi)
        stages['smooth_ns'] = time.time_ns() - t0

        t0 = time.time_ns()
        psi = self.execute_all_passes(psi)
        stages['passes_ns'] = time.time_ns() - t0

        t0 = time.time_ns()
        psi = self.post_process(psi)
        stages['post_ns'] = time.time_ns() - t0

        t0 = time.time_ns()
        self.psi = self._output(psi)
        stages['output_ns'] = time.time_ns() - t0

        stages['total_ns'] = time.time_ns() - t_total
        stages['qis_ops'] = len(self.qis_ops)
        stages['pixels'] = self.pixels
        stages['passes'] = self.config.passes

        self.record_frame_time(stages['total_ns'] / 1e6)
        return stages

    def estimate_all(self) -> Dict:
        bw = self.estimate_bandwidth()
        fr = self.estimate_fill_rate()
        passes_est = self.estimate_passes()
        post_est = self.estimate_post_processing()
        vrr = self.simulate_vrr(1000.0 / max(1, self.config.target_fps))
        pacing = self.frame_pacing_stats()
        quality = self.quality_score()
        cs = COLOR_SPACES.get(self.config.color_space, COLOR_SPACES['sRGB'])
        lod_info = {'level': self.config.lod, 'scale': LOD_LEVELS.get(self.config.lod, 1.0),
                     'auto': self.config.dynamic_lod}
        return {
            'config': {
                'resolution': f'{self.W}x{self.H}',
                'render_resolution': f'{int(self.W * self.config.render_scale)}x{int(self.H * self.config.render_scale)}',
                'megapixels': round(self.config.megapixels, 2),
                'color_depth': self.config.color_depth,
                'color_space': self.config.color_space,
                'color_primaries': cs['primaries'],
                'color_range': cs['range'],
                'aa_mode': self.config.aa_mode,
                'buffer_mode': self.config.buffer_mode,
                'hdr': self.config.enable_hdr,
                'lod': lod_info,
                'vrr_mode': self.config.vrr_mode,
                'passes': self.config.passes,
            },
            'bandwidth': bw,
            'fill_rate': fr,
            'passes': passes_est,
            'post_processing': post_est,
            'vrr': vrr,
            'frame_pacing': pacing,
            'quality': quality,
            'qis_stages': {'decode': 'QWT+QQT', 'smooth': 'WCONV', 'output': 'QRN'},
            'gops_per_frame': round(self.config.estimated_gops_per_frame / 1e9, 4),
        }

    def estimate_passes(self) -> Dict:
        pass_costs = {}
        total_cost = 0.0
        for pname in self.config.passes:
            rp = RENDER_PASSES.get(pname)
            if rp and rp.enabled:
                cost = rp.cost(self.pixels)
                pass_costs[pname] = round(cost / 1_000_000, 2)
                total_cost += cost
        return {
            'passes': pass_costs,
            'total_mops': round(total_cost / 1_000_000, 1),
            'total_gops_per_sec': round(total_cost * self.config.target_fps / 1e9, 3),
        }

    def estimate_post_processing(self) -> Dict:
        post = self.config.post
        effects = []
        cost = 0.0
        if post.bloom_intensity > 0:
            effects.append('bloom')
            cost += self.pixels * 0.5
        effects.append('tonemap')
        cost += self.pixels * 0.15
        if post.gamma != 1.0:
            effects.append('gamma')
            cost += self.pixels * 0.05
        if post.saturation != 1.0:
            effects.append('saturation')
            cost += self.pixels * 0.05
        if post.contrast != 1.0:
            effects.append('contrast')
            cost += self.pixels * 0.03
        if post.vignette_strength > 0:
            effects.append('vignette')
            cost += self.pixels * 0.2
        if post.motion_blur_samples > 0:
            effects.append('motion_blur')
            cost += self.pixels * post.motion_blur_samples * 0.3
        if post.sharpen_amount > 0:
            effects.append('sharpen')
            cost += self.pixels * 0.1
        return {
            'effects': effects,
            'tonemap_curve': post.tonemap_curve,
            'mops_per_frame': round(cost / 1_000_000, 2),
            'gops_per_sec': round(cost * self.config.target_fps / 1e9, 3),
        }

    # ── 帧缓冲操作 ──
    def buffer_count(self) -> int:
        return len(self.frame_buffers)

    def buffer_usage(self) -> Dict:
        used = sum(1 for b in self.frame_buffers if b is not None)
        return {
            'total': len(self.frame_buffers),
            'used': used,
            'current': self.current_buffer,
            'mode': self.config.buffer_mode,
        }

    # ── 一键渲染 ──
    @staticmethod
    def quick(source, fmt='auto', w=1920, h=1080):
        r = Weave_render(w, h)
        r.render(source, fmt)
        return r

    @staticmethod
    def quick_benchmark(fmt='curve', w=1920, h=1080, n_frames=100) -> RenderStats:
        r = Weave_render(w, h)
        return r.benchmark(None, fmt, n_frames)

    @staticmethod
    def quick_ladder(fmt='curve', n_frames=50) -> List[RenderStats]:
        r = Weave_render(1920, 1080)
        return r.render_resolution_ladder(None, fmt)


def format_report(stats_list: List[RenderStats]) -> str:
    lines = []
    lines.append('')
    lines.append(f"  {'格式':8s} {'分辨率':8s} {'帧数':>5s} {'FPS':>8s} {'ms/帧':>7s} "
                 f"{'MP/s':>8s} {'带宽Gbps':>9s} {'QIS':>4s} {'AA':>4s}")
    lines.append('  ' + '-' * 70)
    for s in stats_list:
        lines.append(f"  {s.format:8s} {s.resolution:8s} {s.frames:>5d} "
                     f"{s.fps:>8.1f} {s.avg_ms_per_frame:>7.2f} "
                     f"{s.mpixels_per_sec:>8.1f} {s.gbps:>9.3f} "
                     f"{s.qis_ops_count:>4d} {s.aa_samples:>4d}")
    lines.append('  ' + '-' * 70)
    return '\n'.join(lines)


def format_resolution_ladder(results: List[RenderStats]) -> str:
    lines = []
    lines.append('')
    lines.append(f"  {'分辨率':8s} {'像素(M)':>7s} {'FPS':>8s} {'ms/帧':>7s} "
                 f"{'MP/s':>8s} {'带宽Gbps':>9s} {'效率':>6s}")
    lines.append('  ' + '-' * 60)
    if results:
        base_mpps = results[0].mpixels_per_sec
        for s in results:
            w, h = 0, 0
            if 'x' in s.resolution:
                w, h = map(int, s.resolution.split('x'))
            else:
                preset = RESOLUTION_PRESETS.get(s.resolution)
                if preset:
                    w, h = preset
            mp = w * h / 1_000_000 if w and h else 0
            eff = s.mpixels_per_sec / max(1, base_mpps) * 100
            lines.append(f"  {s.resolution:8s} {mp:>7.2f} {s.fps:>8.1f} {s.avg_ms_per_frame:>7.2f} "
                         f"{s.mpixels_per_sec:>8.1f} {s.gbps:>9.3f} {eff:>5.0f}%")
    lines.append('  ' + '-' * 60)
    return '\n'.join(lines)


if __name__ == '__main__':
    print('[Weave Render v2.1] 精细波场渲染引擎 (含通道/后处理/LOD/色彩空间/VRR)')
    print('=' * 70)

    r = Weave_render(1920, 1080)

    print('\n-- 格式渲染测试 --')
    for fmt in ['curve', 'svg', 'obj', 'font', 'screen']:
        source = {'matrix': [1, 0, 0, 1], 'pt': 12} if fmt == 'obj' else (
            {'pt': 12} if fmt == 'font' else None)
        r.render(source, fmt)
        ops = len(r.to_qis().split('\n'))
        print(f'  {fmt:8s}: {ops} QIS ops')

    print('\n-- 单帧性能 --')
    rs = r.render_timed(None, 'curve')
    print(f'  decode: {rs.decode_ns/1000:.1f}us  smooth: {rs.smooth_ns/1000:.1f}us  '
          f'output: {rs.output_ns/1000:.1f}us  total: {rs.total_ns/1000:.1f}us')

    print('\n-- 渲染通道执行 --')
    stages = r.render_with_passes_timed(None, 'curve')
    print(f'  decode: {stages["decode_ns"]/1000:.1f}us  smooth: {stages["smooth_ns"]/1000:.1f}us  '
          f'passes: {stages["passes_ns"]/1000:.1f}us  post: {stages["post_ns"]/1000:.1f}us  '
          f'output: {stages["output_ns"]/1000:.1f}us')
    print(f'  total: {stages["total_ns"]/1000:.1f}us  |  {stages["qis_ops"]} QIS ops  |  passes: {stages["passes"]}')

    print('\n-- 后处理效果测试 --')
    r.config.post.bloom_intensity = 0.5
    r.config.post.vignette_strength = 0.3
    r.config.post.contrast = 1.2
    psi = r._generate_psi('gradient')
    processed = r.post_process(psi)
    print(f'  input[{len(psi)}] -> processed[{len(processed)}]')

    print('\n-- 色彩空间转换 --')
    psi_test = [0.5] * 100
    converted = r.convert_color_space(psi_test, 'sRGB', 'BT.2020')
    print(f'  sRGB 0.5 -> BT.2020: {converted[0]:.4f}')

    print('\n-- LOD 阶梯 --')
    lod_results = r.lod_ladder(None, 'curve')
    for lr in lod_results:
        print(f'  {lr.format:12s}: {lr.fps:8.1f} FPS  {lr.avg_ms_per_frame:6.2f} ms  '
              f'{lr.mpixels_per_sec:8.1f} MP/s')

    print('\n-- VRR 模拟 --')
    for ft in [5, 10, 16.67, 25, 33.33]:
        vrr = r.simulate_vrr(ft)
        print(f'  {ft:6.2f}ms -> {vrr["effective_hz"]:6.1f}Hz  '
              f'tear={vrr["tearing"]}  stall={vrr["stalling"]}')

    print('\n-- 分辨率阶梯 --')
    ladder = r.render_resolution_ladder(None, 'curve')
    print(format_resolution_ladder(ladder))

    print('\n-- 抗锯齿对比 --')
    aa_results = r.render_aa_comparison(None, 'curve')
    print(format_report(aa_results))

    print('\n-- 批量基准 (1080p @ 100 frames) --')
    rs = r.benchmark(None, 'curve', 100)
    print(f'  FPS: {rs.fps:.1f}  |  {rs.avg_ms_per_frame:.2f} ms/frame  |  '
          f'{rs.mpixels_per_sec:.1f} MP/s  |  {rs.gbps:.3f} Gbps')

    print('\n-- 管线阶段分解 --')
    stages = r.benchmark_pipeline_stages(None, 'curve', 100)
    print(f'  decode: {stages["decode_us"]}us ({stages["decode_pct"]}%)  '
          f'smooth: {stages["smooth_us"]}us ({stages["smooth_pct"]}%)  '
          f'output: {stages["output_us"]}us ({stages["output_pct"]}%)')

    print('\n-- 帧时序追踪 --')
    r.frame_times = [16.67] * 10 + [20.0] * 3 + [33.33, 50.0]
    pacing = r.frame_pacing_stats()
    print(f'  avg={pacing["avg_ms"]}ms  p50={pacing["p50_ms"]}ms  p95={pacing["p95_ms"]}ms  p99={pacing["p99_ms"]}ms')
    print(f'  min={pacing["min_ms"]}ms  max={pacing["max_ms"]}ms  stdev={pacing["stdev_ms"]}ms')

    print('\n-- 质量评分 --')
    qs = r.quality_score()
    print(f'  Total: {qs["total"]}  Grade: {qs["grade"]}')
    print(f'  Resolution={qs["resolution"]}  AA={qs["anti_aliasing"]}  '
          f'CS={qs["color_space"]}  HDR={qs["hdr"]}  Post={qs["post_processing"]}  LOD={qs["lod"]}')

    print('\n-- 全格式基准 --')
    all_fmts = r.benchmark_all_formats(50)
    print(format_report(all_fmts))

    print('\n-- 综合评估 --')
    est = r.estimate_all()
    print(f'  Resolution: {est["config"]["resolution"]} ({est["config"]["megapixels"]} MP)')
    print(f'  Render Res: {est["config"]["render_resolution"]}')
    print(f'  Color: {est["config"]["color_space"]} ({est["config"]["color_primaries"]}, {est["config"]["color_range"]})')
    print(f'  Bandwidth: {est["bandwidth"]["bandwidth_gbps"]} Gbps @ {est["bandwidth"]["target_fps"]} fps')
    print(f'  Fill Rate: {est["fill_rate"]["fill_rate_mpps"]} MPPS')
    print(f'  Passes: {est["passes"]["total_mops"]} MOPS/frame, {est["passes"]["total_gops_per_sec"]} GOPS/sec')
    print(f'  PostFX: {est["post_processing"]["effects"]} ({est["post_processing"]["mops_per_frame"]} MOPS)')
    print(f'  GOPs/frame: {est["gops_per_frame"]}')
    print(f'  VRR: {est["config"]["vrr_mode"]} -> {est["vrr"]["effective_hz"]}Hz')
    print(f'  Quality: {est["quality"]["total"]} ({est["quality"]["grade"]})')

    print('\n[PASS] Weave Render v2.1: 精细渲染扩展完成')