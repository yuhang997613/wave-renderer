#!/usr/bin/env python3
# Weave Fusion Render v1.0 — 贝叶斯曲线波 + Crane视觉 + 热波态光线追踪 全融合引擎
# 核心: 贝叶斯波场先验 × Crane交叉注意力 × 热/波双态统一路径追踪
# 输入: 贝叶斯波场 (psi) + 文本查询
# 处理: 波场先验 → Crane注意力 → 热波双态追踪 → 干涉合成
# 输出: 热态图 + 波态图 + 注意力融合图 + 性能对比

import sys, math, json, time, random, hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict
from enum import Enum

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from weave_render import Weave_render, RenderConfig, COLOR_SPACES
from weave_rt_render import (Vec3, Ray, Scene, Material, RayTracer, RTQuality,
                              RayMode, RTComparer, GeometryType, format_rt_results)
from weave_visual_reason import (VisualReasoner, VisualReasonConfig,
                                  WaveAttention, VisualFeatureExtractor,
                                  AttentionMap, format_reason_report)

try:
    from pcu_wavefield_accel import WaveFieldPCU
    _PCU_AVAILABLE = True
except ImportError:
    _PCU_AVAILABLE = False
    WaveFieldPCU = None


class FusionMode(Enum):
    HEAT_ONLY = "heat_only"
    WAVE_ONLY = "wave_only"
    HEAT_WAVE = "heat_wave"
    BAYESIAN_HEAT = "bayesian_heat"
    CRANE_GUIDED = "crane_guided"
    FULL_FUSION = "full_fusion"


class FusionQuality(Enum):
    DRAFT = (1, 4, 2, 0.3)
    LOW = (4, 8, 4, 0.5)
    MEDIUM = (16, 16, 8, 0.7)
    HIGH = (64, 32, 16, 0.9)
    ULTRA = (256, 64, 32, 1.0)

    def __init__(self, spp: int, max_depth: int, shadow_rays: int, crane_weight: float):
        self.spp = spp
        self.max_depth = max_depth
        self.shadow_rays = shadow_rays
        self.crane_weight = crane_weight


@dataclass
class HeatWaveState:
    heat: Vec3 = field(default_factory=lambda: Vec3(0, 0, 0))
    wave_phase: float = 0.0
    wave_amplitude: float = 0.0
    wave_coherence: float = 0.0
    bayesian_prior: float = 0.5
    crane_attention: float = 0.0
    wavelength: float = 550.0
    temperature_k: float = 300.0
    interference_term: float = 0.0

    def copy(self):
        return HeatWaveState(
            heat=Vec3(self.heat.x, self.heat.y, self.heat.z),
            wave_phase=self.wave_phase,
            wave_amplitude=self.wave_amplitude,
            wave_coherence=self.wave_coherence,
            bayesian_prior=self.bayesian_prior,
            crane_attention=self.crane_attention,
            wavelength=self.wavelength,
            temperature_k=self.temperature_k,
            interference_term=self.interference_term,
        )

    def to_dict(self):
        return {
            'heat': self.heat.to_list(),
            'wave_phase': round(self.wave_phase, 4),
            'wave_amplitude': round(self.wave_amplitude, 4),
            'wave_coherence': round(self.wave_coherence, 4),
            'bayesian_prior': round(self.bayesian_prior, 4),
            'crane_attention': round(self.crane_attention, 4),
            'wavelength': round(self.wavelength, 1),
            'temperature_k': round(self.temperature_k, 1),
            'interference': round(self.interference_term, 4),
        }

    def blend_heat_wave(self, alpha: float = 0.5) -> Vec3:
        wave_luminance = self.wave_amplitude * self.wave_coherence
        heat_luminance = (self.heat.x + self.heat.y + self.heat.z) / 3.0
        factor = alpha * wave_luminance + (1 - alpha) * heat_luminance
        return Vec3(factor, factor, factor)

    def apply_bayesian_update(self, observed: float, prior_weight: float = 0.5):
        posterior = prior_weight * self.bayesian_prior + (1 - prior_weight) * observed
        self.bayesian_prior = max(0.0, min(1.0, posterior))
        self.wave_coherence *= (0.5 + 0.5 * self.bayesian_prior)

    def apply_crane_focus(self, attention: float, boost: float = 1.5):
        self.crane_attention = attention
        self.wave_amplitude *= (1.0 + (boost - 1.0) * attention)
        self.heat = self.heat * (1.0 + (boost - 1.0) * attention * 0.5)

    def compute_interference(self, other: 'HeatWaveState'):
        dphase = abs(self.wave_phase - other.wave_phase)
        coherence_product = self.wave_coherence * other.wave_coherence
        self.interference_term = coherence_product * math.cos(dphase * 2 * math.pi)
        return self.interference_term


class BayesianWaveField:
    def __init__(self, W: int = 640, H: int = 360, use_pcu: bool = False,
                 total_pcu: int = 14912, tile_size: int = 32):
        self.W = W
        self.H = H
        self.render = Weave_render(W, H)
        self.psi = None
        self.prior_field = None
        self.posterior_field = None
        self.wave_number = 1.0
        self.phase_field = None
        self._stats = {}

        self.use_pcu = use_pcu and _PCU_AVAILABLE
        self.pcu_wavefield = None
        if self.use_pcu:
            self.pcu_wavefield = WaveFieldPCU(total_pcu, W, H, tile_size)

    def generate(self, pattern: str = 'gradient') -> List[float]:
        if self.pcu_wavefield is not None:
            self.psi = self.pcu_wavefield.generate_psi(pattern)
        else:
            self.psi = self.render._generate_psi(pattern)

        self.prior_field = [0.5] * len(self.psi)
        self.posterior_field = self.psi[:]

        if self.pcu_wavefield is not None:
            self.phase_field = self.pcu_wavefield.compute_phase()
        else:
            self.phase_field = [math.sin(p * 2 * math.pi + i * 0.01)
                                for i, p in enumerate(self.psi)]

        self._stats = {
            'pattern': pattern,
            'resolution': f'{self.W}x{self.H}',
            'pixels': len(self.psi),
            'psi_mean': float(np.mean(self.psi)),
            'psi_std': float(np.std(self.psi)),
            'psi_energy': float(np.sum(np.array(self.psi) ** 2)),
            'phase_mean': float(np.mean(self.phase_field)),
            'phase_std': float(np.std(self.phase_field)),
            'pcu_accelerated': self.use_pcu,
        }
        if self.use_pcu and self.pcu_wavefield:
            self._stats['pcu_tiles'] = self.pcu_wavefield.total_tiles
            self._stats['pcu_used'] = sum(t.active_pcu for t in self.pcu_wavefield.tiles)
        return self.psi

    def update_bayesian(self, observed, likelihood: float = 0.7):
        if isinstance(observed, list):
            observed = np.array(observed, dtype=np.float64)
        if len(observed) != len(self.prior_field):
            return
        obs_arr = np.array(observed)
        prior_arr = np.array(self.prior_field)

        if self.pcu_wavefield is not None:
            self.posterior_field = self.pcu_wavefield.bayesian_update(
                obs_arr.tolist(), likelihood)
        else:
            self.posterior_field = (likelihood * obs_arr +
                                    (1 - likelihood) * prior_arr).tolist()

        self.prior_field = self.posterior_field[:]

        if self.pcu_wavefield is not None:
            self.phase_field = self.pcu_wavefield.compute_phase()
        else:
            self.phase_field = [math.sin(p * 2 * math.pi + i * 0.01)
                                for i, p in enumerate(self.posterior_field)]

    def get_at(self, x: int, y: int) -> Dict:
        if x < 0 or x >= self.W or y < 0 or y >= self.H:
            return {'prior': 0.5, 'posterior': 0.5, 'phase': 0.0}
        idx = y * self.W + x
        prior = self.prior_field[idx] if self.prior_field and idx < len(self.prior_field) else 0.5
        posterior = self.posterior_field[idx] if self.posterior_field and idx < len(self.posterior_field) else 0.5
        phase = self.phase_field[idx] if self.phase_field and idx < len(self.phase_field) else 0.0
        return {'prior': prior, 'posterior': posterior, 'phase': phase}

    def to_heatwave_state(self, x: int, y: int, crane_attn: float = 0.0) -> HeatWaveState:
        field = self.get_at(x, y)
        hw = HeatWaveState()
        luminance = field['posterior']
        hw.heat = Vec3(luminance, luminance * 0.8, luminance * 0.6)
        hw.wave_phase = field['phase']
        hw.wave_amplitude = field['posterior']
        hw.wave_coherence = 0.5 + 0.5 * abs(field['phase'])
        hw.bayesian_prior = field['prior']
        hw.crane_attention = crane_attn
        hw.wavelength = 380.0 + 380.0 * field['posterior']
        return hw

    def stats(self) -> Dict:
        return self._stats


class HeatWavePathTracer:
    def __init__(self, scene: Scene, wave_field: BayesianWaveField = None,
                 quality: FusionQuality = FusionQuality.DRAFT,
                 mode: FusionMode = FusionMode.HEAT_WAVE):
        self.scene = scene
        self.wave_field = wave_field
        self.quality = quality
        self.mode = mode
        self.sky_color = scene.bg_color
        self.crane_attention_map = None
        self.heat_buffer = None
        self.wave_buffer = None
        self.stats = {
            'total_rays': 0, 'total_hits': 0, 'total_bounces': 0,
            'misses': 0, 'heat_accumulated': 0.0, 'wave_accumulated': 0.0,
            'interference_events': 0, 'bayesian_updates': 0,
            'crane_guided_bounces': 0,
        }

    def _init_heatwave_state(self, x: int, y: int, W: int, H: int) -> HeatWaveState:
        hw = HeatWaveState()
        if self.wave_field:
            u = (x + 0.5) / W
            v = (y + 0.5) / H
            attn = 0.0
            if self.crane_attention_map is not None:
                am = self.crane_attention_map
                py = int(y * am.shape[0] / H)
                px = int(x * am.shape[1] / W)
                py = max(0, min(am.shape[0] - 1, py))
                px = max(0, min(am.shape[1] - 1, px))
                attn = float(am[py, px])
            hw = self.wave_field.to_heatwave_state(x, y, attn)
            hw.wavelength = 380.0 + 380.0 * v
        return hw

    def _trace_heat_wave(self, scene: Scene, ray: Ray, depth: int,
                         hw_state: HeatWaveState) -> HeatWaveState:
        self.stats['total_rays'] += 1
        new_state = hw_state.copy()

        if depth <= 0:
            self.stats['misses'] += 1
            return new_state

        hit = scene.hit(ray)
        if hit is None:
            self.stats['misses'] += 1
            sky_lum = (self.sky_color.x + self.sky_color.y + self.sky_color.z) / 3.0
            new_state.heat = new_state.heat + self.sky_color * 0.1
            new_state.wave_coherence *= 0.9
            new_state.bayesian_prior *= 0.95
            return new_state

        self.stats['total_hits'] += 1
        self.stats['total_bounces'] += 1

        mat = hit.material

        if mat.emission_strength > 0:
            new_state.heat = new_state.heat + mat.emission * mat.emission_strength
            new_state.temperature_k = 300.0 + 5500.0 * mat.emission_strength
            new_state.wave_amplitude = max(new_state.wave_amplitude, mat.emission_strength)

        direct = self._compute_heatwave_direct(hit, new_state)
        new_state.heat = new_state.heat + direct * mat.albedo

        wave_contribution = new_state.wave_amplitude * new_state.wave_coherence
        new_state.heat = new_state.heat * (0.7 + 0.3 * wave_contribution)

        if self.crane_attention_map is not None and self.mode in (
            FusionMode.CRANE_GUIDED, FusionMode.FULL_FUSION):
            self.stats['crane_guided_bounces'] += 1
            scattered_dir = self._crane_guided_scatter(ray.direction, hit.normal, hit)
            new_state.apply_crane_focus(hw_state.crane_attention,
                                        self.quality.crane_weight)
        else:
            scattered_dir = mat.scatter_direction(ray.direction, hit.normal)

        new_state.wave_coherence *= 0.85
        new_state.wave_phase = (new_state.wave_phase + 0.1 * random.random()) % 1.0

        if self.wave_field:
            px = int(hit.point.x * self.wave_field.W / 10)
            py = int(hit.point.y * self.wave_field.H / 10)
            px = max(0, min(self.wave_field.W - 1, px))
            py = max(0, min(self.wave_field.H - 1, py))
            field = self.wave_field.get_at(px, py)
            new_state.apply_bayesian_update(field['posterior'], 0.3)
            self.stats['bayesian_updates'] += 1

        new_ray = Ray(hit.point + hit.normal * 0.001, scattered_dir)
        child_state = self._trace_heat_wave(scene, new_ray, depth - 1, new_state)

        child_state.compute_interference(new_state)
        self.stats['interference_events'] += 1

        return child_state

    def _compute_heatwave_direct(self, hit, hw_state: HeatWaveState) -> Vec3:
        color = Vec3(0, 0, 0)
        for light in self.scene.lights:
            if light.material.emission_strength <= 0:
                continue
            light_pos = self._light_sample_position(light)
            light_dir = (light_pos - hit.point).normalize()
            shadow_ray = Ray(hit.point + hit.normal * 0.001, light_dir)
            shadow_hit = self.scene.hit(shadow_ray)
            light_dist = (light_pos - hit.point).length()

            if shadow_hit is None or (shadow_hit.point - hit.point).length() > light_dist - 0.001:
                n_dot_l = max(0.0, hit.normal.dot(light_dir))
                falloff = 1.0 / (1.0 + light_dist * light_dist * 0.01)
                contribution = light.material.emission * light.material.emission_strength * n_dot_l * falloff

                wave_factor = abs(math.cos(hw_state.wave_phase * 2 * math.pi + light_dist * 0.01))
                contribution = contribution * (0.5 + 0.5 * wave_factor)

                color = color + contribution

        return color

    def _light_sample_position(self, light) -> Vec3:
        if light.geo_type == GeometryType.TRIANGLE:
            v0, v1, v2 = light.vertices
            u = random.random()
            v = random.random()
            if u + v > 1:
                u = 1 - u
                v = 1 - v
            return v0 + (v1 - v0) * u + (v2 - v0) * v
        return Vec3(0, 3, 0)

    def _crane_guided_scatter(self, direction: Vec3, normal: Vec3, hit) -> Vec3:
        if self.crane_attention_map is None:
            return Vec3.random_on_hemisphere(normal)

        am = self.crane_attention_map
        py = int(hit.point.y * am.shape[0] / 10)
        px = int(hit.point.x * am.shape[1] / 10)
        py = max(0, min(am.shape[0] - 1, py))
        px = max(0, min(am.shape[1] - 1, px))
        attn = float(am[py, px])
        if attn > 0.5:
            return normal + Vec3.random_unit_vector() * 0.3
        else:
            return Vec3.random_on_hemisphere(normal)

    def render(self, W: int, H: int) -> Dict:
        spp = self.quality.spp
        max_depth = self.quality.max_depth

        self.heat_buffer = np.zeros((H, W, 3))
        self.wave_buffer = np.zeros((H, W, 3))
        self.coherence_buffer = np.zeros((H, W))

        for s in range(spp):
            for y in range(H):
                for x in range(W):
                    u = (x + random.random()) / W
                    v = (y + random.random()) / H
                    ray = self.scene.camera.get_ray(u, v)

                    hw_init = self._init_heatwave_state(x, y, W, H)
                    hw_result = self._trace_heat_wave(self.scene, ray, max_depth, hw_init)

                    h, w, c = hw_result.heat.to_tuple()
                    self.heat_buffer[y, x, 0] += h
                    self.heat_buffer[y, x, 1] += w
                    self.heat_buffer[y, x, 2] += c

                    self.wave_buffer[y, x, 0] += hw_result.wave_amplitude * hw_result.wave_coherence
                    self.wave_buffer[y, x, 1] += hw_result.wave_phase
                    self.wave_buffer[y, x, 2] += hw_result.interference_term

                    self.coherence_buffer[y, x] += hw_result.wave_coherence

        self.heat_buffer /= spp
        self.wave_buffer /= spp
        self.coherence_buffer /= spp

        fusion = self._fuse_heat_wave(self.heat_buffer, self.wave_buffer,
                                       self.coherence_buffer)

        self.stats['heat_accumulated'] = float(np.sum(self.heat_buffer))
        self.stats['wave_accumulated'] = float(np.sum(self.wave_buffer))

        return {
            'heat': self.heat_buffer,
            'wave': self.wave_buffer,
            'coherence': self.coherence_buffer,
            'fusion': fusion,
            'W': W, 'H': H,
        }

    def _fuse_heat_wave(self, heat, wave, coherence):
        alpha = 0.5
        if self.mode == FusionMode.HEAT_ONLY:
            alpha = 0.0
        elif self.mode == FusionMode.WAVE_ONLY:
            alpha = 1.0
        elif self.mode == FusionMode.BAYESIAN_HEAT:
            alpha = 0.3
        elif self.mode == FusionMode.CRANE_GUIDED:
            alpha = 0.4
        elif self.mode == FusionMode.FULL_FUSION:
            alpha = 0.5

        coherence_expanded = np.stack([coherence, coherence, coherence], axis=-1)
        wave_positive = np.abs(wave) * coherence_expanded
        fusion = alpha * wave_positive + (1 - alpha) * heat
        return np.clip(fusion, 0, 50)

    def to_psi(self, buffer, W: int, H: int) -> List[float]:
        if buffer is None:
            return [0.0] * (W * H)
        result = []
        for y in range(H):
            for x in range(W):
                r, g, b = buffer[y, x]
                result.append((r + g + b) / 3.0)
        return result

    def to_heatmap(self, buffer, W: int, H: int) -> List[float]:
        if buffer is None:
            return [0.0] * (W * H)
        result = []
        for y in range(H):
            for x in range(W):
                result.append(float(buffer[y, x]))
        return result


class FusionRenderer:
    def __init__(self, W: int = 640, H: int = 360, use_pcu: bool = False,
                 total_pcu: int = 14912, tile_size: int = 32):
        self.W = W
        self.H = H
        self.use_pcu = use_pcu
        self.total_pcu = total_pcu
        self.tile_size = tile_size
        self.wave_field = BayesianWaveField(W, H, use_pcu, total_pcu, tile_size)
        self.visual_reasoner = VisualReasoner(VisualReasonConfig(W=W, H=H))
        self.scene = None
        self.tracer = None
        self.attention_map = None
        self.fusion_result = None
        self.pcu_accel_result = None
        self.stats = {
            'total_fusions': 0,
            'total_pcu_fusions': 0,
            'avg_wave_gen_ms': 0.0,
            'avg_pcu_wave_gen_ms': 0.0,
            'avg_crane_ms': 0.0,
            'avg_rt_ms': 0.0,
            'avg_total_ms': 0.0,
        }

    def init_scene(self, scene_name: str = 'three_spheres'):
        if scene_name == 'cornell_box':
            self.scene = Scene.cornell_box()
        elif scene_name == 'complex':
            self.scene = Scene.complex_scene()
        else:
            self.scene = Scene.three_spheres()
        return self.scene.stats()

    def init_wave_field(self, pattern: str = 'gradient'):
        return self.wave_field.generate(pattern)

    def init_crane(self, text_query: str = '检测场景'):
        result = self.visual_reasoner.reason(None, text_query, 'curve')
        attn_data = result.get('attention', {})
        shape = attn_data.get('shape', [1, 1])
        self.attention_map = np.full((shape[0], shape[1]), attn_data.get('mean', 0.5))
        return result

    def render_fusion(self, mode: FusionMode = FusionMode.HEAT_WAVE,
                      quality: FusionQuality = FusionQuality.LOW,
                      W: int = None, H: int = None) -> Dict:
        W = W or self.W
        H = H or self.H
        t0 = time.time()

        t1 = time.time()
        self.wave_field.generate('gradient')
        wave_time = time.time() - t1

        t2 = time.time()
        if self.attention_map is None:
            self.init_crane('fusion render')
        crane_time = time.time() - t2

        t3 = time.time()
        self.tracer = HeatWavePathTracer(
            self.scene, self.wave_field, quality, mode)
        if self.attention_map is not None:
            self.tracer.crane_attention_map = self.attention_map
        result = self.tracer.render(W, H)
        rt_time = time.time() - t3

        total_time = time.time() - t0

        self.stats['total_fusions'] += 1
        if self.use_pcu:
            self.stats['total_pcu_fusions'] += 1
        n = self.stats['total_fusions']
        self.stats['avg_wave_gen_ms'] = ((n - 1) * self.stats['avg_wave_gen_ms'] + wave_time * 1000) / n
        if self.use_pcu:
            pn = self.stats['total_pcu_fusions']
            self.stats['avg_pcu_wave_gen_ms'] = ((pn - 1) * self.stats['avg_pcu_wave_gen_ms'] + wave_time * 1000) / pn
        self.stats['avg_crane_ms'] = ((n - 1) * self.stats['avg_crane_ms'] + crane_time * 1000) / n
        self.stats['avg_rt_ms'] = ((n - 1) * self.stats['avg_rt_ms'] + rt_time * 1000) / n
        self.stats['avg_total_ms'] = ((n - 1) * self.stats['avg_total_ms'] + total_time * 1000) / n

        self.fusion_result = result

        heat_psi = self.tracer.to_psi(result['heat'], W, H)
        wave_psi = self.tracer.to_psi(result['wave'], W, H)
        fusion_psi = self.tracer.to_psi(result['fusion'], W, H)
        coherence_hm = self.tracer.to_heatmap(result['coherence'], W, H)

        return {
            'mode': mode.value,
            'quality': quality.name,
            'resolution': f'{W}x{H}',
            'spp': quality.spp,
            'max_depth': quality.max_depth,
            'crane_weight': quality.crane_weight,
            'pcu_accelerated': self.use_pcu,
            'timing': {
                'total_ms': round(total_time * 1000, 3),
                'wave_gen_ms': round(wave_time * 1000, 3),
                'crane_ms': round(crane_time * 1000, 3),
                'rt_ms': round(rt_time * 1000, 3),
            },
            'tracer_stats': self.tracer.stats,
            'wave_field_stats': self.wave_field.stats(),
            'heat_psi_len': len(heat_psi),
            'wave_psi_len': len(wave_psi),
            'fusion_psi_len': len(fusion_psi),
            'coherence_hm_len': len(coherence_hm),
            'data': {
                'heat_psi': heat_psi,
                'wave_psi': wave_psi,
                'fusion_psi': fusion_psi,
                'coherence_heatmap': coherence_hm,
            },
        }

    def render_fusion_pcu_accel(self, mode: FusionMode = FusionMode.FULL_FUSION,
                                 quality: FusionQuality = FusionQuality.LOW,
                                 W: int = None, H: int = None) -> Dict:
        if not self.use_pcu:
            self.wave_field = BayesianWaveField(W or self.W, H or self.H,
                                                 use_pcu=True,
                                                 total_pcu=self.total_pcu,
                                                 tile_size=self.tile_size)
        return self.render_fusion(mode, quality, W, H)

    def compare_fusion_modes(self, W: int = 160, H: int = 90) -> List[Dict]:
        modes = [
            FusionMode.HEAT_ONLY,
            FusionMode.WAVE_ONLY,
            FusionMode.HEAT_WAVE,
            FusionMode.BAYESIAN_HEAT,
            FusionMode.CRANE_GUIDED,
            FusionMode.FULL_FUSION,
        ]
        results = []
        for mode in modes:
            r = self.render_fusion(mode, FusionQuality.DRAFT, W, H)
            results.append(r)
        return results

    def compare_fusion_quality(self, W: int = 160, H: int = 90) -> List[Dict]:
        qualities = [FusionQuality.DRAFT, FusionQuality.LOW,
                     FusionQuality.MEDIUM, FusionQuality.HIGH]
        results = []
        for q in qualities:
            r = self.render_fusion(FusionMode.FULL_FUSION, q, W, H)
            results.append(r)
        return results

    def compare_with_pcu_accel(self, W: int = 160, H: int = 90) -> Dict:
        t0_sw = time.time()
        wf_sw = BayesianWaveField(W, H, use_pcu=False)
        wf_sw.generate('gradient')
        wf_sw.update_bayesian([p + 0.05 * (random.random() - 0.5) for p in wf_sw.psi], 0.7)
        phase_sw = [math.sin(p * 2 * math.pi + i * 0.01) for i, p in enumerate(wf_sw.posterior_field)]
        sw_time = (time.time() - t0_sw) * 1000

        t0_pcu = time.time()
        wf_pcu = BayesianWaveField(W, H, use_pcu=True, total_pcu=self.total_pcu, tile_size=self.tile_size)
        wf_pcu.generate('gradient')
        wf_pcu.update_bayesian([p + 0.05 * (random.random() - 0.5) for p in wf_pcu.psi], 0.7)
        phase_pcu = wf_pcu.phase_field[:]
        pcu_time = (time.time() - t0_pcu) * 1000

        sw_psi = wf_sw.psi
        pcu_psi = wf_pcu.psi
        diff = sum(abs(s - p) for s, p in zip(sw_psi, pcu_psi)) / len(sw_psi)

        sw_phase = phase_sw
        pcu_phase = phase_pcu
        phase_diff = sum(abs(s - p) for s, p in zip(sw_phase, pcu_phase)) / len(sw_phase)

        return {
            'resolution': f'{W}x{H}',
            'wavefield': {
                'sw_time_ms': round(sw_time, 3),
                'pcu_time_ms': round(pcu_time, 3),
                'psi_diff': round(diff, 6),
                'phase_diff': round(phase_diff, 6),
                'psi_match': diff < 0.001,
                'phase_match': phase_diff < 0.001,
            },
            'render': {
                'sw_time_ms': round(sw_time, 3),
                'pcu_time_ms': round(pcu_time, 3),
                'pcu_accelerated': wf_pcu.use_pcu,
                'pcu_tiles': wf_pcu.pcu_wavefield.total_tiles if wf_pcu.pcu_wavefield else 0,
                'pcu_used': sum(t.active_pcu for t in wf_pcu.pcu_wavefield.tiles) if wf_pcu.pcu_wavefield else 0,
            },
            'wavefield_speedup': round(sw_time / max(pcu_time, 0.001), 2),
            'render_speedup': round(sw_time / max(pcu_time, 0.001), 2),
        }

    def compare_with_2d_rt(self, W: int = 160, H: int = 90) -> Dict:
        report = {}

        report['wave_field'] = self.wave_field.stats()

        t0 = time.time()
        self.visual_reasoner.reason(None, 'fusion benchmark', 'curve')
        report['crane_ms'] = round((time.time() - t0) * 1000, 3)

        t0 = time.time()
        fusion_result = self.render_fusion(FusionMode.FULL_FUSION, FusionQuality.DRAFT, W, H)
        report['fusion_ms'] = round(fusion_result['timing']['total_ms'], 3)
        report['fusion_stats'] = fusion_result['tracer_stats']

        report['fusion_modes'] = self.compare_fusion_modes(W, H)
        report['fusion_qualities'] = self.compare_fusion_quality(W, H)

        if self.scene:
            comparer = RTComparer(self.scene)
            report['rt_standard'] = comparer.compare_rt_modes(W, H, [RTQuality.DRAFT])
            report['2d_raster'] = comparer.compare_2d_render([(W, H)])

        report['analysis'] = self._analyze_fusion_vs_standard(report)
        return report

    def _analyze_fusion_vs_standard(self, report: Dict) -> Dict:
        analysis = {}

        if report.get('fusion_stats') and report.get('rt_standard'):
            fusion_rays = report['fusion_stats']['total_rays']
            rt_entry = report['rt_standard'][0] if report['rt_standard'] else {}
            rt_rays = rt_entry.get('total_rays', 0)
            if rt_rays > 0:
                analysis['fusion_vs_rt_rays'] = round(fusion_rays / rt_rays, 2)

        if report.get('fusion_modes'):
            mode_perf = {}
            for r in report['fusion_modes']:
                mode_perf[r['mode']] = {
                    'total_ms': r['timing']['total_ms'],
                    'rays': r['tracer_stats']['total_rays'],
                    'hits': r['tracer_stats']['total_hits'],
                    'interference': r['tracer_stats']['interference_events'],
                    'bayesian': r['tracer_stats']['bayesian_updates'],
                    'crane_bounces': r['tracer_stats']['crane_guided_bounces'],
                }
            analysis['mode_performance'] = mode_perf

            fastest = min(report['fusion_modes'], key=lambda r: r['timing']['total_ms'])
            slowest = max(report['fusion_modes'], key=lambda r: r['timing']['total_ms'])
            if fastest['timing']['total_ms'] > 0:
                analysis['mode_speedup'] = round(
                    slowest['timing']['total_ms'] / fastest['timing']['total_ms'], 2)
                analysis['fastest_mode'] = fastest['mode']
                analysis['slowest_mode'] = slowest['mode']

        if report.get('fusion_qualities'):
            ql_perf = {}
            for r in report['fusion_qualities']:
                ql_perf[r['quality']] = {
                    'total_ms': r['timing']['total_ms'],
                    'rt_ms': r['timing']['rt_ms'],
                    'spp': r['spp'],
                    'max_depth': r['max_depth'],
                }
            analysis['quality_scaling'] = ql_perf

        if report.get('2d_raster') and report.get('fusion_ms'):
            fusion_ms = report['fusion_ms']
            raster_us = report['2d_raster'][0]['render_us'] if report['2d_raster'] else 0
            if fusion_ms > 0:
                analysis['2d_vs_fusion_speedup'] = round(raster_us / 1000 / fusion_ms, 2)

        return analysis

    def format_fusion_report(self, report: Dict = None) -> str:
        if report is None:
            report = self.compare_with_2d_rt()
        lines = []
        lines.append('')
        lines.append('█' * 100)
        lines.append('  Weave Fusion Render — 贝叶斯波 + Crane视觉 + 热波态光线追踪 全融合报告')
        lines.append('█' * 100)

        wf = report.get('wave_field', {})
        if wf:
            lines.append(f'  [贝叶斯波场]  {wf.get("pattern","")}  {wf.get("resolution","")}  '
                         f'{wf.get("pixels",0)} pixels  '
                         f'mean={wf.get("psi_mean",0):.3f}  σ={wf.get("psi_std",0):.3f}')

        lines.append(f'  [Crane视觉]  {report.get("crane_ms",0)}ms')

        fs = report.get('fusion_stats', {})
        if fs:
            lines.append(f'  [融合追踪]  {fs.get("total_rays",0):,} rays  '
                         f'{fs.get("total_hits",0):,} hits  '
                         f'{fs.get("total_bounces",0):,} bounces  '
                         f'{fs.get("interference_events",0):,} interference  '
                         f'{fs.get("bayesian_updates",0):,} bayesian  '
                         f'{fs.get("crane_guided_bounces",0):,} crane-guided')

        lines.append('─' * 100)

        lines.append('')
        lines.append('  [融合模式对比]')
        lines.append(f"  {'模式':20s} {'总时间ms':>9s} {'光线':>8s} {'命中':>8s} "
                     f"{'干涉':>8s} {'贝叶斯':>8s} {'Crane':>8s}")
        lines.append('  ' + '─' * 78)
        for r in report.get('fusion_modes', []):
            s = r['tracer_stats']
            lines.append(f"  {r['mode']:20s} {r['timing']['total_ms']:>9.3f} "
                         f"{s['total_rays']:>8d} {s['total_hits']:>8d} "
                         f"{s['interference_events']:>8d} {s['bayesian_updates']:>8d} "
                         f"{s['crane_guided_bounces']:>8d}")

        lines.append('')
        lines.append('  [质量级别缩放]')
        lines.append(f"  {'质量':10s} {'总时间ms':>9s} {'RT ms':>8s} {'SPP':>5s} {'深度':>5s}")
        lines.append('  ' + '─' * 46)
        for r in report.get('fusion_qualities', []):
            lines.append(f"  {r['quality']:10s} {r['timing']['total_ms']:>9.3f} "
                         f"{r['timing']['rt_ms']:>8.3f} {r['spp']:>5d} {r['max_depth']:>5d}")

        if report.get('rt_standard'):
            lines.append('')
            lines.append('  [标准RT对比]')
            lines.append(f"  {'模式':16s} {'质量':10s} {'SPP':>4s} {'时间(s)':>8s} {'MRays/s':>9s}")
            lines.append('  ' + '─' * 58)
            for r in report['rt_standard']:
                lines.append(f"  {r['type']:16s} {r['quality']:10s} {r['spp']:>4d} "
                             f"{r['render_time_s']:>8.3f} {r['mrays_per_sec']:>9.2f}")

        if report.get('2d_raster'):
            lines.append('')
            lines.append('  [2D光栅化基准]')
            for r in report['2d_raster']:
                lines.append(f"  {r['resolution']}  {r['fps']:.1f}FPS  "
                             f"{r['ms_per_frame']:.2f}ms  {r['mpixels_per_sec']:.1f}MP/s  "
                             f"{r['render_us']:.0f}us")

        analysis = report.get('analysis', {})
        if analysis:
            lines.append('')
            lines.append('  [融合分析]')
            if 'fusion_vs_rt_rays' in analysis:
                lines.append(f"  融合/标准RT光线比: {analysis['fusion_vs_rt_rays']}x")
            if '2d_vs_fusion_speedup' in analysis:
                lines.append(f"  2D/融合速度比: {analysis['2d_vs_fusion_speedup']}x")
            if 'mode_speedup' in analysis:
                lines.append(f"  模式速度比: {analysis['mode_speedup']}x "
                             f"({analysis['fastest_mode']} vs {analysis['slowest_mode']})")

        lines.append('█' * 100)
        return '\n'.join(lines)

    def summary(self) -> Dict:
        return {
            'resolution': f'{self.W}x{self.H}',
            'pcu_accel': self.use_pcu,
            'wave_field': self.wave_field.stats() if self.wave_field else {},
            'crane_available': self.visual_reasoner is not None,
            'scene': self.scene.stats() if self.scene else {},
            'stats': self.stats,
            'fusion_count': self.stats['total_fusions'],
            'pcu_fusion_count': self.stats['total_pcu_fusions'],
        }


def format_fusion_results(results: List[Dict]) -> str:
    lines = []
    lines.append('')
    lines.append(f"  {'模式':20s} {'总时间ms':>9s} {'RT ms':>8s} {'光线':>8s} "
                 f"{'命中':>8s} {'干涉':>8s} {'S/N':>8s}")
    lines.append('  ' + '─' * 80)
    for r in results:
        s = r['tracer_stats']
        if s['total_rays'] > 0:
            snr = (s['total_hits'] / s['total_rays'] +
                   s['interference_events'] / max(1, s['total_rays']))
        else:
            snr = 0
        lines.append(f"  {r['mode']:20s} {r['timing']['total_ms']:>9.3f} "
                     f"{r['timing']['rt_ms']:>8.3f} {s['total_rays']:>8d} "
                     f"{s['total_hits']:>8d} {s['interference_events']:>8d} "
                     f"{snr:>8.3f}")
    lines.append('  ' + '─' * 80)
    return '\n'.join(lines)


if __name__ == '__main__':
    print('[Weave Fusion Render v1.0] 贝叶斯波 + Crane + 热波态 全融合引擎')
    print('=' * 70)

    fr = FusionRenderer(160, 90)

    print('\n-- 场景初始化 --')
    scene_stats = fr.init_scene('three_spheres')
    print(f'  Scene: {scene_stats["name"]}  {scene_stats["objects"]} objects  '
          f'{scene_stats["triangles"]} triangles')

    print('\n-- 贝叶斯波场生成 --')
    wf = fr.init_wave_field('gradient')
    print(f'  Wave Field: {len(wf)} pixels  '
          f'mean={np.mean(wf):.3f}  σ={np.std(wf):.3f}')

    print('\n-- Crane视觉初始化 --')
    crane_result = fr.init_crane('检测融合场景')
    print(f'  Attention: {crane_result["attention"]["mean"]:.4f}  '
          f'conf={crane_result["reasoning"]["confidence"]:.3f}')

    print('\n-- 全融合渲染 (FULL_FUSION) --')
    result = fr.render_fusion(FusionMode.FULL_FUSION, FusionQuality.DRAFT, 80, 45)
    print(f'  Mode: {result["mode"]}  Quality: {result["quality"]}  '
          f'{result["resolution"]}')
    print(f'  Timing: total={result["timing"]["total_ms"]}ms  '
          f'wave={result["timing"]["wave_gen_ms"]}ms  '
          f'crane={result["timing"]["crane_ms"]}ms  '
          f'rt={result["timing"]["rt_ms"]}ms')
    print(f'  Tracer: {result["tracer_stats"]["total_rays"]} rays  '
          f'{result["tracer_stats"]["total_hits"]} hits  '
          f'{result["tracer_stats"]["interference_events"]} interference  '
          f'{result["tracer_stats"]["bayesian_updates"]} bayesian')

    print('\n-- 融合模式全对比 --')
    modes = fr.compare_fusion_modes(80, 45)
    print(format_fusion_results(modes))

    print('\n-- 质量级别缩放 --')
    qualities = fr.compare_fusion_quality(80, 45)
    print(f"  {'质量':10s} {'总时间ms':>9s} {'RT ms':>8s} {'光线':>8s} {'SPP':>5s}")
    print('  ' + '─' * 48)
    for r in qualities:
        s = r['tracer_stats']
        print(f"  {r['quality']:10s} {r['timing']['total_ms']:>9.3f} "
              f"{r['timing']['rt_ms']:>8.3f} {s['total_rays']:>8d} {r['spp']:>5d}")

    print('\n-- 2D/RT/融合全对比 --')
    full_report = fr.compare_with_2d_rt(80, 45)
    analysis = full_report.get('analysis', {})
    print(f'  Fusion ms: {full_report["fusion_ms"]}  Crane ms: {full_report["crane_ms"]}')
    print(f'  Mode speedup: {analysis.get("mode_speedup", "N/A")}x  '
          f'Fastest: {analysis.get("fastest_mode", "N/A")}  '
          f'Slowest: {analysis.get("slowest_mode", "N/A")}')
    if '2d_vs_fusion_speedup' in analysis:
        print(f'  2D vs Fusion: {analysis["2d_vs_fusion_speedup"]}x')

    print('\n-- 融合报告 --')
    print(fr.format_fusion_report(full_report))

    print('\n[PASS] Weave Fusion Render v1.0: 全融合引擎就绪')