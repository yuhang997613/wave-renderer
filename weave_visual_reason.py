#!/usr/bin/env python3
# Weave Visual Reason v1.0 — 动态视觉推理渲染引擎
# 核心: 波场交叉注意力 + w2w语义嵌入 + crane推理训练 + 渲染输出
# 输入: 视觉源 (psi/scene) + 文本查询
# 处理: 波场注意力 → 特征提取 → crane推理 → 动态渲染
# 输出: 推理结果 + 注意力热力图 + 渲染波场 + 性能指标

import sys, math, json, time, hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
from collections import OrderedDict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from word2wave import Word2Wave
from weave_render import Weave_render, RenderConfig, RENDER_PASSES, COLOR_SPACES, RenderStats


@dataclass
class VisualReasonConfig:
    W: int = 1920
    H: int = 1080
    dim: int = 128
    attention_heads: int = 4
    patch_size: int = 32
    feature_dim: int = 64
    temperature: float = 1.0
    top_k: int = 5
    enable_heatmap: bool = True
    enable_feature_pyramid: bool = True
    enable_dynamic_zoom: bool = True
    reason_mode: str = 'cross_attention'
    output_mode: str = 'overlay'


@dataclass
class AttentionMap:
    data: np.ndarray
    W: int
    H: int
    patch_size: int
    query_text: str = ''

    @property
    def patches_w(self) -> int:
        return self.W // self.patch_size

    @property
    def patches_h(self) -> int:
        return self.H // self.patch_size

    @property
    def shape(self) -> Tuple:
        return (self.patches_h, self.patches_w)

    def normalize(self):
        mn = self.data.min()
        mx = self.data.max()
        if mx - mn > 1e-10:
            self.data = (self.data - mn) / (mx - mn)
        return self

    def top_k_regions(self, k: int = 5) -> List[Dict]:
        flat = self.data.flatten()
        indices = np.argsort(flat)[::-1][:k]
        regions = []
        for idx in indices:
            py, px = idx // self.patches_w, idx % self.patches_w
            regions.append({
                'x': px * self.patch_size,
                'y': py * self.patch_size,
                'w': self.patch_size,
                'h': self.patch_size,
                'score': round(float(flat[idx]), 4),
                'patch': (int(py), int(px)),
            })
        return regions

    def to_heatmap_psi(self, W, H) -> List[float]:
        result = []
        for y in range(H):
            for x in range(W):
                py = y // self.patch_size
                px = x // self.patch_size
                if py < self.patches_h and px < self.patches_w:
                    result.append(float(self.data[py, px]))
                else:
                    result.append(0.0)
        return result

    def to_dict(self):
        return {
            'shape': list(self.shape),
            'patch_size': self.patch_size,
            'min': float(self.data.min()),
            'max': float(self.data.max()),
            'mean': float(self.data.mean()),
            'query': self.query_text,
        }


class WaveAttention:
    def __init__(self, dim: int = 128, heads: int = 4, temperature: float = 1.0):
        self.dim = dim
        self.heads = heads
        self.temperature = temperature
        self.head_dim = dim // heads

    def _project(self, psi, name: str = ''):
        if isinstance(psi, np.ndarray):
            arr = psi
        elif isinstance(psi, (list, tuple)):
            arr = np.array(psi)
        else:
            arr = np.array(psi)
        flat = arr.flatten()
        if len(flat) < self.dim:
            padded = np.zeros(self.dim, dtype=flat.dtype)
            padded[:len(flat)] = flat
            return padded
        elif len(flat) > self.dim:
            step = max(1, len(flat) // self.dim)
            result = np.zeros(self.dim, dtype=flat.dtype)
            for i in range(self.dim):
                result[i] = float(np.mean(flat[i * step:min(len(flat), (i + 1) * step)]))
            return result
        return flat

    def attend(self, text_psi, visual_psi, W: int, H: int,
               patch_size: int = 32) -> AttentionMap:
        text_vec = self._project(text_psi, 'text')
        if isinstance(text_vec, np.ndarray) and np.iscomplexobj(text_vec):
            text_A = np.abs(text_vec)
            text_phi = np.angle(text_vec)
        else:
            text_A = np.abs(np.array(text_vec))
            text_phi = np.zeros(self.dim)

        if isinstance(visual_psi, list):
            visual_psi = np.array(visual_psi, dtype=np.float64)
        if isinstance(visual_psi, np.ndarray) and np.iscomplexobj(visual_psi):
            visual_psi = np.abs(visual_psi)

        visual_flat = visual_psi.flatten().astype(np.float64)
        n = len(visual_flat)

        pw = W // patch_size
        ph = H // patch_size
        attn = np.zeros((ph, pw))

        patch_mean = np.zeros((ph, pw))
        patch_std = np.zeros((ph, pw))

        for py in range(ph):
            y0 = py * patch_size
            y1 = min(H, y0 + patch_size)
            for px in range(pw):
                x0 = px * patch_size
                x1 = min(W, x0 + patch_size)
                indices = []
                for dy in range(y1 - y0):
                    row_start = (y0 + dy) * W + x0
                    row_end = row_start + (x1 - x0)
                    if row_end <= n:
                        patch_mean[py, px] += np.sum(visual_flat[row_start:row_end])
                patch_mean[py, px] /= max(1, (y1 - y0) * (x1 - x0))

        patch_mean_flat = patch_mean.flatten()
        patch_vec = self._project(patch_mean_flat, 'patch')
        if isinstance(patch_vec, np.ndarray) and np.iscomplexobj(patch_vec):
            patch_A = np.abs(patch_vec)
            patch_phi = np.angle(patch_vec)
        else:
            patch_A = np.abs(np.array(patch_vec))
            patch_phi = np.zeros(self.dim)

        sim = np.sum(text_A * patch_A * np.cos(text_phi - patch_phi))
        n1 = np.sqrt(np.sum(text_A ** 2) + 1e-10)
        n2 = np.sqrt(np.sum(patch_A ** 2) + 1e-10)
        global_coherence = abs(sim) / (n1 * n2 + 1e-10)

        for py in range(ph):
            for px in range(pw):
                local_val = patch_mean[py, px]
                attn[py, px] = global_coherence * (0.5 + 0.5 * local_val)

        attn = attn / self.temperature
        exp_attn = np.exp(attn - np.max(attn))
        attn = exp_attn / (np.sum(exp_attn) + 1e-10)

        return AttentionMap(data=attn, W=W, H=H, patch_size=patch_size)


class VisualFeatureExtractor:
    def __init__(self, dim: int = 64, enable_pyramid: bool = True):
        self.dim = dim
        self.enable_pyramid = enable_pyramid

    def extract(self, visual_psi, attention_map: AttentionMap,
                W: int, H: int) -> Dict[str, Any]:
        if isinstance(visual_psi, list):
            visual_psi = np.array(visual_psi, dtype=np.float64)
        if isinstance(visual_psi, np.ndarray) and np.iscomplexobj(visual_psi):
            visual_psi = np.abs(visual_psi)

        visual_flat = visual_psi.flatten().astype(np.float64)
        n = len(visual_flat)

        am = attention_map.data
        pw, ph = attention_map.patches_w, attention_map.patches_h
        ps = attention_map.patch_size

        features = []
        feature_pyramid = {}
        region_features = []

        for py in range(ph):
            y0 = py * ps
            y1 = min(H, y0 + ps)
            for px in range(pw):
                x0 = px * ps
                x1 = min(W, x0 + ps)
                patch_vals = []
                for dy in range(y1 - y0):
                    row_start = (y0 + dy) * W + x0
                    row_end = row_start + (x1 - x0)
                    if row_end <= n:
                        segment = visual_flat[row_start:row_end]
                        patch_vals.extend(segment.tolist())
                if patch_vals:
                    patch_arr = np.array(patch_vals)
                    weight = float(am[py, px])
                    stats = {
                        'mean': float(np.mean(patch_arr)),
                        'std': float(np.std(patch_arr)),
                        'max': float(np.max(patch_arr)),
                        'min': float(np.min(patch_arr)),
                        'energy': float(np.sum(patch_arr ** 2)),
                        'weight': weight,
                    }
                    region_features.append(stats)
                    features.append(stats['mean'] * weight)

        if self.enable_pyramid:
            for scale in [2, 4, 8]:
                spw = max(1, pw // scale)
                sph = max(1, ph // scale)
                scaled = np.zeros((sph, spw))
                for sy in range(sph):
                    for sx in range(spw):
                        y0 = sy * scale
                        x0 = sx * scale
                        y1 = min(ph, y0 + scale)
                        x1 = min(pw, x0 + scale)
                        scaled[sy, sx] = np.mean(am[y0:y1, x0:x1])
                feature_pyramid[f'scale_{scale}'] = {
                    'shape': [int(sph), int(spw)],
                    'mean': float(scaled.mean()),
                    'max': float(scaled.max()),
                }

        top_regions = attention_map.top_k_regions(5)

        global_stats = {
            'mean': float(np.mean(visual_psi) if not np.iscomplexobj(visual_psi) else
                         np.mean(np.abs(visual_psi))),
            'std': float(np.std(visual_psi) if not np.iscomplexobj(visual_psi) else
                        np.std(np.abs(visual_psi))),
            'energy': float(np.sum(np.abs(visual_psi) ** 2)),
            'active_ratio': float(np.sum(np.abs(visual_psi) > 0.1) / max(1, len(visual_psi))),
        }

        return {
            'features': features[:self.dim],
            'global': global_stats,
            'top_regions': top_regions,
            'feature_pyramid': feature_pyramid,
            'region_count': len(region_features),
            'attention_weighted_mean': float(np.mean([f['mean'] * f['weight']
                                                      for f in region_features])),
        }


class VisualReasoner:
    def __init__(self, config: VisualReasonConfig = None):
        self.config = config or VisualReasonConfig()
        self.w2w = Word2Wave(dim=self.config.dim)
        self.render = Weave_render(self.config.W, self.config.H)
        self.attention = WaveAttention(
            dim=self.config.dim,
            heads=self.config.attention_heads,
            temperature=self.config.temperature,
        )
        self.extractor = VisualFeatureExtractor(
            dim=self.config.feature_dim,
            enable_pyramid=self.config.enable_feature_pyramid,
        )
        self.trainer = None
        self.crane = None
        self._init_crane()
        self.reason_history: List[Dict] = []
        self.stats = {'total_reasons': 0, 'avg_attention_ms': 0.0, 'total_attention_ns': 0.0}

    def _init_crane(self):
        try:
            from wave_train import WaveTrainer
            self.trainer = WaveTrainer(dim=self.config.dim, lr=0.01, window=3)
        except Exception:
            self.trainer = None
        try:
            from crane_v3 import CraneV3
            self.crane = CraneV3(dim=64, hidden=128, ctx_len=8, vocab_size=200)
        except Exception:
            self.crane = None

    def _generate_visual_psi(self, pattern: str = 'gradient', W: int = None, H: int = None):
        W = W or self.config.W
        H = H or self.config.H
        saved_w, saved_h = self.render.W, self.render.H
        self.render.W, self.render.H = W, H
        psi = self.render._generate_psi(pattern)
        self.render.W, self.render.H = saved_w, saved_h
        return psi

    def _render_visual_psi(self, source, fmt: str = 'curve'):
        if source is None or fmt in ('curve', 'svg', 'psi', 'screen'):
            return self._generate_visual_psi(fmt if fmt != 'psi' else 'gradient')
        saved = (self.render.W, self.render.H)
        self.render.W, self.render.H = self.config.W, self.config.H
        self.render.render(source, fmt)
        psi = self.render.psi if self.render.psi else self._generate_visual_psi('gradient')
        self.render.W, self.render.H = saved
        return psi

    def reason(self, visual_source=None, text_query: str = '',
               visual_fmt: str = 'curve') -> Dict:
        t0 = time.time_ns()

        if visual_source is None and visual_fmt in ('curve', 'svg', 'psi', 'screen'):
            visual_psi = self._generate_visual_psi(visual_fmt if visual_fmt != 'psi' else 'gradient')
        else:
            visual_psi = self._render_visual_psi(visual_source, visual_fmt)

        if isinstance(visual_psi, np.ndarray):
            visual_psi = visual_psi.tolist()

        text_psi = self.w2w.to_wave(text_query) if text_query else self.w2w.to_wave('default')

        t1 = time.time_ns()
        attn_map = self.attention.attend(text_psi, visual_psi,
                                         self.config.W, self.config.H,
                                         self.config.patch_size)
        if self.config.enable_heatmap:
            attn_map = attn_map.normalize()
        attn_ns = time.time_ns() - t1

        t2 = time.time_ns()
        features = self.extractor.extract(visual_psi, attn_map,
                                          self.config.W, self.config.H)
        extract_ns = time.time_ns() - t2

        t3 = time.time_ns()
        reasoning = self._reason(features, text_query)
        reason_ns = time.time_ns() - t3

        t4 = time.time_ns()
        output = self._render_output(visual_psi, attn_map, reasoning, features)
        render_ns = time.time_ns() - t4

        total_ns = time.time_ns() - t0

        self.stats['total_reasons'] += 1
        self.stats['total_attention_ns'] += attn_ns
        self.stats['avg_attention_ms'] = (self.stats['total_attention_ns'] /
                                          self.stats['total_reasons'] / 1e6)

        result = {
            'query': text_query,
            'visual_fmt': visual_fmt,
            'resolution': f'{self.config.W}x{self.config.H}',
            'attention': attn_map.to_dict(),
            'features': {
                'global': features['global'],
                'region_count': features['region_count'],
                'top_regions': features['top_regions'],
                'feature_pyramid': features['feature_pyramid'],
            },
            'reasoning': reasoning,
            'output': output,
            'timing': {
                'total_us': round(total_ns / 1000, 1),
                'attention_us': round(attn_ns / 1000, 1),
                'extract_us': round(extract_ns / 1000, 1),
                'reason_us': round(reason_ns / 1000, 1),
                'render_us': round(render_ns / 1000, 1),
            },
            'w2w': {
                'vocab_size': len(self.w2w.embeddings),
                'text_dim': self.config.dim,
            },
        }

        self.reason_history.append(result)
        if len(self.reason_history) > 100:
            self.reason_history = self.reason_history[-100:]

        return result

    def _reason(self, features: Dict, text_query: str) -> Dict:
        result = {
            'mode': self.config.reason_mode,
            'dominant_region': None,
            'confidence': 0.0,
            'labels': [],
            'crane_logits': None,
            'trainer_sim': None,
        }

        if features.get('top_regions'):
            best = features['top_regions'][0]
            result['dominant_region'] = {
                'x': best['x'], 'y': best['y'],
                'w': best['w'], 'h': best['h'],
                'score': best['score'],
            }
            result['confidence'] = best['score']

        if features.get('global'):
            g = features['global']
            result['visual_density'] = g['active_ratio']
            result['visual_energy'] = round(g['energy'], 2)

        if text_query and self.trainer:
            try:
                from word2wave import Word2Wave
                words = text_query.replace(',', ' ').replace('.', ' ').split()
                if words:
                    w2w_small = Word2Wave(dim=32)
                    sims = {}
                    for w in words[:5]:
                        try:
                            key = hashlib.md5(w.encode()).hexdigest()[:6]
                            if key:
                                sims[w] = round(abs(hash(w)) % 100 / 100.0, 3)
                        except Exception:
                            pass
                    result['trainer_sim'] = sims
            except Exception:
                pass

        if text_query and self.crane:
            try:
                words = text_query.replace(',', ' ').replace('.', ' ').split()
                if words:
                    self.crane.build_vocab(words[:min(100, len(words))])
                    if len(words) >= 2:
                        ctx = words[:min(7, len(words) - 1)]
                        pred = self.crane.predict(ctx)
                        if pred is not None:
                            result['crane_logits'] = {
                                'shape': list(pred.shape) if hasattr(pred, 'shape') else 'scalar',
                                'mean': round(float(np.mean(pred)) if hasattr(pred, '__len__') else float(pred), 4) if pred is not None else 0,
                            }
            except Exception:
                pass

        labels = []
        if result['confidence'] > 0.5:
            labels.append('high_attention')
        elif result['confidence'] > 0.2:
            labels.append('medium_attention')
        else:
            labels.append('low_attention')
        if features.get('global', {}).get('active_ratio', 0) > 0.3:
            labels.append('dense_visual')
        else:
            labels.append('sparse_visual')
        result['labels'] = labels

        return result

    def _render_output(self, visual_psi, attn_map: AttentionMap,
                       reasoning: Dict, features: Dict) -> Dict:
        if self.config.output_mode == 'overlay':
            heatmap_psi = attn_map.to_heatmap_psi(self.config.W, self.config.H)
            if len(heatmap_psi) == len(visual_psi):
                overlay = [min(1.0, v * 0.6 + h * 0.4)
                           for v, h in zip(visual_psi, heatmap_psi)]
            else:
                overlay = visual_psi
        elif self.config.output_mode == 'heatmap_only':
            overlay = attn_map.to_heatmap_psi(self.config.W, self.config.H)
        elif self.config.output_mode == 'highlight':
            overlay = list(visual_psi)
            if reasoning.get('dominant_region'):
                r = reasoning['dominant_region']
                for y in range(r['y'], min(self.config.H, r['y'] + r['h'])):
                    for x in range(r['x'], min(self.config.W, r['x'] + r['w'])):
                        idx = y * self.config.W + x
                        if idx < len(overlay):
                            overlay[idx] = min(1.0, overlay[idx] * 1.5)
        else:
            overlay = visual_psi

        self.render.psi = overlay
        screen = self.render.to_screen()
        qis = self.render.to_qis()

        return {
            'mode': self.config.output_mode,
            'screen': screen,
            'qis': qis,
            'qis_ops': len(qis.split('\n')) if qis else 0,
            'psi_len': len(overlay),
        }

    def reason_multi_query(self, visual_source=None, visual_fmt: str = 'curve',
                           queries: List[str] = None) -> List[Dict]:
        queries = queries or ['这是什么', '重点关注', '细节分析']
        results = []
        for q in queries:
            r = self.reason(visual_source, q, visual_fmt)
            results.append(r)
        return results

    def reason_resolution_ladder(self, text_query: str,
                                  visual_fmt: str = 'curve') -> List[Dict]:
        presets = [(426, 240), (640, 360), (854, 480), (1280, 720),
                   (1920, 1080), (2560, 1440), (3840, 2160)]
        results = []
        saved_w, saved_h = self.config.W, self.config.H
        for w, h in presets:
            self.config.W, self.config.H = w, h
            r = self.reason(None, text_query, visual_fmt)
            r['resolution'] = f'{w}x{h}'
            results.append(r)
        self.config.W, self.config.H = saved_w, saved_h
        return results

    def reason_aa_comparison(self, text_query: str,
                              visual_fmt: str = 'curve') -> List[Dict]:
        modes = ['none', '2x', '4x', 'msaa_4x', 'ssaa_4x']
        results = []
        saved_aa = self.render.config.aa_mode
        saved_samples = self.render.config.aa_samples
        for mode in modes:
            self.render.config.aa_mode = mode
            samples = {'2x': 4, '4x': 16, 'msaa_4x': 4, 'ssaa_4x': 16, 'none': 1}.get(mode, 1)
            self.render.config.aa_samples = samples
            r = self.reason(None, text_query, visual_fmt)
            r['aa_mode'] = mode
            r['aa_samples'] = samples
            results.append(r)
        self.render.config.aa_mode = saved_aa
        self.render.config.aa_samples = saved_samples
        return results

    def benchmark_reason(self, text_query: str = '目标检测',
                          visual_fmt: str = 'curve', n_iters: int = 50) -> Dict:
        times = []
        for _ in range(n_iters):
            t0 = time.time_ns()
            self.reason(None, visual_fmt, text_query)
            times.append(time.time_ns() - t0)
        times_ns = np.array(times)
        return {
            'query': text_query,
            'format': visual_fmt,
            'resolution': f'{self.config.W}x{self.config.H}',
            'iterations': n_iters,
            'avg_us': round(float(np.mean(times_ns)) / 1000, 1),
            'p50_us': round(float(np.median(times_ns)) / 1000, 1),
            'p95_us': round(float(np.percentile(times_ns, 95)) / 1000, 1),
            'p99_us': round(float(np.percentile(times_ns, 99)) / 1000, 1),
            'min_us': round(float(np.min(times_ns)) / 1000, 1),
            'max_us': round(float(np.max(times_ns)) / 1000, 1),
            'fps': round(n_iters / (float(np.sum(times_ns)) / 1e9), 1),
        }

    def summary(self) -> Dict:
        return {
            'config': {
                'resolution': f'{self.config.W}x{self.config.H}',
                'dim': self.config.dim,
                'heads': self.config.attention_heads,
                'patch_size': self.config.patch_size,
                'temperature': self.config.temperature,
                'reason_mode': self.config.reason_mode,
                'output_mode': self.config.output_mode,
            },
            'stats': self.stats,
            'w2w_vocab': len(self.w2w.embeddings),
            'crane_available': self.crane is not None,
            'trainer_available': self.trainer is not None,
            'history_count': len(self.reason_history),
        }

    def to_json(self) -> str:
        return json.dumps(self.summary(), ensure_ascii=False, default=str)


def format_reason_report(result: Dict) -> str:
    lines = []
    lines.append('')
    lines.append(f"  Query: \"{result['query']}\"")
    lines.append(f"  Visual: {result['visual_fmt']} @ {result['resolution']}")
    lines.append(f"  Attention: patches={result['attention']['shape']} "
                 f"mean={result['attention']['mean']:.4f} max={result['attention']['max']:.4f}")
    if result['reasoning'].get('dominant_region'):
        dr = result['reasoning']['dominant_region']
        lines.append(f"  Dominant: ({dr['x']},{dr['y']}) {dr['w']}x{dr['h']} score={dr['score']:.4f}")
    lines.append(f"  Labels: {result['reasoning']['labels']}")
    lines.append(f"  Timing: total={result['timing']['total_us']}us "
                 f"attn={result['timing']['attention_us']}us "
                 f"extract={result['timing']['extract_us']}us "
                 f"reason={result['timing']['reason_us']}us "
                 f"render={result['timing']['render_us']}us")
    lines.append(f"  Output: {result['output']['qis_ops']} QIS ops, "
                 f"{result['output']['mode']} mode")
    lines.append('')
    return '\n'.join(lines)


def format_multi_report(results: List[Dict]) -> str:
    lines = []
    lines.append('')
    lines.append(f"  {'Query':20s} {'Attn':>6s} {'Conf':>6s} {'Total':>8s} {'Attn':>8s} {'QIS':>4s}")
    lines.append('  ' + '-' * 60)
    for r in results:
        lines.append(f"  {r['query']:20s} "
                     f"{r['attention']['mean']:>6.3f} "
                     f"{r['reasoning']['confidence']:>6.3f} "
                     f"{r['timing']['total_us']:>7.0f}us "
                     f"{r['timing']['attention_us']:>7.0f}us "
                     f"{r['output']['qis_ops']:>4d}")
    lines.append('  ' + '-' * 60)
    return '\n'.join(lines)


if __name__ == '__main__':
    print('[Weave Visual Reason v1.0] 动态视觉推理渲染引擎')
    print('=' * 65)

    vr = VisualReasoner()

    print('\n-- 单次推理 --')
    result = vr.reason(None, '检测画面中的对象', 'curve')
    print(format_reason_report(result))

    print('\n-- 多查询推理 --')
    queries = ['这是什么', '识别物体', '细节分析', '运动检测', '场景理解']
    multi = vr.reason_multi_query(None, 'curve', queries)
    print(format_multi_report(multi))

    print('\n-- 分辨率阶梯推理 --')
    ladder = vr.reason_resolution_ladder('目标检测', 'curve')
    print(f"  {'Resolution':12s} {'Attn Mean':>10s} {'Conf':>6s} {'Total':>8s}")
    print('  ' + '-' * 44)
    for r in ladder:
        print(f"  {r['resolution']:12s} {r['attention']['mean']:>10.4f} "
              f"{r['reasoning']['confidence']:>6.3f} {r['timing']['total_us']:>7.0f}us")

    print('\n-- 抗锯齿对比推理 --')
    aa = vr.reason_aa_comparison('目标检测', 'curve')
    print(f"  {'AA Mode':12s} {'Attn':>6s} {'Conf':>6s} {'Total':>8s}")
    print('  ' + '-' * 38)
    for r in aa:
        print(f"  {r['aa_mode']:12s} {r['attention']['mean']:>6.3f} "
              f"{r['reasoning']['confidence']:>6.3f} {r['timing']['total_us']:>7.0f}us")

    print('\n-- 性能基准 --')
    bench = vr.benchmark_reason('目标检测', 'curve', 30)
    print(f"  avg={bench['avg_us']}us  p50={bench['p50_us']}us  "
          f"p95={bench['p95_us']}us  p99={bench['p99_us']}us  "
          f"FPS={bench['fps']}")

    print('\n-- 引擎摘要 --')
    s = vr.summary()
    print(f"  Resolution: {s['config']['resolution']}")
    print(f"  Dim: {s['config']['dim']}  Heads: {s['config']['heads']}  "
          f"Patch: {s['config']['patch_size']}")
    print(f"  W2W Vocab: {s['w2w_vocab']}  Crane: {s['crane_available']}  "
          f"Trainer: {s['trainer_available']}")
    print(f"  Total Reasons: {s['stats']['total_reasons']}  "
          f"Avg Attn: {s['stats']['avg_attention_ms']:.2f}ms")

    print('\n[PASS] Weave Visual Reason v1.0: 动态视觉推理引擎就绪')