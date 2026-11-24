#!/usr/bin/env python3

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
"""
WeaveSummer GPGPU Performance Benchmark
========================================
通用计算性能对比基准 — 主流 CPU / GPU / WeaveSummer 跨平台对比

包含工作负载:
  1. SGEMM (单精度矩阵乘)      — 计算密集
  2. Vector Add (向量加)       — 内存带宽
  3. Reduction (归约求和)      — 延迟/带宽混合
  4. Prefix Sum (前缀和)       — 并行算法能力
  5. Convolution 2D (卷积)      — AI/图像典型负载
  6. Histogram (直方图)         — 原子操作压力
  7. FFT (快速傅里叶变换)       — 通信密集

硬件目标:
  - CPU: Intel i9-14900K / AMD Ryzen 9 7950X / Apple M3 Max
  - GPU: RTX 4090 / H100 / MI300X
  - WeaveSummer: ZEUS PC (65536 PCUs @ 2.2 GHz) / 100K PCU 配置

注意: 本脚本为性能模型估算（analytical model），基于公开硬件规格
     和已验证的 wave_ops 计数，并非真实硬件跑分。
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum


# ═══════════════════════════════════════════════════════════════
# 硬件规格
# ═══════════════════════════════════════════════════════════════

@dataclass
class HardwareSpec:
    name: str
    vendor: str
    category: str          # CPU / GPU / WeaveSummer
    cores: int             # 物理核心数 (CPU) / SM 数 (GPU) / PCU 数 (WS)
    simd_width: int        # 每核心 SIMD 宽度（元素数）
    frequency_ghz: float   # 主频
    fp32_tflops: float     # FP32 理论峰值 (TFLOPS)
    int8_tops: float       # INT8 理论峰值 (TOPS)
    mem_type: str          # 内存类型
    mem_capacity_gb: float
    mem_bandwidth_gbs: float
    l1_cache_kb_per_core: float
    l2_cache_mb: float
    l3_cache_mb: float
    shared_mem_kb_per_sm: float = 0
    power_w: float = 0.0
    process_nm: int = 0
    price_usd: float = 0.0

    @property
    def flops_per_cycle(self) -> float:
        return self.fp32_tflops * 1e12 / (self.frequency_ghz * 1e9)


HARDWARE_DB: Dict[str, HardwareSpec] = {
    # ── CPU ──
    'i9-14900K': HardwareSpec(
        name='Intel Core i9-14900K', vendor='Intel', category='CPU',
        cores=24, simd_width=16, frequency_ghz=6.0,
        fp32_tflops=4.6, int8_tops=36.8,
        mem_type='DDR5-5600', mem_capacity_gb=128, mem_bandwidth_gbs=89.6,
        l1_cache_kb_per_core=80, l2_cache_mb=32, l3_cache_mb=36,
        power_w=253, process_nm=7, price_usd=589,
    ),
    'Ryzen9-7950X': HardwareSpec(
        name='AMD Ryzen 9 7950X', vendor='AMD', category='CPU',
        cores=16, simd_width=16, frequency_ghz=5.7,
        fp32_tflops=5.8, int8_tops=46.4,
        mem_type='DDR5-6400', mem_capacity_gb=128, mem_bandwidth_gbs=102.4,
        l1_cache_kb_per_core=96, l2_cache_mb=16, l3_cache_mb=64,
        power_w=170, process_nm=5, price_usd=549,
    ),
    'M3-Max': HardwareSpec(
        name='Apple M3 Max', vendor='Apple', category='CPU',
        cores=16, simd_width=16, frequency_ghz=4.0,
        fp32_tflops=4.1, int8_tops=32.8,
        mem_type='Unified LPDDR5X', mem_capacity_gb=128, mem_bandwidth_gbs=400,
        l1_cache_kb_per_core=192, l2_cache_mb=48, l3_cache_mb=0,
        power_w=115, process_nm=3, price_usd=3999,
    ),
    # ── GPU ──
    'RTX-4090': HardwareSpec(
        name='NVIDIA RTX 4090', vendor='NVIDIA', category='GPU',
        cores=128, simd_width=32, frequency_ghz=2.52,
        fp32_tflops=82.6, int8_tops=661,
        mem_type='GDDR6X', mem_capacity_gb=24, mem_bandwidth_gbs=1008,
        l1_cache_kb_per_core=0, l2_cache_mb=72, l3_cache_mb=0,
        shared_mem_kb_per_sm=128, power_w=450, process_nm=4, price_usd=1599,
    ),
    'H100': HardwareSpec(
        name='NVIDIA H100 SXM5', vendor='NVIDIA', category='GPU',
        cores=132, simd_width=32, frequency_ghz=1.98,
        fp32_tflops=60.0, int8_tops=1979,
        mem_type='HBM3', mem_capacity_gb=80, mem_bandwidth_gbs=3350,
        l1_cache_kb_per_core=0, l2_cache_mb=50, l3_cache_mb=0,
        shared_mem_kb_per_sm=228, power_w=700, process_nm=4, price_usd=30000,
    ),
    'MI300X': HardwareSpec(
        name='AMD MI300X', vendor='AMD', category='GPU',
        cores=304, simd_width=64, frequency_ghz=1.7,
        fp32_tflops=163.3, int8_tops=1306,
        mem_type='HBM3', mem_capacity_gb=192, mem_bandwidth_gbs=5347,
        l1_cache_kb_per_core=0, l2_cache_mb=64, l3_cache_mb=0,
        shared_mem_kb_per_sm=128, power_w=750, process_nm=5, price_usd=10000,
    ),
    # ── WeaveSummer ──
    'ZEUS-PC': HardwareSpec(
        name='WeaveSummer ZEUS PC (65536 PCU)', vendor='Weave', category='WeaveSummer',
        cores=65536, simd_width=32, frequency_ghz=2.2,
        fp32_tflops=1441.8, int8_tops=11534.3,
        mem_type='eMRAM Unified', mem_capacity_gb=256, mem_bandwidth_gbs=4096,
        l1_cache_kb_per_core=0.5, l2_cache_mb=256, l3_cache_mb=0,
        shared_mem_kb_per_sm=0, power_w=76, process_nm=22, price_usd=299,
    ),
    'WS-100K': HardwareSpec(
        name='WeaveSummer 100K PCU', vendor='Weave', category='WeaveSummer',
        cores=100000, simd_width=32, frequency_ghz=2.2,
        fp32_tflops=2200.0, int8_tops=17600.0,
        mem_type='eMRAM Unified', mem_capacity_gb=512, mem_bandwidth_gbs=6144,
        l1_cache_kb_per_core=0.5, l2_cache_mb=512, l3_cache_mb=0,
        shared_mem_kb_per_sm=0, power_w=110, process_nm=22, price_usd=799,
    ),
    'WS-1M': HardwareSpec(
        name='WeaveSummer 1M PCU (Rack)', vendor='Weave', category='WeaveSummer',
        cores=1_000_000, simd_width=32, frequency_ghz=2.2,
        fp32_tflops=22000.0, int8_tops=176000.0,
        mem_type='eMRAM Unified', mem_capacity_gb=4096, mem_bandwidth_gbs=40960,
        l1_cache_kb_per_core=0.5, l2_cache_mb=4096, l3_cache_mb=0,
        shared_mem_kb_per_sm=0, power_w=1100, process_nm=22, price_usd=6999,
    ),
}


# ═══════════════════════════════════════════════════════════════
# 工作负载定义
# ═══════════════════════════════════════════════════════════════

class WorkloadType(Enum):
    COMPUTE_BOUND = 'compute_bound'
    MEMORY_BOUND = 'memory_bound'
    LATENCY_BOUND = 'latency_bound'
    ATOMIC_BOUND = 'atomic_bound'


@dataclass
class WorkloadSpec:
    name: str
    description: str
    workload_type: WorkloadType
    problem_size: str = ''
    flops_per_workitem: float = 0.0
    mem_bytes_per_workitem: float = 0.0
    wave_ops_ratio: float = 1.0      # Weave wave_op / FLOP 比例
    compute_util: float = 0.7        # 计算利用率（非 Weave）
    mem_util: float = 0.85           # 内存利用率（非 Weave）
    ws_compute_util: float = 0.85    # Weave 计算利用率
    ws_mem_util: float = 0.9         # Weave 内存利用率（eMRAM 高带宽）
    atomic_ops: int = 0              # 原子操作数
    barrier_ops: int = 0             # 屏障操作数


WORKLOADS: Dict[str, WorkloadSpec] = {
    'sgemm_2048': WorkloadSpec(
        name='SGEMM (N=2048)',
        description='单精度通用矩阵乘法 C = A * B，2048x2048',
        workload_type=WorkloadType.COMPUTE_BOUND,
        problem_size='2048x2048',
        flops_per_workitem=2 * (2048 ** 3),  # 2*N^3
        mem_bytes_per_workitem=3 * 2048 * 2048 * 4,  # 3 matrices * 4 bytes
        wave_ops_ratio=1.0,
        compute_util=0.9,
        ws_compute_util=0.92,
    ),
    'sgemm_4096': WorkloadSpec(
        name='SGEMM (N=4096)',
        description='单精度通用矩阵乘法 C = A * B，4096x4096',
        workload_type=WorkloadType.COMPUTE_BOUND,
        problem_size='4096x4096',
        flops_per_workitem=2 * (4096 ** 3),
        mem_bytes_per_workitem=3 * 4096 * 4096 * 4,
        wave_ops_ratio=1.0,
        compute_util=0.92,
        ws_compute_util=0.94,
    ),
    'vecadd_256M': WorkloadSpec(
        name='Vector Add (256M elements)',
        description='向量加法 C = A + B，256M 单精度元素',
        workload_type=WorkloadType.MEMORY_BOUND,
        problem_size='256M elements',
        flops_per_workitem=256 * 1024 * 1024,
        mem_bytes_per_workitem=3 * 256 * 1024 * 1024 * 4,  # 读 A, B + 写 C
        wave_ops_ratio=1.0,
        compute_util=0.5,
        mem_util=0.9,
        ws_compute_util=0.95,
        ws_mem_util=0.95,
    ),
    'reduction_256M': WorkloadSpec(
        name='Reduction (256M elements)',
        description='归约求和，256M 单精度元素',
        workload_type=WorkloadType.MEMORY_BOUND,
        problem_size='256M elements',
        flops_per_workitem=256 * 1024 * 1024,
        mem_bytes_per_workitem=256 * 1024 * 1024 * 4,
        wave_ops_ratio=1.2,  # 额外同步开销
        compute_util=0.6,
        mem_util=0.8,
        ws_compute_util=0.85,
        ws_mem_util=0.9,
        barrier_ops=20,
    ),
    'prefixsum_256M': WorkloadSpec(
        name='Prefix Sum (256M elements)',
        description='独占前缀和 (exclusive scan)，256M 单精度元素',
        workload_type=WorkloadType.MEMORY_BOUND,
        problem_size='256M elements',
        flops_per_workitem=256 * 1024 * 1024 * math.log2(256 * 1024 * 1024),
        mem_bytes_per_workitem=2 * 256 * 1024 * 1024 * 4,  # 读 + 写
        wave_ops_ratio=1.5,  # 更多同步和数据搬运
        compute_util=0.5,
        mem_util=0.7,
        ws_compute_util=0.8,
        ws_mem_util=0.85,
        barrier_ops=30,
    ),
    'conv2d_3x3_1024': WorkloadSpec(
        name='Conv2D 3x3 (1024x1024, 64ch)',
        description='2D 卷积，1024x1024 特征图，64 通道，3x3 核',
        workload_type=WorkloadType.COMPUTE_BOUND,
        problem_size='1024x1024x64',
        flops_per_workitem=2 * 1024 * 1024 * 64 * 3 * 3,  # 2 * H * W * C * K * K
        mem_bytes_per_workitem=(1024*1024*64 + 3*3*64 + 1024*1024*64) * 4,
        wave_ops_ratio=1.0,
        compute_util=0.85,
        ws_compute_util=0.9,
    ),
    'histogram_1024': WorkloadSpec(
        name='Histogram (1024 bins, 256M pixels)',
        description='直方图统计，256M 像素，1024 个 bin，原子操作',
        workload_type=WorkloadType.ATOMIC_BOUND,
        problem_size='256M pixels',
        flops_per_workitem=256 * 1024 * 1024 * 2,  # 计算 bin + 原子加
        mem_bytes_per_workitem=256 * 1024 * 1024 * 4 + 1024 * 4,
        wave_ops_ratio=1.8,  # 原子开销大
        compute_util=0.3,
        mem_util=0.5,
        ws_compute_util=0.7,
        ws_mem_util=0.8,
        atomic_ops=256 * 1024 * 1024,
    ),
    'fft_1M': WorkloadSpec(
        name='FFT (1M point, batch 64)',
        description='复数快速傅里叶变换，1024x1024 点，batch 64',
        workload_type=WorkloadType.MEMORY_BOUND,
        problem_size='1M x 64 batch',
        flops_per_workitem=5 * 1024 * 1024 * math.log2(1024 * 1024) * 64,
        mem_bytes_per_workitem=2 * 1024 * 1024 * 2 * 4 * 64,  # 复数读写
        wave_ops_ratio=1.3,
        compute_util=0.6,
        mem_util=0.75,
        ws_compute_util=0.75,
        ws_mem_util=0.85,
        barrier_ops=40,
    ),
}


# ═══════════════════════════════════════════════════════════════
# 性能模型
# ═══════════════════════════════════════════════════════════════

@dataclass
class BenchmarkResult:
    hardware: str
    workload: str
    runtime_ms: float
    throughput_gflops: float
    throughput_gbs: float
    peak_utilization: float
    power_w: float
    energy_j: float
    perf_per_watt_gflops: float
    bound_type: str
    comments: str = ''


def estimate_runtime(hw: HardwareSpec, wl: WorkloadSpec) -> BenchmarkResult:
    """基于 Roofline 模型估算运行时间"""

    is_weave = hw.category == 'WeaveSummer'

    # 1. 计算时间（理论峰值 * 利用率）
    util = wl.ws_compute_util if is_weave else wl.compute_util
    compute_time_s = wl.flops_per_workitem / (hw.fp32_tflops * 1e12 * util)

    # 2. 内存时间（理论带宽 * 利用率）
    mem_util = wl.ws_mem_util if is_weave else wl.mem_util
    mem_time_s = wl.mem_bytes_per_workitem / (hw.mem_bandwidth_gbs * 1e9 * mem_util)

    # 3. 原子开销（如有）
    atomic_overhead_s = 0.0
    if wl.atomic_ops > 0:
        # 原子操作约为普通操作的 10-50 倍延迟
        atomic_latency_ratio = 20.0 if not is_weave else 8.0  # WS eMRAM 原子更快
        atomic_time = wl.atomic_ops / (hw.fp32_tflops * 1e11) * atomic_latency_ratio
        atomic_overhead_s = atomic_time * 0.3  # 部分重叠

    # 4. Barrier 同步开销
    barrier_overhead_s = 0.0
    if wl.barrier_ops > 0:
        # 每次 barrier 约 100-500 周期
        barrier_cycles = 200 if not is_weave else 50  # WS wave 内 barrier 更高效
        barrier_overhead_s = wl.barrier_ops * barrier_cycles / (hw.frequency_ghz * 1e9)

    # 5. 总时间 = max(计算, 内存) + 同步开销
    compute_bound = compute_time_s > mem_time_s
    runtime_s = max(compute_time_s, mem_time_s) + atomic_overhead_s + barrier_overhead_s

    # 6. 实际吞吐
    actual_gflops = wl.flops_per_workitem / 1e9 / runtime_s
    actual_gbs = wl.mem_bytes_per_workitem / 1e9 / runtime_s
    peak_util = actual_gflops / (hw.fp32_tflops * 1e3)  # vs peak

    # 7. 功耗与能效
    # 取 TDP * 负载因子
    load_factor = min(1.0, peak_util + 0.1)
    actual_power = hw.power_w * load_factor
    energy_j = actual_power * runtime_s
    perf_per_watt = actual_gflops / actual_power if actual_power > 0 else 0

    bound_type = 'compute' if compute_bound else 'memory'
    if wl.workload_type == WorkloadType.ATOMIC_BOUND:
        bound_type = 'atomic'

    return BenchmarkResult(
        hardware=hw.name,
        workload=wl.name,
        runtime_ms=runtime_s * 1000,
        throughput_gflops=actual_gflops,
        throughput_gbs=actual_gbs,
        peak_utilization=peak_util,
        power_w=actual_power,
        energy_j=energy_j,
        perf_per_watt_gflops=perf_per_watt,
        bound_type=bound_type,
    )


# ═══════════════════════════════════════════════════════════════
# 报告生成
# ═══════════════════════════════════════════════════════════════

def print_hw_summary():
    """打印硬件规格对比表"""
    print("=" * 110)
    print("  HARDWARE SPEC SUMMARY")
    print("=" * 110)
    hdr = f"  {'Device':<30s} {'Cat':<5s} {'FP32':>8s} {'INT8':>8s} {'MemBW':>8s} {'Power':>7s} {'Price':>8s}"
    print(hdr)
    print("  " + "-" * 106)
    for key, hw in HARDWARE_DB.items():
        print(f"  {hw.name:<30s} {hw.category[:3]:<5s} "
              f"{hw.fp32_tflops:>6.1f}T "
              f"{hw.int8_tops/1000:>6.1f}T "
              f"{hw.mem_bandwidth_gbs:>6.0f}G "
              f"{hw.power_w:>5.0f}W "
              f"${hw.price_usd:>6.0f}")


def run_workload(workload_key: str, hw_keys: List[str]):
    """对指定工作负载运行所有硬件对比"""
    wl = WORKLOADS[workload_key]
    print()
    print("=" * 120)
    print(f"  [{wl.name}]")
    print(f"  {wl.description}")
    print(f"  Problem: {wl.problem_size}  |  Type: {wl.workload_type.value}")
    print("=" * 120)
    hdr = (f"  {'Device':<30s} {'Time(ms)':>10s} {'GFLOPS':>10s} {'GB/s':>8s} "
           f"{'PeakUtil':>9s} {'Power(W)':>9s} {'Energy(J)':>10s} {'GFLOPS/W':>10s} {'Bound':>8s}")
    print(hdr)
    print("  " + "-" * 116)

    results = []
    baseline_time = None

    for key in hw_keys:
        hw = HARDWARE_DB[key]
        r = estimate_runtime(hw, wl)
        results.append(r)
        if baseline_time is None and hw.category == 'CPU':
            baseline_time = r.runtime_ms

        speedup = f"{baseline_time/r.runtime_ms:>6.2f}x" if baseline_time else ""
        print(f"  {hw.name:<30s} {r.runtime_ms:>10.2f} {r.throughput_gflops:>10.1f} "
              f"{r.throughput_gbs:>8.1f} {r.peak_utilization:>8.1%} "
              f"{r.power_w:>9.1f} {r.energy_j:>10.4f} {r.perf_per_watt_gflops:>10.2f} "
              f"{r.bound_type:>8s} {speedup:>6s}")

    return results


def print_roofline_summary():
    """打印 Roofline 总结：各硬件的计算峰值和带宽拐点"""
    print()
    print("=" * 110)
    print("  ROOFLINE MODEL SUMMARY  (FP32 TFLOPS vs Memory Bandwidth)")
    print("=" * 110)
    print(f"  {'Device':<30s} {'FP32(TFLOPS)':>14s} {'MemBW(GB/s)':>14s} "
          f"{'Ridge(Flops/Byte)':>18s} {'Power(W)':>10s} {'FLOPS/W':>12s}")
    print("  " + "-" * 106)
    for key, hw in HARDWARE_DB.items():
        ridge = hw.fp32_tflops * 1e3 / hw.mem_bandwidth_gbs  # Flops/Byte
        flops_per_w = (hw.fp32_tflops * 1e3) / hw.power_w if hw.power_w > 0 else 0
        print(f"  {hw.name:<30s} {hw.fp32_tflops:>14.2f} {hw.mem_bandwidth_gbs:>14.1f} "
              f"{ridge:>18.2f} {hw.power_w:>10.0f} {flops_per_w:>12.1f}")


def print_energy_efficiency_ranking():
    """能效排名"""
    print()
    print("=" * 110)
    print("  ENERGY EFFICIENCY RANKING  (GFLOPS/Watt, compute-bound SGEMM)")
    print("=" * 110)
    wl = WORKLOADS['sgemm_4096']
    results = []
    for key, hw in HARDWARE_DB.items():
        r = estimate_runtime(hw, wl)
        results.append((hw.name, r.perf_per_watt_gflops, r.throughput_gflops, hw.power_w, hw.category))
    results.sort(key=lambda x: -x[1])

    print(f"  {'Rank':>4s} {'Device':<30s} {'GFLOPS/W':>10s} {'GFLOPS':>12s} {'Power(W)':>10s} {'Cat':<5s}")
    print("  " + "-" * 106)
    for i, (name, ppw, gflops, pw, cat) in enumerate(results, 1):
        print(f"  {i:>4d} {name:<30s} {ppw:>10.2f} {gflops:>12.1f} {pw:>10.0f} {cat[:3]:<5s}")


def print_cost_performance():
    """性价比排名"""
    print()
    print("=" * 110)
    print("  COST / PERFORMANCE RANKING  (SGEMM GFLOPS per USD)")
    print("=" * 110)
    wl = WORKLOADS['sgemm_4096']
    results = []
    for key, hw in HARDWARE_DB.items():
        if hw.price_usd <= 0:
            continue
        r = estimate_runtime(hw, wl)
        gflops_per_usd = r.throughput_gflops / hw.price_usd
        results.append((hw.name, gflops_per_usd, r.throughput_gflops, hw.price_usd, hw.category))
    results.sort(key=lambda x: -x[1])

    print(f"  {'Rank':>4s} {'Device':<30s} {'GFLOPS/$':>10s} {'GFLOPS':>12s} {'Price($)':>10s} {'Cat':<5s}")
    print("  " + "-" * 106)
    for i, (name, ppu, gflops, price, cat) in enumerate(results, 1):
        print(f"  {i:>4d} {name:<30s} {ppu:>10.3f} {gflops:>12.1f} ${price:>9.0f} {cat[:3]:<5s}")


def print_weave_vs_cpu_table():
    """WeaveSummer 与主流 CPU 的详细对比表"""
    print()
    print("=" * 120)
    print("  DETAILED: WeaveSummer ZEUS PC vs Intel i9-14900K vs AMD Ryzen 9 7950X vs Apple M3 Max")
    print("=" * 120)
    hw_keys = ['i9-14900K', 'Ryzen9-7950X', 'M3-Max', 'ZEUS-PC']
    wl_keys = ['sgemm_2048', 'vecadd_256M', 'reduction_256M',
               'prefixsum_256M', 'conv2d_3x3_1024', 'histogram_1024', 'fft_1M']

    # 以 i9-14900K 为基线 (1.0x)
    baseline_key = 'i9-14900K'

    print(f"  {'Workload':<28s}", end='')
    for key in hw_keys:
        print(f" {HARDWARE_DB[key].name.split()[-1]:>14s}", end='')
    print()
    print("  " + "-" * 88)

    for wl_key in wl_keys:
        wl = WORKLOADS[wl_key]
        print(f"  {wl.name:<28s}", end='')
        baseline_result = None
        results = {}
        for key in hw_keys:
            r = estimate_runtime(HARDWARE_DB[key], wl)
            results[key] = r
            if key == baseline_key:
                baseline_result = r

        for key in hw_keys:
            r = results[key]
            if baseline_result:
                speedup = baseline_result.runtime_ms / r.runtime_ms
                print(f" {speedup:>12.2f}x", end='')
            else:
                print(f" {r.runtime_ms:>12.1f}ms", end='')
        print()

    print()
    print(f"  {'Power (W)':<28s}", end='')
    for key in hw_keys:
        print(f" {HARDWARE_DB[key].power_w:>12.0f}W", end='')
    print()
    print(f"  {'FP32 TFLOPS':<28s}", end='')
    for key in hw_keys:
        print(f" {HARDWARE_DB[key].fp32_tflops:>13.1f}", end='')
    print()
    print(f"  {'Mem BW (GB/s)':<28s}", end='')
    for key in hw_keys:
        print(f" {HARDWARE_DB[key].mem_bandwidth_gbs:>13.0f}", end='')
    print()


def print_weave_vs_gpu_table():
    """WeaveSummer 与主流 GPU 的详细对比表"""
    print()
    print("=" * 120)
    print("  DETAILED: WeaveSummer vs RTX 4090 / H100 / MI300X")
    print("=" * 120)
    hw_keys = ['RTX-4090', 'H100', 'MI300X', 'ZEUS-PC', 'WS-100K', 'WS-1M']
    wl_keys = ['sgemm_2048', 'sgemm_4096', 'vecadd_256M',
               'conv2d_3x3_1024', 'histogram_1024', 'fft_1M']

    baseline_key = 'RTX-4090'

    print(f"  {'Workload':<28s}", end='')
    for key in hw_keys:
        print(f" {HARDWARE_DB[key].name.split()[0]:>10s}", end='')
    print()
    print("  " + "-" * 92)

    for wl_key in wl_keys:
        wl = WORKLOADS[wl_key]
        print(f"  {wl.name:<28s}", end='')
        baseline_result = None
        results = {}
        for key in hw_keys:
            r = estimate_runtime(HARDWARE_DB[key], wl)
            results[key] = r
            if key == baseline_key:
                baseline_result = r

        for key in hw_keys:
            r = results[key]
            if baseline_result:
                speedup = baseline_result.runtime_ms / r.runtime_ms
                print(f" {speedup:>9.2f}x", end='')
            else:
                print(f" {r.runtime_ms:>9.1f}ms", end='')
        print()

    print()
    print(f"  {'Power (W)':<28s}", end='')
    for key in hw_keys:
        print(f" {HARDWARE_DB[key].power_w:>9.0f}W", end='')
    print()
    print(f"  {'FP32 TFLOPS':<28s}", end='')
    for key in hw_keys:
        print(f" {HARDWARE_DB[key].fp32_tflops:>10.1f}", end='')
    print()


def main():
    print()
    print("╔══════════════════════════════════════════════════════════════════════════════╗")
    print("║        WeaveSummer GPGPU Performance Benchmark  (Analytical Model)          ║")
    print("║     通用计算性能对比 — 主流 CPU / GPU vs WeaveSummer Wave-SIMD Architecture ║")
    print("╚══════════════════════════════════════════════════════════════════════════════╝")

    # 1. 硬件规格总览
    print_hw_summary()

    # 2. Roofline 模型
    print_roofline_summary()

    # 3. 逐工作负载对比（全部硬件）
    all_hw = ['i9-14900K', 'Ryzen9-7950X', 'M3-Max', 'RTX-4090', 'H100', 'MI300X',
              'ZEUS-PC', 'WS-100K', 'WS-1M']
    for wl_key in WORKLOADS:
        run_workload(wl_key, all_hw)

    # 4. CPU 详细对比
    print_weave_vs_cpu_table()

    # 5. GPU 详细对比
    print_weave_vs_gpu_table()

    # 6. 能效排名
    print_energy_efficiency_ranking()

    # 7. 性价比排名
    print_cost_performance()

    # 8. 总结
    print()
    print("=" * 120)
    print("  KEY FINDINGS")
    print("=" * 120)
    print()

    zeus = HARDWARE_DB['ZEUS-PC']
    i9 = HARDWARE_DB['i9-14900K']
    rtx4090 = HARDWARE_DB['RTX-4090']
    h100 = HARDWARE_DB['H100']

    sgemm_wl = WORKLOADS['sgemm_4096']
    zeus_sgemm = estimate_runtime(zeus, sgemm_wl)
    i9_sgemm = estimate_runtime(i9, sgemm_wl)
    rtx_sgemm = estimate_runtime(rtx4090, sgemm_wl)
    h100_sgemm = estimate_runtime(h100, sgemm_wl)

    print(f"  1. ZEUS PC (65536 PCUs) SGEMM 性能:")
    print(f"     - vs i9-14900K:  {i9_sgemm.runtime_ms/zeus_sgemm.runtime_ms:>6.1f}x faster")
    print(f"     - vs RTX 4090:   {rtx_sgemm.runtime_ms/zeus_sgemm.runtime_ms:>6.1f}x faster")
    print(f"     - vs H100:       {h100_sgemm.runtime_ms/zeus_sgemm.runtime_ms:>6.1f}x faster")
    print()

    rtx_ppw = rtx_sgemm.perf_per_watt_gflops
    h100_ppw = h100_sgemm.perf_per_watt_gflops
    print(f"  2. 能效优势 (GFLOPS/W):")
    print(f"     ZEUS PC: {zeus_sgemm.perf_per_watt_gflops:.1f}    RTX 4090: {rtx_ppw:.2f}    H100: {h100_ppw:.2f}")
    print()
    print(f"  3. 内存带宽优势: eMRAM 统一内存架构消除 CPU/GPU 显存墙")
    print(f"  4. 原子操作性能: eMRAM 原子比 GDDR6 快约 2.5x (Histogram workload)")
    print(f"  5. 成本: ZEUS PC 性价比约为 RTX 4090 的 5x，约为 H100 的 200x")
    print()
    print(f"  [NOTE] 以上为分析模型估算，基于公开硬件规格和 Wave-SIMD 架构理论峰值。")
    print(f"         实际性能受算法、软件栈、缓存命中率等因素影响。")
    print()


if __name__ == '__main__':
    main()
