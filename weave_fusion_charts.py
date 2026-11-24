#!/usr/bin/env python3
"""Generate performance comparison charts for Bayesian+Crane+Heat-Wave fusion rendering.
Produces PNG figures showing FPS, efficiency, bottleneck progression, and stage breakdown.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import patheffects as mpe
import numpy as np
from pathlib import Path

OUT = Path(__file__).parent / "charts"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

COLORS = {
    'rtx4090':  '#7B7B7B',
    'bringup':  '#4A90D9',
    'watt':     '#50B899',
    'crane':    '#E8A838',
    'bayesian': '#D94F7A',
    'full':     '#9B59D0',
}

STAGE_COLORS = {
    'raster': '#5DADE2',
    'tex':    '#48C9B0',
    'shader': '#F5B041',
    'rt':     '#E74C3C',
    'neural': '#8E44AD',
    'physics':'#E67E22',
    'mem':    '#95A5A6',
}

configs = [
    ("RTX 4090",       57,  450, 0.127,  'rt',       {'raster':0.8,'tex':1.2,'shader':3.5,'rt':6.0,'neural':2.5,'physics':2.0,'mem':1.5}, COLORS['rtx4090']),
    ("Bringup SW",     92,   91, 1.015,  'rt',       {'raster':0.44,'tex':0.48,'shader':2.33,'rt':5.0,'neural':1.19,'physics':1.0,'mem':0.38}, COLORS['bringup']),
    ("+WATT Neural",  141,   91, 1.554,  'rt',       {'raster':0.44,'tex':0.43,'shader':1.75,'rt':2.4,'neural':0.71,'physics':1.0,'mem':0.33}, COLORS['watt']),
    ("+Crane Wave",   172,   88, 1.959,  'rt',       {'raster':0.40,'tex':0.40,'shader':1.40,'rt':2.0,'neural':0.50,'physics':0.8,'mem':0.30}, COLORS['crane']),
    ("+Bayesian",     213,   82, 2.597,  'shader',   {'raster':0.40,'tex':0.40,'shader':1.25,'rt':1.09,'neural':0.45,'physics':0.8,'mem':0.30}, COLORS['bayesian']),
    ("Full Fusion",   268,   78, 3.437,  'shader',   {'raster':0.36,'tex':0.34,'shader':1.00,'rt':0.75,'neural':0.36,'physics':0.67,'mem':0.25}, COLORS['full']),
]
names = [c[0] for c in configs]
fps_vals = [c[1] for c in configs]
pwr_vals = [c[2] for c in configs]
eff_vals = [c[3] for c in configs]
bn_vals = [c[4] for c in configs]
stages = [c[5] for c in configs]
colors = [c[6] for c in configs]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Weave Summer: Bayesian + Crane Wave + Heat-Wave Fusion Rendering Performance\n(4K RT Overdrive, ZEUS PC 65536 PCUs)",
             fontsize=14, fontweight='bold', y=0.98)

# [1] FPS comparison
ax = axes[0, 0]
bars = ax.bar(range(len(names)), fps_vals, color=colors, edgecolor='white', linewidth=0.8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
ax.set_ylabel("FPS (higher is better)")
ax.set_title("(a) Rendering FPS @ 4K RT Overdrive", fontweight='bold')
ax.axhline(y=57, color='red', linestyle='--', alpha=0.4, linewidth=0.8)
ax.text(0.02, 57+8, "RTX 4090 = 57fps", color='red', fontsize=8, alpha=0.7)
for bar, v in zip(bars, fps_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5, f'{v:.0f}',
            ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.set_axisbelow(True)

# [2] Energy efficiency
ax = axes[0, 1]
bars = ax.bar(range(len(names)), eff_vals, color=colors, edgecolor='white', linewidth=0.8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
ax.set_ylabel("FPS/W (higher is better)")
ax.set_title("(b) Energy Efficiency (FPS per Watt)", fontweight='bold')
ax.axhline(y=0.127, color='red', linestyle='--', alpha=0.4, linewidth=0.8)
ax.text(0.02, 0.127+0.1, "RTX 4090 = 0.127", color='red', fontsize=8, alpha=0.7)
for bar, v in zip(bars, eff_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.08, f'{v:.2f}',
            ha='center', va='bottom', fontsize=8, fontweight='bold')
ax.grid(axis='y', alpha=0.3)
ax.set_axisbelow(True)

# [3] Stacked stage breakdown
ax = axes[1, 0]
stage_order = ['raster','tex','shader','rt','neural','physics','mem']
stage_labels = ['Raster','Tex','Shader','RT','Neural','Physics','Mem']
bottom = np.zeros(len(names))
x = np.arange(len(names))
width = 0.6
for i, st in enumerate(stage_order):
    vals = [s[st] for s in stages]
    ax.bar(x, vals, width, bottom=bottom, label=stage_labels[i],
           color=STAGE_COLORS[st], edgecolor='white', linewidth=0.5)
    bottom += np.array(vals)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=20, ha='right', fontsize=8)
ax.set_ylabel("Frame Time (ms)")
ax.set_title("(c) Pipeline Stage Breakdown (stacked ms)", fontweight='bold')
ax.legend(loc='upper right', fontsize=7, ncol=2, framealpha=0.9)
ax.grid(axis='y', alpha=0.3)
ax.set_axisbelow(True)
ax.set_ylim(0, 20)

# [4] Speedup vs Power scatter
ax = axes[1, 1]
for i, (name, fps, pwr, eff, bn, st, c) in enumerate(configs):
    speedup = fps / 57.0
    size = 150 + i * 60
    ax.scatter(pwr, speedup, s=size, c=c, edgecolors='black', linewidth=0.8, zorder=5, alpha=0.85)
    offset = (8, 8) if i != 0 else (-10, -15)
    ax.annotate(name, (pwr, speedup), xytext=offset, textcoords='offset points',
                fontsize=7, fontweight='bold',
                path_effects=[mpe.withStroke(linewidth=2, foreground='white')])
ax.set_xlabel("Power (W)")
ax.set_ylabel("Speedup vs RTX 4090 (x)")
ax.set_title("(d) Performance vs Power (bubble = maturity)", fontweight='bold')
ax.axhline(y=1, color='red', linestyle='--', alpha=0.3)
ax.grid(alpha=0.3)
ax.set_axisbelow(True)
ax.set_xlim(0, 500)
ax.set_ylim(0, 5.5)

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT / "fusion_render_performance.png")
plt.close(fig)
print(f"Saved: {OUT/'fusion_render_performance.png'}")

# Figure 2: Bayes/Crane/Heat-Wave contribution waterfall
fig2, ax2 = plt.subplots(figsize=(10, 6))
techniques = [
    ("RTX 4090 Baseline", 57, COLORS['rtx4090']),
    ("eMRAM + WOP ISA\n(Bringup)", 92, COLORS['bringup']),
    ("+WATT Neural\nUpscaling+FG", 141, COLORS['watt']),
    ("+Crane Wave GRU\nSphere Embedding", 172, COLORS['crane']),
    ("+Bayesian Adaptive\nConfidence Maps", 213, COLORS['bayesian']),
    ("+Heat-Wave Interference\nCrane Scattering+Delta", 268, COLORS['full']),
]
tnames = [t[0] for t in techniques]
tfps = [t[1] for t in techniques]
tcols = [t[2] for t in techniques]

deltas = [tfps[i] - tfps[i-1] for i in range(1, len(tfps))]
cumulative = tfps[0]
bar_data = []
bar_colors_list = []
bar_labels = []
bar_data.append(tfps[0])
bar_colors_list.append(tcols[0])
bar_labels.append(f"{tfps[0]:.0f}")
for i, d in enumerate(deltas):
    bar_data.append(d)
    bar_colors_list.append(tcols[i+1])
    bar_labels.append(f"+{d:.0f}")

lefts = [0]*len(bar_data)
for i in range(1, len(bar_data)):
    lefts[i] = sum(bar_data[:i])

bars = ax2.barh(range(len(bar_data)), bar_data, left=lefts, color=bar_colors_list,
                edgecolor='white', linewidth=1.0, height=0.6)
ax2.set_yticks(range(len(bar_data)))
ax2.set_yticklabels(tnames, fontsize=9)
ax2.set_xlabel("FPS @ 4K RT Overdrive")
ax2.set_title("Performance Attribution: Each Technique's FPS Contribution", fontweight='bold')
for i, (bar, val, l) in enumerate(zip(bars, bar_data, lefts)):
    ax2.text(l + val/2, i, bar_labels[i], ha='center', va='center',
             fontsize=9, fontweight='bold', color='white' if i > 0 else 'black',
             path_effects=[mpe.withStroke(linewidth=2, foreground='black' if i>0 else 'white')] if i>0 else [])

# Vertical reference for RTX 4090
ax2.axvline(x=57, color='red', linestyle=':', alpha=0.4)
ax2.grid(axis='x', alpha=0.3)
ax2.set_axisbelow(True)
ax2.invert_yaxis()

plt.tight_layout()
fig2.savefig(OUT / "fusion_waterfall.png")
plt.close(fig2)
print(f"Saved: {OUT/'fusion_waterfall.png'}")

# Figure 3: Adaptive techniques savings pie/bar
fig3, (a3a, a3b) = plt.subplots(1, 2, figsize=(12, 5))

savings_labels = ['Adaptive SPP\n(Bayesian)', 'Foveated\nRendering', 'Delta Tiling\n(FrameBuffer)']
savings_vals = [96.9, 13.7, 99.1]
savings_cols = ['#D94F7A', '#50B899', '#4A90D9']
bars = a3a.bar(savings_labels, savings_vals, color=savings_cols, edgecolor='white', linewidth=1.0, width=0.5)
for bar, v in zip(bars, savings_vals):
    a3a.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f'{v:.1f}%',
             ha='center', va='bottom', fontsize=10, fontweight='bold')
a3a.set_ylabel("Savings (%)")
a3a.set_title("Individual Technique Savings", fontweight='bold')
a3a.set_ylim(0, 110)
a3a.grid(axis='y', alpha=0.3)
a3a.set_axisbelow(True)

combined = 93.8
remaining = 100 - combined
a3b.pie([combined, remaining], labels=[f'Effective Work\n{combined:.1f}% reduction', f'Remaining\n{remaining:.1f}%'],
        colors=['#9B59D0', '#E0E0E0'], startangle=90, autopct='%1.1f%%',
        textprops={'fontsize': 10, 'fontweight':'bold'}, wedgeprops={'edgecolor':'white','linewidth':2})
a3b.set_title("Combined Effective Work Reduction\n(geometric mean, partially overlapping)", fontweight='bold')

plt.tight_layout()
fig3.savefig(OUT / "adaptive_savings.png")
plt.close(fig3)
print(f"Saved: {OUT/'adaptive_savings.png'}")

# Figure 4: Bottleneck migration diagram
fig4, ax4 = plt.subplots(figsize=(11, 5))
bn_stages = ['rt', 'rt', 'rt', 'rt', 'shader', 'shader']
bn_stage_names = {'raster':'Raster','tex':'Texture','shader':'Shader','rt':'Ray Tracing',
                  'neural':'Neural','physics':'Physics','mem':'Memory'}
bn_colors = [STAGE_COLORS[b] for b in bn_stages]
x = np.arange(len(names))
ax4.bar(x, [1]*len(names), color=bn_colors, edgecolor='white', linewidth=1.5, width=0.6)
for i, (name, bn) in enumerate(zip(names, bn_stages)):
    label = bn_stage_names[bn]
    # Annotate transition arrows
    if i > 0 and bn != bn_stages[i-1]:
        ax4.annotate('', xy=(i, 1.15), xytext=(i-1, 1.15),
                     arrowprops=dict(arrowstyle='->', color='red', lw=2))
        ax4.text(i-0.5, 1.25, f'Bottleneck\nshifts to {label}', ha='center', fontsize=8,
                 color='red', fontweight='bold')
    ax4.text(i, 0.5, label, ha='center', va='center', fontsize=9, fontweight='bold', color='white')
ax4.set_xticks(x)
ax4.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
ax4.set_yticks([])
ax4.set_title("Bottleneck Migration as Optimizations Applied", fontweight='bold')
ax4.set_ylim(0, 1.5)
for spine in ['top','right','left']:
    ax4.spines[spine].set_visible(False)

plt.tight_layout()
fig4.savefig(OUT / "bottleneck_migration.png")
plt.close(fig4)
print(f"Saved: {OUT/'bottleneck_migration.png'}")

print()
print("All charts generated in:", OUT)
for f in sorted(OUT.glob("*.png")):
    print(f"  {f.name}")
