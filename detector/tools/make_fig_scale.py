"""
绘制像素级分桶评估结果图

图 6 : 按 2D 框高度分桶的 Recall 对比 (核心图, 回答"小目标"定义问题)
图 7 : 按点数 / 距离分桶的 Recall 对比
图 6b: 各尺度桶的 GT 数量分布 (说明 KITTI 小目标的真实构成)

输出: detector/figures_paper/
"""
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['font.size'] = 11

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
OUT = os.path.join(ROOT, 'figures_paper')

CLASSES = ['Car', 'Pedestrian', 'Cyclist']
C_BASE = '#9e9e9e'
C_OURS = '#2e7d32'

stats = pickle.load(open(os.path.join(OUT, 'scale_stats.pkl'), 'rb'))
LANGS = list(stats.keys())          # ['Baseline', 'Ours']


def get_rate(lab, dim, bucket, cls):
    s = stats[lab][dim][bucket][cls]
    tot = s['TP'] + s['FN']
    if tot == 0:
        return None, 0
    return s['TP'] / tot * 100, tot


# ============================================================ 图 6
dim = 'height'
buckets = list(stats['Baseline'][dim].keys())   # h<32, 32<=h<64, h>=64

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, cls in zip(axes, CLASSES):
    x = np.arange(len(buckets))
    w = 0.36
    bv, ov, ns = [], [], []
    for b in buckets:
        rb, n = get_rate('Baseline', dim, b, cls)
        ro, _ = get_rate('Ours', dim, b, cls)
        bv.append(rb if rb is not None else 0)
        ov.append(ro if ro is not None else 0)
        ns.append(n)

    ax.bar(x - w / 2, bv, w, label='Baseline', color=C_BASE,
           edgecolor='black', linewidth=0.7)
    ax.bar(x + w / 2, ov, w, label='Ours', color=C_OURS,
           edgecolor='black', linewidth=0.7)
    for i, (b0, o0, n) in enumerate(zip(bv, ov, ns)):
        if n == 0:
            ax.text(i, 4, 'no GT', ha='center', fontsize=8, color='gray')
            continue
        ax.text(i - w / 2, b0 + 1.5, f'{b0:.1f}', ha='center', fontsize=8.5)
        ax.text(i + w / 2, o0 + 1.5, f'{o0:.1f}', ha='center', fontsize=8.5)
        d = o0 - b0
        if abs(d) > 0.3:
            ax.text(i, max(b0, o0) + 7, f'{d:+.1f}', ha='center', fontsize=9.5,
                    fontweight='bold', color='#2e7d32' if d > 0 else '#c62828')

    ax.set_xticks(x)
    ax.set_xticklabels(buckets, fontsize=9.5)
    ax.set_ylabel('Recall (%)')
    ax.set_title(f'{cls}', fontsize=11)
    ax.set_ylim(0, 108)
    ax.legend(fontsize=8.5, loc='upper left')
    ax.grid(axis='y', alpha=0.28, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)

plt.suptitle('图 6  按 2D 框高度分桶的召回率对比（像素尺度的"小目标"定义）', fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(os.path.join(OUT, 'fig6_scale_height.png'))
plt.close()

# ============================================================ 图 6b
# GT 在各尺度桶的分布 (说明 KITTI 中"小目标"的真实构成)
fig, ax = plt.subplots(figsize=(8.2, 4.4))
x = np.arange(len(buckets))
w = 0.26
for k, (cls, col) in enumerate(zip(CLASSES,
                                   ['#5b9bd5', '#ed7d31', '#70ad47'])):
    vals = [get_rate('Baseline', dim, b, cls)[1] for b in buckets]
    ax.bar(x + (k - 1) * w, vals, w, label=cls, color=col,
           edgecolor='black', linewidth=0.6)
    for i, v in enumerate(vals):
        ax.text(i + (k - 1) * w, v + 40, f'{v}', ha='center', fontsize=8.5)

ax.set_xticks(x)
ax.set_xticklabels(buckets)
ax.set_ylabel('GT 数量')
ax.set_title('图 6b  各尺度桶中的 GT 数量分布', fontsize=12)
ax.legend(frameon=True)
ax.grid(axis='y', alpha=0.28, linestyle='--', linewidth=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig6b_gt_distribution.png'))
plt.close()

# ============================================================ 图 7
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, dim, title in [(axes[0], 'npoints', '(a) 按点云数量分桶'),
                       (axes[1], 'distance', '(b) 按目标距离分桶')]:
    buckets = list(stats['Baseline'][dim].keys())
    x = np.arange(len(buckets))
    w = 0.36
    # 三类平均召回率 (按 GT 数加权)
    def agg(lab, b):
        tp = sum(stats[lab][dim][b][c]['TP'] for c in CLASSES)
        fn = sum(stats[lab][dim][b][c]['FN'] for c in CLASSES)
        return (tp / (tp + fn) * 100) if (tp + fn) else 0
    bv = [agg('Baseline', b) for b in buckets]
    ov = [agg('Ours', b) for b in buckets]

    ax.bar(x - w / 2, bv, w, label='Baseline', color=C_BASE,
           edgecolor='black', linewidth=0.7)
    ax.bar(x + w / 2, ov, w, label='Ours', color=C_OURS,
           edgecolor='black', linewidth=0.7)
    for i, (b0, o0) in enumerate(zip(bv, ov)):
        ax.text(i - w / 2, b0 + 1.2, f'{b0:.1f}', ha='center', fontsize=8.5)
        ax.text(i + w / 2, o0 + 1.2, f'{o0:.1f}', ha='center', fontsize=8.5)
        d = o0 - b0
        if abs(d) > 0.2:
            ax.text(i, max(b0, o0) + 5.5, f'{d:+.1f}', ha='center', fontsize=9.5,
                    fontweight='bold', color='#2e7d32' if d > 0 else '#c62828')

    ax.set_xticks(x)
    ax.set_xticklabels(buckets, fontsize=9.5)
    ax.set_ylabel('Recall (%)  [三类加权平均]')
    ax.set_title(title, fontsize=11)
    ax.set_ylim(0, 108)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.28, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)

plt.suptitle('图 7  按点云数量与距离分桶的召回率对比', fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig(os.path.join(OUT, 'fig7_scale_npoints_dist.png'))
plt.close()

# ============================================================ 打印汇总
print('=' * 74)
print('按 2D 框高度分桶 —— 关键发现')
print('=' * 74)
for cls in CLASSES:
    print(f'\n{cls}:')
    for b in list(stats['Baseline']['height'].keys()):
        rb, n = get_rate('Baseline', 'height', b, cls)
        ro, _ = get_rate('Ours', 'height', b, cls)
        if n == 0:
            print(f'  {b:<12} GT={n:>5}  (无 GT)')
            continue
        print(f'  {b:<12} GT={n:>5}  Baseline={rb:5.1f}%  Ours={ro:5.1f}%  '
              f'Δ={ro - rb:+5.1f}')

print()
print('图表已保存:')
for f in ['fig6_scale_height.png', 'fig6b_gt_distribution.png',
          'fig7_scale_npoints_dist.png']:
    p = os.path.join(OUT, f)
    print(f'  {f}  {"OK" if os.path.isfile(p) else "MISSING"}')
