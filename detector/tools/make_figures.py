"""
生成实验分析图表 (Quantitative + Visualization)

图 1: 各版本 Ped+Cyc 提升对比 (横向条形图 + 基线参考线)
图 2: 三类 AP vs 样本数/点数的"难度-频率"关系 (核心论据图)
图 3: 各版本在三个类别上的相对基线增益 (分组柱状图)
图 4: epoch 演化曲线 (各版本 Ped+Cyc 随 epoch 变化)
图 5: 改进层面成功率汇总

输出目录: detector/figures/
"""
import os
import re
import glob

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Noto Sans CJK JP', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
OUT = os.path.join(ROOT, 'figures')
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- 数据
def parse_logs(logpath):
    res = {}
    try:
        lines = open(logpath, encoding='utf-8', errors='ignore').read().split('\n')
    except Exception:
        return res
    cur = None
    for i, l in enumerate(lines):
        m = re.search(r'checkpoint_epoch_(\d+)\.pth to CPU', l)
        if m:
            cur = int(m.group(1)); res.setdefault(cur, {}); continue
        if cur is None:
            continue
        for cls in ['Car', 'Pedestrian', 'Cyclist']:
            if f'{cls} AP_R40@' in l and ':' in l:
                for j in range(i + 1, min(i + 8, len(lines))):
                    mm = re.search(r'3d   AP:([\d.,\s]+)', lines[j])
                    if mm:
                        vals = [float(x) for x in mm.group(1).split(',')]
                        if len(vals) >= 2:
                            res[cur][cls] = vals[1]
                        break
    return res


VERSIONS = [
    ('pointpillar_painted', 'Baseline', '纯文本融合'),
    ('pointpillar_painted_v7', 'v7', '逐类 Focal Loss'),
    ('pointpillar_painted_v10', 'v10', '面积缩放 Focal'),
    ('pointpillar_painted_v11', 'v11', '随机原型对齐'),
    ('pointpillar_painted_v12', 'v12', '文本语义原型'),
    ('pointpillar_painted_v8', 'v8', '密度门控+采样'),
    ('pointpillar_painted_v9a', 'v9a', '密度 VFE 门控'),
    ('pointpillar_painted_v5', 'v5', '文本辅助分类头'),
    ('pointpillar_painted_v6', 'v6', '无类别对比学习'),
]

curves = {}
summary = {}
for d, tag, desc in VERSIONS:
    logs = sorted(glob.glob(os.path.join(ROOT, 'output/kitti_models', d, 'default', 'log_train_*.txt')))
    rec = {}
    for lg in logs:
        for ep, v in parse_logs(lg).items():
            if all(c in v for c in ('Car', 'Pedestrian', 'Cyclist')):
                rec[ep] = v
    if not rec:
        print(f'[warn] {tag} 无评估数据')
        continue
    curves[tag] = {ep: (v['Car'], v['Pedestrian'], v['Cyclist']) for ep, v in sorted(rec.items())}
    rows = [(ep, v['Car'], v['Pedestrian'], v['Cyclist'], v['Pedestrian'] + v['Cyclist'])
            for ep, v in sorted(rec.items())]
    best = max(rows, key=lambda r: r[4])
    last = rows[-1]
    summary[tag] = {'desc': desc, 'best': best, 'last': last}
    print(f'{tag:<9} best ep{best[0]:>3}  Car={best[1]:6.2f} Ped={best[2]:6.2f} '
          f'Cyc={best[3]:6.2f}  Ped+Cyc={best[4]:6.2f}')

BASE_TAG = 'Baseline'
# 统一口径: 以 epoch 80 (最终轮) 为基准, 与前期周报/论文保持一致
BASE_EP = 80
if BASE_TAG in summary:
    base_pedcyc = summary[BASE_TAG]['last'][4]
else:
    base_pedcyc = 162.49


def _pick(tag):
    """返回该版本用于对比的指标: 优先 epoch 80, 缺失则用最佳 epoch。"""
    if tag not in summary:
        return None
    if tag in curves and BASE_EP in curves[tag]:
        c, p, y = curves[tag][BASE_EP]
        return (BASE_EP, c, p, y, p + y)
    return summary[tag]['best']


# ================================================================ 图 1
order = ['Baseline', 'v5', 'v6', 'v9a', 'v8', 'v10', 'v11', 'v12', 'v7']
order = [t for t in order if _pick(t) is not None]
recs = [_pick(t) for t in order]
vals = [r[4] for r in recs]
deltas = [v - base_pedcyc for v in vals]

fig, ax = plt.subplots(figsize=(9.2, 5.2))
colors = ['#7f7f7f' if v < 0 else ('#2e7d32' if v > 2 else '#f9a825') for v in deltas]
bars = ax.barh(order, vals, color=colors, edgecolor='black', linewidth=0.6)
ax.axvline(base_pedcyc, color='red', linestyle='--', linewidth=1.6,
           label=f'Baseline (ep{BASE_EP}) = {base_pedcyc:.2f}')
for b, v, d in zip(bars, vals, deltas):
    sign = '+' if d >= 0 else ''
    ax.text(v + 0.5, b.get_y() + b.get_height() / 2,
            f'{v:.2f} ({sign}{d:.2f})', va='center', fontsize=9)
ax.set_xlim(min(vals) - 6, max(vals) + 7)
ax.set_xlabel('Ped+Cyc (R40 3D AP, moderate)')
ax.set_title(f'图 1  各版本小目标检测性能对比（统一口径：epoch {BASE_EP}）')
ax.legend(loc='lower right')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig1_version_comparison.png'))
plt.close()

# ================================================================ 图 2
cls_stat = {   # 类别: (样本数, 点中位数, 均值)
    'Car': (14357, 80, 252.7),
    'Pedestrian': (2207, 89, 155.2),
    'Cyclist': (734, 75, 134.5),
}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
ref = _pick('v7') or _pick(BASE_TAG)
mnames = ['Car', 'Pedestrian', 'Cyclist']
ap_vals = [ref[1], ref[2], ref[3]]
ns = [cls_stat[m][0] for m in mnames]
nmed = [cls_stat[m][1] for m in mnames]

axes[0].bar(mnames, ap_vals, color=['#5b9bd5', '#ed7d31', '#70ad47'], edgecolor='black')
for i, v in enumerate(ap_vals):
    axes[0].text(i, v + 0.6, f'{v:.2f}', ha='center', fontsize=10)
axes[0].set_title('(a) 各类别 AP（v7）')
axes[0].set_ylabel('R40 3D AP (moderate)')
axes[0].set_ylim(0, 105)
axes[0].grid(axis='y', alpha=0.3)

axes[1].bar(mnames, ns, color=['#5b9bd5', '#ed7d31', '#70ad47'], edgecolor='black')
for i, v in enumerate(ns):
    axes[1].text(i, v * 1.02, f'{v}', ha='center', fontsize=10)
axes[1].set_title('(b) 训练样本数')
axes[1].set_ylabel('样本数')
axes[1].grid(axis='y', alpha=0.3)

axes[2].bar(mnames, nmed, color=['#5b9bd5', '#ed7d31', '#70ad47'], edgecolor='black')
for i, v in enumerate(nmed):
    axes[2].text(i, v + 2, f'{v}', ha='center', fontsize=10)
axes[2].set_title('(c) 点数中位数（稀疏度）')
axes[2].set_ylabel('点数中位数')
axes[2].set_ylim(0, 105)
axes[2].grid(axis='y', alpha=0.3)

fig.suptitle('图 2  类别难度与样本数 / 稀疏度的关系：难度并非由频率或点密度决定',
             fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join(OUT, 'fig2_difficulty_vs_frequency.png'))
plt.close()

# ================================================================ 图 2b
# 补强证据: 截断/遮挡等"物理可见性"指标也无法解释难度排序
trunc = [0.073, 0.022, 0.049]     # Car / Ped / Cyc 平均截断率
occl = [0.807, 0.509, 0.631]      # 平均遮挡等级
fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
axes[0].bar(mnames, ap_vals, color=['#5b9bd5', '#ed7d31', '#70ad47'], edgecolor='black')
for i, v in enumerate(ap_vals):
    axes[0].text(i, v + 0.6, f'{v:.2f}', ha='center', fontsize=10)
axes[0].set_title('(a) 各类别 AP（v7）')
axes[0].set_ylabel('R40 3D AP (moderate)')
axes[0].set_ylim(0, 105); axes[0].grid(axis='y', alpha=0.3)

axes[1].bar(mnames, trunc, color=['#5b9bd5', '#ed7d31', '#70ad47'], edgecolor='black')
for i, v in enumerate(trunc):
    axes[1].text(i, v + 0.004, f'{v:.3f}', ha='center', fontsize=10)
axes[1].set_title('(b) 平均截断率')
axes[1].set_ylabel('truncated')
axes[1].grid(axis='y', alpha=0.3)

axes[2].bar(mnames, occl, color=['#5b9bd5', '#ed7d31', '#70ad47'], edgecolor='black')
for i, v in enumerate(occl):
    axes[2].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)
axes[2].set_title('(c) 平均遮挡等级')
axes[2].set_ylabel('occluded')
axes[2].grid(axis='y', alpha=0.3)

fig.suptitle('图 2b  物理可见性指标同样无法解释难度排序（Pedestrian 截断/遮挡最低、AP 却最低）',
             fontsize=12)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(os.path.join(OUT, 'fig2b_difficulty_vs_visibility.png'))
plt.close()

# ================================================================ 图 3
tags3 = [t for t in ['v5', 'v6', 'v7', 'v8', 'v9a', 'v10', 'v11', 'v12'] if _pick(t)]
b_rec = _pick(BASE_TAG)
b_car, b_ped, b_cyc = (b_rec[1], b_rec[2], b_rec[3]) if b_rec else (94.29, 79.52, 82.97)
recs3 = [_pick(t) for t in tags3]
x = np.arange(len(tags3))
w = 0.26
d_car = [r[1] - b_car for r in recs3]
d_ped = [r[2] - b_ped for r in recs3]
d_cyc = [r[3] - b_cyc for r in recs3]

fig, ax = plt.subplots(figsize=(10.5, 4.8))
ax.bar(x - w, d_car, w, label='Car', color='#5b9bd5', edgecolor='black', linewidth=0.5)
ax.bar(x, d_ped, w, label='Pedestrian', color='#ed7d31', edgecolor='black', linewidth=0.5)
ax.bar(x + w, d_cyc, w, label='Cyclist', color='#70ad47', edgecolor='black', linewidth=0.5)
ax.axhline(0, color='black', linewidth=1)
ax.set_xticks(x); ax.set_xticklabels(tags3)
ax.set_ylabel('相对 Baseline 的 AP 变化')
ax.set_title(f'图 3  各版本在三个类别上相对基线的增益（统一口径：epoch {BASE_EP}）')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig3_per_class_delta.png'))
plt.close()

# ================================================================ 图 4
fig, ax = plt.subplots(figsize=(9.5, 5))
mk = {'Baseline': 'o', 'v7': 's', 'v10': '^', 'v11': 'D', 'v12': 'v', 'v8': 'x', 'v9a': '*'}
col = {'Baseline': '#7f7f7f', 'v7': '#2e7d32', 'v10': '#f9a825', 'v11': '#1976d2',
       'v12': '#c2185b', 'v8': '#8d6e63', 'v9a': '#9e9e9e'}
for t in ['Baseline', 'v7', 'v10', 'v11', 'v12', 'v8', 'v9a']:
    if t not in curves:
        continue
    eps = sorted(curves[t])
    ys = [curves[t][e][1] + curves[t][e][2] for e in eps]
    ax.plot(eps, ys, marker=mk.get(t, 'o'), color=col.get(t, 'black'),
            label=t, markersize=4, linewidth=1.4)
ax.axhline(base_pedcyc, color='red', linestyle='--', linewidth=1.2, alpha=0.6,
           label=f'Baseline 基准 {base_pedcyc:.1f}')
ax.set_xlabel('Epoch')
ax.set_ylabel('Ped+Cyc (R40 3D AP, moderate)')
ax.set_title('图 4  各版本 Ped+Cyc 随训练轮次的演化')
ax.legend(ncol=2, fontsize=9)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig4_epoch_curves.png'))
plt.close()

# ================================================================ 图 5
levels = {
    '损失函数超参': [('v7', '逐类 Focal'), ('v10', '面积缩放 Focal')],
    '中间特征约束': [('v11', '随机原型'), ('v12', '文本语义原型')],
    '特征生成 (VFE)': [('v9a', '密度门控'), ('v8', '密度门控+采样')],
    '融合结构': [('v5', '文本分类头'), ('v6', '无类别对比')],
}
fig, ax = plt.subplots(figsize=(9, 4.8))
yticks, ylabels, used = [], [], []
ypos = 0
for lv, items in levels.items():
    for tag, desc in items:
        r = _pick(tag)
        if r is None:
            continue
        d = r[4] - base_pedcyc
        c = '#2e7d32' if d > 2 else ('#f9a825' if d > 0 else '#c62828')
        ax.barh(ypos, d, color=c, edgecolor='black', linewidth=0.6, height=0.62)
        ax.text(d + (0.15 if d >= 0 else -0.15), ypos,
                f'{d:+.2f}', va='center',
                ha='left' if d >= 0 else 'right', fontsize=9)
        yticks.append(ypos); ylabels.append(f'{tag}  {desc}')
        ypos += 1
    ypos += 0.45
ax.axvline(0, color='black', linewidth=1)
ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('相对 Baseline 的 Ped+Cyc 变化')
ax.set_title('图 5  不同改进层面的效果对比（按层面分组）')
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig5_level_summary.png'))
plt.close()

print(f'\n图表已保存到: {OUT}')
for f in sorted(os.listdir(OUT)):
    print('  ', f)
