"""
论文级对比图: Baseline vs Ours (Class-adaptive Focal Loss)

图 A : 各类别 AP 分组柱状图 + 提升量标注
图 B : 小目标指标对比 (Ped / Cyc / Ped+Cyc)
图 C : 总训练损失下降曲线
图 D : 分类损失 (rpn_loss_cls) 下降曲线
图 E : 定位损失 (rpn_loss_loc) 下降曲线
图 F : 方向损失 (rpn_loss_dir) 下降曲线
图 G : 融合辅助损失 (loss_text) 下降曲线
图 H : 类别原型对齐损失 (loss_class_proto, 仅部分版本含此项)
图 I : 各损失子项收敛水平汇总柱状图
图 J : 相对 Baseline 的提升量

输出: detector/figures_paper/
"""
import os
import re
import glob
import json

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
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------ 最终结果
# 口径: R40 3D AP moderate (Car@0.70,0.50,0.50; Ped/Cyc@0.50,0.25,0.25)
FINAL = {
    'Baseline': {'Car': 94.29, 'Pedestrian': 79.52, 'Cyclist': 82.97},
    'Ours':     {'Car': 94.29, 'Pedestrian': 79.26, 'Cyclist': 87.21},
}
CLASSES = ['Car', 'Pedestrian', 'Cyclist']
C_BASE = '#9e9e9e'
C_OURS = '#2e7d32'

base_tot = FINAL['Baseline']['Pedestrian'] + FINAL['Baseline']['Cyclist']
ours_tot = FINAL['Ours']['Pedestrian'] + FINAL['Ours']['Cyclist']


# ============================================================ 图 A
fig, ax = plt.subplots(figsize=(7.4, 4.6))
x = np.arange(len(CLASSES))
w = 0.34
bv = [FINAL['Baseline'][c] for c in CLASSES]
ov = [FINAL['Ours'][c] for c in CLASSES]

b1 = ax.bar(x - w / 2, bv, w, label='Baseline', color=C_BASE, edgecolor='black', linewidth=0.8)
b2 = ax.bar(x + w / 2, ov, w, label='Ours', color=C_OURS, edgecolor='black', linewidth=0.8)

for b, v in zip(b1, bv):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f'{v:.2f}',
            ha='center', fontsize=9)
for b, v, b0 in zip(b2, ov, bv):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f'{v:.2f}',
            ha='center', fontsize=9)
    d = v - b0
    if abs(d) > 0.05:
        col = '#2e7d32' if d > 0 else '#c62828'
        # 提升量标注放在两柱正上方, 避免与柱体重叠
        ax.text(b.get_x() + b.get_width() / 2, max(v, b0) + 2.4,
                f'{d:+.2f}', ha='center', color=col,
                fontsize=10.5, fontweight='bold')

ax.set_xticks(x); ax.set_xticklabels(CLASSES)
ax.set_ylabel('R40 3D AP (moderate)')
ax.set_ylim(70, 104)
ax.set_title('图 A  各类别检测精度对比（KITTI val）', fontsize=12)
ax.legend(loc='lower right', frameon=True)
ax.grid(axis='y', alpha=0.28, linestyle='--', linewidth=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'figA_main_results.png'))
plt.close()

# ============================================================ 图 B
fig, ax = plt.subplots(figsize=(7.4, 4.4))
labels = ['Pedestrian', 'Cyclist', 'Ped + Cyc']
bv2 = [FINAL['Baseline']['Pedestrian'], FINAL['Baseline']['Cyclist'], base_tot]
ov2 = [FINAL['Ours']['Pedestrian'], FINAL['Ours']['Cyclist'], ours_tot]
x2 = np.arange(len(labels)); w2 = 0.34

c1 = ax.bar(x2 - w2 / 2, bv2, w2, label='Baseline', color=C_BASE, edgecolor='black', linewidth=0.8)
c2 = ax.bar(x2 + w2 / 2, ov2, w2, label='Ours', color=C_OURS, edgecolor='black', linewidth=0.8)
for b, v in zip(c1, bv2):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f'{v:.2f}', ha='center', fontsize=9)
for b, v, b0 in zip(c2, ov2, bv2):
    ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f'{v:.2f}', ha='center', fontsize=9)
    ax.text(b.get_x() + b.get_width() / 2, max(v, b0) + 9.0, f'{v - b0:+.2f}',
            ha='center', color='#2e7d32', fontsize=10.5, fontweight='bold')

ax.set_xticks(x2); ax.set_xticklabels(labels)
ax.set_ylabel('R40 3D AP (moderate)')
ax.set_ylim(0, 205)
ax.set_title('图 B  小目标检测指标对比', fontsize=12)
ax.legend(loc='upper left', frameon=True)
ax.grid(axis='y', alpha=0.28, linestyle='--', linewidth=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'figB_small_object.png'))
plt.close()

# ============================================================ Loss 子项
from tensorboard.backend.event_processing import event_accumulator  # noqa: E402


def load_scalar(name, tag):
    fs = sorted(glob.glob(
        os.path.join(ROOT, 'output/kitti_models', name, 'default/tensorboard/events.out*')))
    pts = []
    for f in fs:
        try:
            ea = event_accumulator.EventAccumulator(f, size_guidance={'scalars': 0})
            ea.Reload()
            if tag in ea.Tags()['scalars']:
                for e in ea.Scalars(tag):
                    pts.append((e.step, e.value))
        except Exception:
            pass
    if not pts:
        return np.array([]), np.array([])
    # 续训会在同一 step 产生多条记录 (step 未被重置), 按 step 保留最后写入的值
    dedup = {}
    for s, v in pts:
        dedup[s] = v
    steps = sorted(dedup)
    arr = np.array([[s, dedup[s]] for s in steps], dtype=float)
    return arr[:, 0], arr[:, 1]


def smooth(y, k):
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode='valid')


# 两版本 step 均为全局计数, 每轮 1856 步 × 80 = 148480, 口径一致, 无需折算。
# (核验: baseline 与 v11 的 tensorboard 最大 step 均为 148480)
STEP_SCALE = 1.0
NAME_B = 'pointpillar_painted'
NAME_V = 'pointpillar_painted_v7'

LOSS_ITEMS = [
    ('train/loss_total',      '图 C   总训练损失',            'loss_total'),
    ('train/rpn_loss_cls',    '图 D   分类损失 (rpn_loss_cls)', 'loss_cls'),
    ('train/rpn_loss_loc',    '图 E   定位损失 (rpn_loss_loc)', 'loss_loc'),
    ('train/rpn_loss_dir',    '图 F   方向损失 (rpn_loss_dir)', 'loss_dir'),
    ('train/loss_text',       '图 G   文本对齐损失 (loss_text)', 'loss_text'),
]

summary_stats = {}
print('加载 loss 子项曲线...')
for tag, title, key in LOSS_ITEMS:
    sb, lb = load_scalar(NAME_B, tag)
    sv, lv = load_scalar(NAME_V, tag)
    if not len(sb) or not len(sv):
        print(f'  [skip] {tag}: baseline={len(sb)} v11={len(sv)}')
        continue
    sv = sv * STEP_SCALE
    K = 400
    yb, yv = smooth(lb, K), smooth(lv, K)
    fb = float(np.mean(yb[-2000:])) if len(yb) > 2000 else float(np.mean(yb))
    fv = float(np.mean(yv[-2000:])) if len(yv) > 2000 else float(np.mean(yv))
    summary_stats[key] = {'baseline': round(fb, 4), 'Ours': round(fv, 4),
                          'delta_pct': round((fv - fb) / fb * 100, 2)}
    print(f'  {key:<11} final: baseline={fb:.4f}  v11={fv:.4f}  ({(fv-fb)/fb*100:+.2f}%)')

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(sb[:len(yb)], yb, color=C_BASE, linewidth=1.6, label='Baseline')
    ax.plot(sv[:len(yv)], yv, color=C_OURS, linewidth=1.6, label='Ours')
    ax.set_xlabel('Iteration')
    ax.set_ylabel(title.split('  ')[-1])
    ax.set_title(f'{title}下降曲线（滑动平均）', fontsize=12)
    ax.legend(frameon=True)
    ax.grid(alpha=0.28, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f'fig_{key}.png'))
    plt.close()

# ============================================================ 图 H: proto loss
sv, lv = load_scalar(NAME_V, 'train/loss_class_proto')
if len(sv):
    sv = sv * STEP_SCALE
    yv = smooth(lv, 400)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(sv[:len(yv)], yv, color='#d84315', linewidth=1.6, label='类别原型对齐损失')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('loss_class_proto')
    ax.set_title('图 H  类别原型对齐损失下降曲线', fontsize=12)
    ax.legend(frameon=True)
    ax.grid(alpha=0.28, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fig_loss_proto.png'))
    plt.close()
    fv = float(np.mean(yv[-2000:]))
    summary_stats['loss_proto'] = {'baseline': None, 'Ours': round(fv, 4), 'delta_pct': None}
    print(f'  loss_proto  final: v11={fv:.4f}')

# ============================================================ 图 I: 收敛水平汇总
if summary_stats:
    keys = [k for k in summary_stats if summary_stats[k]['baseline'] is not None]
    zh = {'loss_total': '总损失', 'loss_cls': '分类损失', 'loss_loc': '定位损失',
          'loss_dir': '方向损失', 'loss_text': '文本对齐'}
    xb = np.arange(len(keys)); wb = 0.34
    bvals = [summary_stats[k]['baseline'] for k in keys]
    vvals = [summary_stats[k]['Ours'] for k in keys]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(xb - wb / 2, bvals, wb, label='Baseline', color=C_BASE, edgecolor='black', linewidth=0.8)
    ax.bar(xb + wb / 2, vvals, wb, label='Ours', color=C_OURS, edgecolor='black', linewidth=0.8)
    for i, (b0, v0) in enumerate(zip(bvals, vvals)):
        ax.text(i - wb / 2, b0 + max(bvals) * 0.015, f'{b0:.3f}', ha='center', fontsize=8.5)
        ax.text(i + wb / 2, v0 + max(bvals) * 0.015, f'{v0:.3f}', ha='center', fontsize=8.5)
        ax.text(i, max(b0, v0) + max(bvals) * 0.06, f'{(v0-b0)/b0*100:+.1f}%',
                ha='center', fontsize=9, fontweight='bold',
                color='#2e7d32' if v0 < b0 else '#c62828')
    ax.set_xticks(xb); ax.set_xticklabels([zh.get(k, k) for k in keys])
    ax.set_ylabel('收敛后损失值（末段均值）')
    ax.set_title('图 I  各损失子项收敛水平对比', fontsize=12)
    ax.legend(frameon=True)
    ax.grid(axis='y', alpha=0.28, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'figI_loss_summary.png'))
    plt.close()

with open(os.path.join(OUT, 'loss_stats.json'), 'w') as f:
    json.dump(summary_stats, f, indent=2, ensure_ascii=False)

# ============================================================ 图 J
fig, ax = plt.subplots(figsize=(7.4, 4.4))
items = ['Car', 'Pedestrian', 'Cyclist', 'Ped+Cyc']
bv3 = [FINAL['Baseline']['Car'], FINAL['Baseline']['Pedestrian'],
       FINAL['Baseline']['Cyclist'], base_tot]
ov3 = [FINAL['Ours']['Car'], FINAL['Ours']['Pedestrian'],
       FINAL['Ours']['Cyclist'], ours_tot]
deltas = [o - b for o, b in zip(ov3, bv3)]
colors = ['#2e7d32' if d > 0.5 else ('#f9a825' if d > -0.5 else '#c62828') for d in deltas]
bars = ax.barh(items, deltas, color=colors, edgecolor='black', linewidth=0.8, height=0.6)
ax.axvline(0, color='black', linewidth=1.1)
for b, d in zip(bars, deltas):
    ax.text(d + (0.08 if d >= 0 else -0.08), b.get_y() + b.get_height() / 2,
            f'{d:+.2f}', va='center', ha='left' if d >= 0 else 'right',
            fontsize=10.5, fontweight='bold')
ax.set_xlabel('AP 提升（相对 Baseline）')
ax.set_title('图 J  Ours 相对 Baseline 的精度提升', fontsize=12)
ax.set_xlim(min(deltas) - 1.5, max(deltas) + 1.5)
ax.grid(axis='x', alpha=0.28, linestyle='--', linewidth=0.6)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(OUT, 'figJ_improvement.png'))
plt.close()

print(f'\n图表已保存到: {OUT}')
for f in sorted(os.listdir(OUT)):
    print('  ', f)
