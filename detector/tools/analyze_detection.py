"""
检测误差分析: 按 KITTI 标准做 3D IoU 匹配, 统计 TP / FP / FN。

用于论文的误差分析图: 对比 Baseline 与本文方法 (Ours) 在各类别上的
   - TP (真阳性, 正确检出)
   - FP (误检, 虚警)
   - FN (漏检)

匹配策略 (遵循 KITTI 官方评测惯例):
  1. 按难度分组 (easy / moderate / hard), 基于 bbox 高度、截断率、遮挡等级
  2. 对每个类别, 按预测分数从高到低排序
  3. 依次与同类别、同难度的未匹配 GT 做 3D IoU 匹配, IoU >= 阈值则记为 TP
  4. 未匹配的预测记为 FP, 未匹配的 GT 记为 FN
  5. 分数低于阈值的预测不参与匹配 (减少大量低分噪声预测计入 FP)

用法:
    python tools/analyze_detection.py --out figures_paper
"""
import argparse
import os
import pickle

import numpy as np

# KITTI 3D IoU 阈值 (与 AP_R40@0.70 等口径对应)
IOU_THRESH = {'Car': 0.70, 'Pedestrian': 0.50, 'Cyclist': 0.50}
SCORE_THRESH = 0.3      # 低于此分数的预测不计入统计
CLASSES = ['Car', 'Pedestrian', 'Cyclist']


def to_numpy(x, dtype=np.float32):
    if x is None:
        return np.zeros((0,), dtype=dtype)
    if isinstance(x, np.ndarray) and x.dtype != object:
        return x.astype(dtype)
    return np.asarray(x, dtype=dtype)


def _corners(box):
    """旋转框的 4 个 BEV 角点。box: [x, y, z, dx, dy, dz, heading]"""
    x, y, _, dx, dy, _, yaw = box[:7]
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([[dx / 2, dy / 2], [-dx / 2, dy / 2],
                      [-dx / 2, -dy / 2], [dx / 2, -dy / 2]], dtype=np.float64)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([x, y], dtype=np.float64)


def _ccw(poly):
    """确保多边形顶点为逆时针顺序 (带符号面积为正)。"""
    x, y = poly[:, 0], poly[:, 1]
    signed = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    if signed < 0:
        return poly[::-1].copy()
    return poly


def _convex_clip(subject, clip):
    """Sutherland-Hodgman 凸多边形裁剪。统一转为逆时针后裁剪。"""
    subject = _ccw(np.asarray(subject, dtype=np.float64))
    clip = _ccw(np.asarray(clip, dtype=np.float64))

    def inside(p, a, b):
        # 逆时针多边形: 点在边 a->b 左侧 (含边界) 视为内部
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

    def inter(p, q, a, b):
        # 求线段 p->q 与直线 a->b 的交点
        d1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        d2 = (b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])
        if abs(d1 - d2) < 1e-12:
            return p
        t = d1 / (d1 - d2)
        return p + t * (q - p)

    output = [tuple(p) for p in subject]
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        inp = output
        output = []
        if not inp:
            break
        prev = inp[-1]
        for cur in inp:
            if inside(cur, a, b):
                if not inside(prev, a, b):
                    output.append(tuple(inter(np.array(prev), np.array(cur), a, b)))
                output.append(cur)
            elif inside(prev, a, b):
                output.append(tuple(inter(np.array(prev), np.array(cur), a, b)))
            prev = cur
    return np.array(output, dtype=np.float64) if output else np.zeros((0, 2))


def _poly_area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def boxes3d_iou(box_a, box_b):
    """BEV 平面旋转框 IoU (Sutherland-Hodgman 精确多边形裁剪, 无第三方依赖)。"""
    ca, cb = _corners(box_a), _corners(box_b)
    # 面积快速剔除
    aa = _poly_area(ca)
    ab = _poly_area(cb)
    if aa <= 0 or ab <= 0:
        return 0.0
    inter_poly = _convex_clip(ca, cb)
    inter = _poly_area(inter_poly)
    union = aa + ab - inter
    return float(inter / union) if union > 0 else 0.0


def difficulty_of(bbox_h, trunc, occl):
    """KITTI 难度: 1=easy, 2=moderate, 3=hard, -1=忽略"""
    if bbox_h >= 40 and trunc <= 0.15 and occl <= 0:
        return 1
    if bbox_h >= 25 and trunc <= 0.30 and occl <= 1:
        return 2
    if bbox_h >= 25 and trunc <= 0.50 and occl <= 2:
        return 3
    return -1


def analyze(pred_path, gt_path, iou_thresh_dict, score_thresh=SCORE_THRESH):
    preds = pickle.load(open(pred_path, 'rb'))
    gts = pickle.load(open(gt_path, 'rb'))

    stats = {c: {'TP': 0, 'FP': 0, 'FN': 0} for c in CLASSES}
    gt_map = {str(g.get('image', {}).get('image_idx',
                g.get('point_cloud', {}).get('lidar_idx'))): g for g in gts}

    for pr in preds:
        fid = str(pr['frame_id'])
        gt = gt_map.get(fid)
        if gt is None:
            continue
        ga = gt['annos']

        # --- 整理 GT ---
        g_names = [str(x) for x in to_numpy(ga['name'], dtype=object).tolist()] \
            if 'name' in ga else []
        if len(g_names) == 0:
            g_names = [str(x) for x in np.asarray(ga['name']).tolist()]
        g_boxes = np.asarray(ga['gt_boxes_lidar'] if 'gt_boxes_lidar' in ga
                             else ga['boxes_lidar'], dtype=np.float32)
        g_bbox = np.asarray(ga['bbox'], dtype=np.float32)
        g_trunc = np.asarray(ga['truncated'], dtype=np.float32)
        g_occl = np.asarray(ga['occluded'], dtype=np.float32)

        # --- 整理预测 ---
        p_names = [str(x) for x in np.asarray(pr['name']).tolist()]
        p_boxes = np.asarray(pr['boxes_lidar'], dtype=np.float32)
        p_scores = np.asarray(pr['score'], dtype=np.float32)
        p_bbox = np.asarray(pr['bbox'], dtype=np.float32)

        for cls in CLASSES:
            # GT: 只保留该类且难度有效的
            gt_idx = []
            for i, nm in enumerate(g_names):
                if nm != cls or i >= len(g_boxes):
                    continue
                h = g_bbox[i][3] - g_bbox[i][1] if i < len(g_bbox) else 0
                d = difficulty_of(h, g_trunc[i], g_occl[i])
                if d > 0:
                    gt_idx.append(i)

            # 预测: 该类且分数达标
            pr_idx = [i for i, nm in enumerate(p_names)
                      if nm == cls and i < len(p_scores) and p_scores[i] >= score_thresh]
            pr_idx.sort(key=lambda i: -p_scores[i])

            matched_gt = set()
            tp = 0
            for pi in pr_idx:
                best_iou, best_gi = 0.0, -1
                for gi in gt_idx:
                    if gi in matched_gt:
                        continue
                    iou = boxes3d_iou(p_boxes[pi], g_boxes[gi])
                    if iou > best_iou:
                        best_iou, best_gi = iou, gi
                if best_iou >= iou_thresh_dict[cls]:
                    tp += 1
                    matched_gt.add(best_gi)

            fp = len(pr_idx) - tp
            fn = len(gt_idx) - len(matched_gt)
            stats[cls]['TP'] += tp
            stats[cls]['FP'] += fp
            stats[cls]['FN'] += fn

    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='figures_paper')
    ap.add_argument('--score-thresh', type=float, default=SCORE_THRESH)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gt_path = os.path.join(root, 'data/kitti/kitti_infos_val.pkl')
    out_dir = os.path.join(root, args.out)
    os.makedirs(out_dir, exist_ok=True)

    targets = {
        'Baseline': ('pointpillar_painted', 80),
        'Ours': ('pointpillar_painted_v11', 80),
    }

    results = {}
    for label, (name, ep) in targets.items():
        pp = os.path.join(root, f'output/kitti_models/{name}/default',
                          f'eval/eval_with_train/epoch_{ep}/val/result.pkl')
        if not os.path.isfile(pp):
            print(f'[skip] {label}: 找不到 {pp}')
            continue
        print(f'分析 {label} ...')
        st = analyze(pp, gt_path, IOU_THRESH, args.score_thresh)
        results[label] = st
        for c in CLASSES:
            s = st[c]
            tot = s['TP'] + s['FN']
            rec = s['TP'] / tot * 100 if tot else 0
            print(f'  {c:<11} TP={s["TP"]:>6}  FP={s["FP"]:>6}  FN={s["FN"]:>6}  '
                  f'Recall={rec:5.1f}%')

    with open(os.path.join(out_dir, 'detection_stats.pkl'), 'wb') as f:
        pickle.dump(results, f)
    print(f'\n统计结果已保存: {os.path.join(out_dir, "detection_stats.pkl")}')


if __name__ == '__main__':
    main()
