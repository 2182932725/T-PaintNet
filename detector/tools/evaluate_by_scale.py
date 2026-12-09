"""
像素级分桶评估: 按 2D 框高度 / 点数 / 距离分桶统计检测性能

目的
----
当前所有指标都是"类别层面"(Car/Ped/Cyc), 但"小目标"本质是像素/点云层面的尺度属性。
本脚本按多种尺度定义分桶, 统计各桶内的 Recall / Precision / F1,
以回答: 本文方法的提升究竟集中在哪个尺度区间?

分桶维度
--------
1. 2D 框高度 (像素尺度, 对标 COCO small/medium/large):
       h < 32 ,  32 <= h < 64 ,  h >= 64
2. 点云数量 (3D 稀疏度):
       n < 50 ,  50 <= n < 200 ,  n >= 200
3. 距离 (鸟瞰距离):
       d < 20m ,  20 <= d < 40m ,  d >= 40m

匹配策略与 analyze_detection.py 一致 (KITTI 标准 3D IoU, 按类别 + 分数排序贪心匹配)。

用法:
    python tools/evaluate_by_scale.py --out figures_paper
"""
import argparse
import os
import pickle
from collections import defaultdict

import numpy as np

from analyze_detection import _corners, _convex_clip, _poly_area

CLASSES = ['Car', 'Pedestrian', 'Cyclist']
IOU_THRESH = {'Car': 0.70, 'Pedestrian': 0.50, 'Cyclist': 0.50}
SCORE_THRESH = 0.3

# 分桶定义: (名称, 下界含, 上界不含, 单位说明)
BUCKETS = {
    'height': [('h<32', 0, 32), ('32<=h<64', 32, 64), ('h>=64', 64, 1e9)],
    'npoints': [('n<50', 0, 50), ('50<=n<200', 50, 200), ('n>=200', 200, 1e9)],
    'distance': [('d<20m', 0, 20), ('20<=d<40m', 20, 40), ('d>=40m', 40, 1e9)],
}


def boxes3d_iou(box_a, box_b):
    ca, cb = _corners(box_a), _corners(box_b)
    aa, ab = _poly_area(ca), _poly_area(cb)
    if aa <= 0 or ab <= 0:
        return 0.0
    inter = _poly_area(_convex_clip(ca, cb))
    union = aa + ab - inter
    return float(inter / union) if union > 0 else 0.0


def bucket_of(value, ranges):
    for name, lo, hi in ranges:
        if lo <= value < hi:
            return name
    return ranges[-1][0]


def evaluate(pred_path, gt_path, score_thresh=SCORE_THRESH):
    """返回 {维度: {桶名: {类别: {TP, FP, FN}}}}"""
    preds = pickle.load(open(pred_path, 'rb'))
    gts = pickle.load(open(gt_path, 'rb'))

    # 结果容器
    res = {dim: {b[0]: {c: {'TP': 0, 'FP': 0, 'FN': 0} for c in CLASSES}
                 for b in ranges}
           for dim, ranges in BUCKETS.items()}

    gt_map = {}
    for g in gts:
        key = str(g.get('image', {}).get('image_idx',
                  g.get('point_cloud', {}).get('lidar_idx')))
        gt_map[key] = g

    for pr in preds:
        fid = str(pr['frame_id'])
        gt = gt_map.get(fid)
        if gt is None:
            continue
        ga = gt['annos']

        g_names = [str(x) for x in np.asarray(ga['name']).tolist()]
        g_boxes = np.asarray(ga['gt_boxes_lidar'], dtype=np.float32)
        g_bbox = np.asarray(ga['bbox'], dtype=np.float32)
        g_npts = np.asarray(ga.get('num_points_in_gt',
                                   np.zeros(len(g_names))), dtype=np.float32)

        p_names = [str(x) for x in np.asarray(pr['name']).tolist()]
        p_boxes = np.asarray(pr['boxes_lidar'], dtype=np.float32)
        p_scores = np.asarray(pr['score'], dtype=np.float32)

        for cls in CLASSES:
            # GT 索引 + 各维度所属桶
            gt_info = []
            for i, nm in enumerate(g_names):
                if nm != cls or i >= len(g_boxes):
                    continue
                h = float(g_bbox[i][3] - g_bbox[i][1])
                n = float(g_npts[i])
                d = float(np.hypot(g_boxes[i][0], g_boxes[i][1]))
                gt_info.append({
                    'idx': i,
                    'height': bucket_of(h, BUCKETS['height']),
                    'npoints': bucket_of(n, BUCKETS['npoints']),
                    'distance': bucket_of(d, BUCKETS['distance']),
                })

            pr_idx = [i for i, nm in enumerate(p_names)
                      if nm == cls and i < len(p_scores)
                      and p_scores[i] >= score_thresh]
            pr_idx.sort(key=lambda i: -p_scores[i])

            matched = set()          # 已匹配的 GT idx
            matched_pred = set()     # 已匹配的预测 idx
            matched_gt_info = []     # 已匹配 GT 的桶信息
            for pi in pr_idx:
                best_iou, best = 0.0, None
                for gi in gt_info:
                    if gi['idx'] in matched:
                        continue
                    iou = boxes3d_iou(p_boxes[pi], g_boxes[gi['idx']])
                    if iou > best_iou:
                        best_iou, best = iou, gi
                if best is not None and best_iou >= IOU_THRESH[cls]:
                    matched.add(best['idx'])
                    matched_pred.add(pi)
                    matched_gt_info.append(best)

            # ---- TP: 被匹配的 GT, 按它所属桶累加 ----
            for gi in matched_gt_info:
                for dim in BUCKETS:
                    res[dim][gi[dim]][cls]['TP'] += 1

            # ---- FN: 未匹配的 GT ----
            for gi in gt_info:
                if gi['idx'] in matched:
                    continue
                for dim in BUCKETS:
                    res[dim][gi[dim]][cls]['FN'] += 1

            # ---- FP: 未匹配的预测, 按空间最近的同类 GT 所属桶近似归属 ----
            # (预测本身无尺度标签, 用最近 GT 的尺度作为其作用区间)
            for pi in pr_idx:
                if pi in matched_pred:
                    continue
                nearest, nd = None, np.inf
                for gi in gt_info:
                    dd = np.hypot(p_boxes[pi][0] - g_boxes[gi['idx']][0],
                                  p_boxes[pi][1] - g_boxes[gi['idx']][1])
                    if dd < nd:
                        nd, nearest = dd, gi
                if nearest is not None:
                    for dim in BUCKETS:
                        res[dim][nearest[dim]][cls]['FP'] += 1
    return res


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
        'Ours': ('pointpillar_painted_v7', 80),
    }

    all_res = {}
    for label, (name, ep) in targets.items():
        pp = os.path.join(root, f'output/kitti_models/{name}/default',
                          f'eval/eval_with_train/epoch_{ep}/val/result.pkl')
        if not os.path.isfile(pp):
            print(f'[skip] {label}: {pp} 不存在')
            continue
        print(f'评估 {label} ...')
        all_res[label] = evaluate(pp, gt_path, args.score_thresh)

    # ---------------- 输出 ----------------
    for dim, ranges in BUCKETS.items():
        print()
        print('=' * 78)
        print(f'分桶维度: {dim}')
        print('=' * 78)
        for bname, _, _ in ranges:
            print(f'\n  [{bname}]')
            print(f'  {"类别":<12}{"版本":<10}{"TP":>7}{"FP":>7}{"FN":>7}'
                  f'{"Recall":>9}{"Precision":>11}')
            print('  ' + '-' * 62)
            for cls in CLASSES:
                for lab in all_res:
                    s = all_res[lab][dim][bname][cls]
                    if s['TP'] + s['FN'] == 0:
                        continue
                    rec = s['TP'] / (s['TP'] + s['FN']) * 100
                    pre = s['TP'] / max(1, s['TP'] + s['FP']) * 100
                    print(f'  {cls:<12}{lab:<10}{s["TP"]:>7}{s["FP"]:>7}'
                          f'{s["FN"]:>7}{rec:>8.1f}%{pre:>10.1f}%')

    with open(os.path.join(out_dir, 'scale_stats.pkl'), 'wb') as f:
        pickle.dump(all_res, f)
    print(f'\n结果已保存: {os.path.join(out_dir, "scale_stats.pkl")}')


if __name__ == '__main__':
    main()
