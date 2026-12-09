#!/usr/bin/env python
"""
生成增强版文本描述 (v2)

与旧版 (generate_text.py) 的差异
--------------------------------
旧版只有 4 个模糊变量槽:
    "A cyclist is very close on the left side of the ego car, facing forward."
      └ 类别(8种)  └距离(4档)  └方位(3种)              └朝向(4种)
    => 全部组合仅约 45 种, 三个类别的句子嵌入余弦高达 0.77~0.88

v2 新增两类信息 (按需求确认):
  1) 精确距离与方位: "12 meters ahead", "8 meters to the left"
  2) 可视化属性:
       - 截断: 无 / 轻微 <15% / 部分 15-30% / 严重 30-50% / 大部分 >50%
       - 遮挡: 无 / 部分遮挡(1) / 严重遮挡(2) / 不可见(3)
       - 朝向角: 以"正对/背对/侧面"语义化, 附精确角度

示例:
  "A cyclist at 12 meters ahead and 3 meters to the left, facing partly toward
   the camera (yaw 35 degrees), is not truncated and not occluded."

设计原则
--------
- 保持"每行一句、与 GT 顺序一一对应"的格式, 直接复用现有 add_text.py 流程;
- 句子结构稳定但变量槽丰富, 便于语言模型编码;
- 数值离散化到合理粒度, 避免过度精细导致同类别内部分散。
"""
import argparse
import glob
import math
import os
import pickle

import numpy as np


# ---------------------------------------------------------------- 类别词
def class_word(name):
    mapping = {
        'Car': 'car', 'Van': 'van', 'Truck': 'truck',
        'Pedestrian': 'pedestrian', 'Person_sitting': 'sitting person',
        'Cyclist': 'cyclist', 'Tram': 'tram', 'Misc': 'object',
    }
    return mapping.get(str(name), str(name).lower())


# ---------------------------------------------------------------- 距离
def distance_phrase(z):
    """相机系 z 为前向距离 (米)。"""
    d = abs(float(z))
    if d < 10:
        return f'{d:.1f} meters ahead'
    elif d < 30:
        return f'{d:.0f} meters ahead'
    else:
        return f'about {d / 10.0:.0f}0 meters ahead'


# ---------------------------------------------------------------- 方位
def lateral_phrase(x):
    """相机系 x: 正为右, 负为左。"""
    x = float(x)
    ax = abs(x)
    if ax < 1.0:
        return 'nearly in front'
    side = 'right' if x > 0 else 'left'
    if ax < 5:
        return f'{ax:.1f} meters to the {side}'
    return f'about {ax:.0f} meters to the {side}'


# ---------------------------------------------------------------- 截断
def truncation_phrase(t):
    t = float(t)
    if t <= 0.05:
        return 'not truncated'
    elif t <= 0.15:
        return 'slightly truncated'
    elif t <= 0.30:
        return 'partially truncated'
    elif t <= 0.50:
        return 'heavily truncated'
    return 'mostly truncated'


# ---------------------------------------------------------------- 遮挡
def occlusion_phrase(o):
    o = int(o)
    if o <= 0:
        return 'not occluded'
    elif o == 1:
        return 'partly occluded'
    elif o == 2:
        return 'largely occluded'
    return 'almost fully occluded'


# ---------------------------------------------------------------- 朝向
def orientation_phrase(ry):
    """rotation_y: 绕相机 y 轴, 0 表示车头朝 +z (背离相机)。"""
    ry = float(ry)
    deg = math.degrees(ry)
    # 归一化到 [-180, 180]
    deg = (deg + 180.0) % 360.0 - 180.0
    ad = abs(deg)
    if ad <= 30:
        rel = 'facing away from the camera'
    elif ad <= 60:
        rel = 'facing mostly away, turned to one side'
    elif ad <= 120:
        rel = 'facing sideways'
    elif ad <= 150:
        rel = 'facing mostly toward the camera, turned to one side'
    else:
        rel = 'facing toward the camera'
    return f'{rel} (yaw {deg:+.0f} degrees)'


# ---------------------------------------------------------------- 组装
def build_sentence(name, loc, ry, trunc, occl):
    cw = class_word(name)
    d = distance_phrase(loc[2])
    lat = lateral_phrase(loc[0])
    tr = truncation_phrase(trunc)
    oc = occlusion_phrase(occl)
    ori = orientation_phrase(ry)
    return f'A {cw} at {d} and {lat}, {ori}, is {tr} and {oc}.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data/kitti'))
    ap.add_argument('--out-dir', default=None,
                    help='输出文本目录, 默认 data/text_v2')
    ap.add_argument('--splits', nargs='+', default=['train', 'val'])
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(
        os.path.dirname(args.data_root), 'text_v2')
    os.makedirs(out_dir, exist_ok=True)
    print(f'输出目录: {out_dir}')

    total = 0
    uniq = set()
    for split in args.splits:
        pkl = os.path.join(args.data_root, f'kitti_infos_{split}.pkl')
        if not os.path.isfile(pkl):
            print(f'[skip] {pkl} 不存在')
            continue
        infos = pickle.load(open(pkl, 'rb'))
        print(f'\n{split}: {len(infos)} 帧')
        for info in infos:
            # 帧 ID: 优先 image_idx, 与 data/text/<id>.txt 命名一致
            fid = info.get('image', {}).get('image_idx',
                  info.get('point_cloud', {}).get('lidar_idx'))
            fid = int(fid)
            a = info['annos']
            n = len(a['name'])
            if n == 0:
                continue
            loc = np.asarray(a['location'], dtype=np.float32)
            ry = np.asarray(a['rotation_y'], dtype=np.float32)
            tr = np.asarray(a['truncated'], dtype=np.float32)
            oc = np.asarray(a['occluded'], dtype=np.float32)

            lines = []
            for i in range(n):
                s = build_sentence(a['name'][i], loc[i], ry[i], tr[i], oc[i])
                lines.append(s)
                uniq.add(s)
            with open(os.path.join(out_dir, f'{fid:06d}.txt'), 'w',
                      encoding='utf-8') as f:
                f.write('\n'.join(lines) + '\n')
            total += len(lines)

    print(f'\n总计生成 {total} 条描述')
    print(f'不同句子数: {len(uniq)}  (旧版约 45 种模板组合)')
    print('\n样例:')
    for s in list(uniq)[:8]:
        print('  ' + s)


if __name__ == '__main__':
    main()
