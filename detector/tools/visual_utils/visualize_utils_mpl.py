import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # 后端设为Agg，支持无显示服务器保存图像
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D, art3d

box_colormap = [
    [1, 1, 1],
    [0, 1, 0],
    [0, 1, 1],
    [1, 1, 0],
]

def boxes_to_corners_3d(boxes3d):
    boxes3d = np.array(boxes3d)
    template = np.array([
        [1, 1, -1], [1, -1, -1], [-1, -1, -1], [-1, 1, -1],
        [1, 1, 1], [1, -1, 1], [-1, -1, 1], [-1, 1, 1],
    ]) / 2

    corners3d = np.expand_dims(boxes3d[:, 3:6], 1) * template[None, :, :]
    for i in range(boxes3d.shape[0]):
        rot = boxes3d[i, 6]
        rot_mat = np.array([[np.cos(rot), -np.sin(rot), 0],
                            [np.sin(rot), np.cos(rot), 0],
                            [0, 0, 1]])
        corners3d[i] = corners3d[i] @ rot_mat.T + boxes3d[i, None, 0:3]
    return corners3d


def draw_corners3d(ax, corners3d, color='g', linewidth=1):
    for b in corners3d:
        b = np.array(b)
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0],
            [4, 5], [5, 6], [6, 7], [7, 4],
            [0, 4], [1, 5], [2, 6], [3, 7],
        ]
        for e in edges:
            ax.plot(*zip(b[e[0]], b[e[1]]), color=color, linewidth=linewidth)


def draw_scenes(points, gt_boxes=None, ref_boxes=None, ref_scores=None, ref_labels=None, save_path="demo_result.png"):
    if not isinstance(points, np.ndarray):
        points = points.cpu().numpy()
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               c=points[:, 3] if points.shape[1] > 3 else 'gray',
               cmap='viridis', s=0.5)

    # 绘制预测框
    if ref_boxes is not None and len(ref_boxes) > 0:
        ref_boxes = ref_boxes.cpu().numpy() if torch.is_tensor(ref_boxes) else ref_boxes
        ref_corners3d = boxes_to_corners_3d(ref_boxes)
        for i, corners in enumerate(ref_corners3d):
            color = box_colormap[int(ref_labels[i] % len(box_colormap))] if ref_labels is not None else [0, 1, 0]
            draw_corners3d(ax, [corners], color=color)

    # 绘制GT框
    if gt_boxes is not None and len(gt_boxes) > 0:
        gt_corners3d = boxes_to_corners_3d(gt_boxes)
        draw_corners3d(ax, gt_corners3d, color='b')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.view_init(elev=20, azim=-45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
