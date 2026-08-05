import numpy as np
import torch
import plotly.graph_objects as go

box_colormap = [
    [255, 255, 255],
    [0, 255, 0],
    [0, 255, 255],
    [255, 255, 0],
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
        rot_mat = np.array([
            [np.cos(rot), -np.sin(rot), 0],
            [np.sin(rot), np.cos(rot), 0],
            [0, 0, 1]
        ])
        corners3d[i] = corners3d[i] @ rot_mat.T + boxes3d[i, None, 0:3]
    return corners3d


def draw_box(fig, corners, color='green'):
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ]
    for e in edges:
        fig.add_trace(go.Scatter3d(
            x=[corners[e[0], 0], corners[e[1], 0]],
            y=[corners[e[0], 1], corners[e[1], 1]],
            z=[corners[e[0], 2], corners[e[1], 2]],
            mode='lines',
            line=dict(color=color, width=3),
            showlegend=False
        ))


def draw_scenes(points, ref_boxes=None, ref_scores=None, ref_labels=None, save_path="demo_result.html"):
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()

    fig = go.Figure()

    # 绘制点云
    fig.add_trace(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        mode='markers',
        marker=dict(
            size=2,
            color=points[:, 2],  # 用Z高度上色
            colorscale='Viridis',
            opacity=0.8
        )
    ))

    print(ref_boxes)

    # 绘制检测框
    if ref_boxes is not None and len(ref_boxes) > 0:
        ref_boxes = ref_boxes.cpu().numpy() if torch.is_tensor(ref_boxes) else ref_boxes
        ref_corners3d = boxes_to_corners_3d(ref_boxes)
        for i, corners in enumerate(ref_corners3d):
            color = f'rgb({box_colormap[int(ref_labels[i] % len(box_colormap))][0]},' \
                     f'{box_colormap[int(ref_labels[i] % len(box_colormap))][1]},' \
                     f'{box_colormap[int(ref_labels[i] % len(box_colormap))][2]})' if ref_labels is not None else 'green'
            draw_box(fig, corners, color)

    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data',
        ),
        margin=dict(l=0, r=0, b=0, t=0)
    )

    fig.write_html(save_path)
    print(f"✅ Saved interactive visualization to {save_path}")
