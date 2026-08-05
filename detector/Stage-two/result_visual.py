import pickle
import numpy as np
import plotly.graph_objects as go
from pcdet.utils.box_utils import boxes_to_corners_3d
import os

# 类别映射
# 类别颜色映射
class_colors = {
    'Car': 'red',
    'Pedestrian': 'green',
    'Cyclist': 'blue'
}

# === 输入路径 ===
result_pkl = "output-standard/kitti_models/pointpillar_painted/default/eval/eval_with_train/epoch_80/val/result.pkl"
save_dir = "vis_"+result_pkl.split("/")[0]
os.makedirs(save_dir, exist_ok=True)

# === 加载结果 ===
with open(result_pkl, "rb") as f:
    results = pickle.load(f)

# === 可视化单帧（或循环生成多个） ===
for sample in results[:100]:  # 展示前 5 帧
    frame_id = sample['frame_id']
    boxes_lidar = sample['boxes_lidar']
    scores = sample['score']
    names = sample['name']  # 字符串类别
    # labels = sample['pred_labels']
# print(results[0].keys())
# for k, v in results[0].items():
#     print(f"{k}: {v}")

    # 读取点云
    points = np.fromfile(f"data/kitti/training/velodyne/{frame_id}.bin", dtype=np.float32).reshape(-1, 4)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # 点云散点图
    scatter = go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        # marker=dict(size=1, color=z, colorscale='Viridis'),
        marker=dict(size=1, color='gray'),
        name='LiDAR points'
    )

    

    # 绘制检测框线框
    corners3d = boxes_to_corners_3d(boxes_lidar)
    box_traces = []
    for box, score, name in zip(corners3d, scores, names):
        if score < 0.2:
            continue  # 跳过低分框
        color = class_colors.get(name, 'red')
        lines = [
            [0,1],[1,2],[2,3],[3,0],
            [4,5],[5,6],[6,7],[7,4],
            [0,4],[1,5],[2,6],[3,7]
        ]
         # 一个目标的唯一组ID（用于同时控制所有线）
        group_id = f"{name}_{score:.2f}"
        for i, line in enumerate(lines):
            box_traces.append(
                go.Scatter3d(
                    x=[box[line[0], 0], box[line[1], 0]],
                    y=[box[line[0], 1], box[line[1], 1]],
                    z=[box[line[0], 2], box[line[1], 2]],
                    mode='lines',
                    line=dict(color=color, width=3),
                    legendgroup=group_id,
                    name=group_id if i==0 else None,  # 只在第一条线显示图例
                    showlegend=(i == 0)  # 只显示第一条线的图例
                )
            )

    # 组合
    fig = go.Figure(data=[scatter] + box_traces)
    fig.update_layout(
        scene=dict(
            xaxis=dict(backgroundcolor="white"),
            yaxis=dict(backgroundcolor="white"),
            zaxis=dict(backgroundcolor="white"),
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        paper_bgcolor="white",   # 整体背景
        plot_bgcolor="white",    # 绘图区背景（虽然 3D 用不到）
        title=f"Frame {frame_id} | {len(boxes_lidar)} detections"
    )

    # 保存为 HTML
    html_path = f"{save_dir}/{frame_id}.html"
    fig.write_html(html_path)
    print(f"✅ Saved interactive HTML → {html_path}")
