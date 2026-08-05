import open3d as o3d
import numpy as np
import os

def draw_box(center, size, yaw, color=[0,1,0]):
    h, w, l = size
    x_corners = [ l/2,  l/2, -l/2, -l/2,  l/2,  l/2, -l/2, -l/2]
    y_corners = [ 0, 0, 0, 0, -h, -h, -h, -h]
    z_corners = [ w/2, -w/2, -w/2,  w/2,  w/2, -w/2, -w/2,  w/2]
    corners = np.vstack((x_corners, y_corners, z_corners))

    R = np.array([
        [ np.cos(yaw), 0, np.sin(yaw)],
        [ 0, 1, 0],
        [-np.sin(yaw), 0, np.cos(yaw)]
    ])
    corners_3d = R @ corners + np.array(center).reshape(3,1)

    lines = [
        [0,1],[1,2],[2,3],[3,0],
        [4,5],[5,6],[6,7],[7,4],
        [0,4],[1,5],[2,6],[3,7]
    ]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(corners_3d.T),
        lines=o3d.utility.Vector2iVector(lines)
    )
    line_set.paint_uniform_color(color)
    return line_set


def visualize_lidar_with_boxes(lidar_path, pred_boxes=None, gt_boxes=None, save_path="output_vis.png"):
    # === 读取点云 ===
    if lidar_path.endswith(".bin"):
        points = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    elif lidar_path.endswith(".npy"):
        points = np.load(lidar_path)[:, :3]
    else:
        raise ValueError("Unsupported format")

    # 随机采样点（避免渲染太慢）
    if points.shape[0] > 40000:
        idx = np.random.choice(points.shape[0], 40000, replace=False)
        points = points[idx]

    # 构建点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.paint_uniform_color([0.3, 0.3, 0.3])

    vis_objects = [pcd]

    # 添加预测框
    if pred_boxes is not None:
        for box in pred_boxes:
            vis_objects.append(draw_box(box[:3], box[3:6], box[6], color=[0,1,0]))

    # 添加GT框
    if gt_boxes is not None:
        for box in gt_boxes:
            vis_objects.append(draw_box(box[:3], box[3:6], box[6], color=[1,1,0]))

    # === 无头渲染 ===
    w, h = 1280, 720
    renderer = o3d.visualization.rendering.OffscreenRenderer(w, h)
    scene = renderer.scene
    scene.set_background([1, 1, 1, 1])
    scene.scene.set_lighting(scene.LightingProfile.NO_SHADOWS, np.array([0, 0, 0]))

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"

    for obj in vis_objects:
        scene.add_geometry(str(id(obj)), obj, mat)

    renderer.setup_camera(60, np.array([0, 0, 0]), np.array([0, 0, 30]), np.array([0, 1, 0]))
    img = renderer.render_to_image()
    o3d.io.write_image(save_path, img)
    print(f"✅ 已保存可视化图像: {save_path}")


if __name__ == "__main__":
    lidar_path = "data/refer-kitti/KITTI/training/velodyne/0000/000000.bin"
    pred_boxes = np.array([
        [10.0, 1.5, 15.0, 1.5, 1.7, 3.8, 0.0],
        [5.0, 1.5, 10.0, 1.6, 1.8, 4.0, 1.57],
    ])
    gt_boxes = np.array([
        [10.1, 1.5, 15.1, 1.5, 1.7, 3.8, 0.0],
        [5.1, 1.5, 10.2, 1.6, 1.8, 4.0, 1.57],
    ])
    visualize_lidar_with_boxes(lidar_path, pred_boxes, gt_boxes, save_path="vis_lidar_offscreen.png")
