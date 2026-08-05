import os
import argparse
import torch
import numpy as np
from pathlib import Path
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network, load_data_to_gpu
from pcdet.datasets import DatasetTemplate
from pcdet.utils import common_utils

# 新增：可视化模块（服务器无显示环境用）
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, required=True, help='specify the config for demo')
    parser.add_argument('--data_path', type=str, required=True, help='specify the point cloud data file or folder')
    parser.add_argument('--ckpt', type=str, required=True, help='specify the pretrained model')
    parser.add_argument('--ext', type=str, default='.bin', help='file extension for point cloud data')
    parser.add_argument('--save_dir', type=str, default='./demo_output', help='output folder for saved images')
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg


def draw_3d_box(ax, x, y, z, dx, dy, dz, heading, color='r'):
    """ 绘制 3D 立方框 """
    # 盒子八个顶点（局部坐标）
    corners = np.array([
        [dx/2, dy/2, -dz/2],
        [dx/2, -dy/2, -dz/2],
        [-dx/2, -dy/2, -dz/2],
        [-dx/2, dy/2, -dz/2],
        [dx/2, dy/2, dz/2],
        [dx/2, -dy/2, dz/2],
        [-dx/2, -dy/2, dz/2],
        [-dx/2, dy/2, dz/2]
    ])

    # 旋转 + 平移
    R = np.array([[np.cos(heading), -np.sin(heading), 0],
                  [np.sin(heading), np.cos(heading), 0],
                  [0, 0, 1]])
    corners = corners @ R.T + np.array([x, y, z])

    # 立方体边的连接索引
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]
    for e in edges:
        ax.plot(*zip(corners[e[0]], corners[e[1]]), color=color)


        
# === 无显示可视化函数 ===
def save_pointcloud_with_boxes(points, boxes, save_path):
    """
    使用 Matplotlib 绘制点云和 3D 检测框，并保存图片 (服务器安全版本)
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制点云
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=0.3, c='gray')

    # 绘制预测框
    for box in boxes:
        x, y, z, dx, dy, dz, heading = box
        draw_3d_box(ax, x, y, z, dx, dy, dz, heading, color='r')

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Predicted 3D Bounding Boxes')

    # 统一比例
    max_range = np.array([points[:, 0].max() - points[:, 0].min(),
                          points[:, 1].max() - points[:, 1].min(),
                          points[:, 2].max() - points[:, 2].min()]).max() / 2.0
    mid_x = (points[:, 0].max() + points[:, 0].min()) * 0.5
    mid_y = (points[:, 1].max() + points[:, 1].min()) * 0.5
    mid_z = (points[:, 2].max() + points[:, 2].min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"✅ Saved visualization to {save_path}")

# === 定义数据读取类 ===
class DemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=False, root_path=None, ext='.bin'):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=common_utils.create_logger())
        self.root_path = root_path
        self.ext = ext
        self.sample_file_list = self.get_all_sample_files(root_path, ext)

    def get_all_sample_files(self, root_path, ext):
        root_path = Path(root_path)
        if root_path.is_dir():
            return sorted(list(root_path.glob(f'*{ext}')))
        elif root_path.is_file():
            return [root_path]
        else:
            raise FileNotFoundError(f"{root_path} not found")

    def __len__(self):
        return len(self.sample_file_list)

    def __getitem__(self, index):
        file_path = self.sample_file_list[index]
        if self.ext == '.bin':
            points = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(file_path)
        else:
            raise ValueError(f"Unsupported file extension: {self.ext}")

        input_dict = {'points': points, 'frame_id': index}
        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict

# === 主函数 ===
def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('----------------- Demo Started -------------------------')

    demo_dataset = DemoDataset(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, root_path=args.data_path, ext=args.ext)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    os.makedirs(args.save_dir, exist_ok=True)

    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Visualizing sample index: {idx + 1}/{len(demo_dataset)}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, _ = model.forward(data_dict)

            # 获取点云和预测结果
            points = data_dict['points'][:, 1:].cpu().numpy()
            boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()

            save_path = os.path.join(args.save_dir, f'demo_{idx:04d}.png')
            save_pointcloud_with_boxes(points, boxes, save_path)

    logger.info('----------------- Demo Finished -------------------------')

if __name__ == '__main__':
    main()
