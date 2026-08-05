import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def prepare_refer_kitti_data(
    kitti_root: str,
    refer_annotations: str,
    output_file: str,
    split: str = 'train'
):
    """
    准备refer-kitti训练数据
    
    Args:
        kitti_root: KITTI数据集根目录
        refer_annotations: refer标注文件路径
        output_file: 输出JSON文件路径
        split: 数据分割 ('train', 'val', 'test')
    """
    
    # 示例数据格式，您需要根据实际的refer-kitti数据集格式进行调整
    training_data = []
    
    # 假设refer标注文件格式类似：
    """
    {
        "000019": {
            "text_descriptions": [
                "the white car on the left",
                "the car parked behind the white vehicle"
            ],
            "target_boxes": [
                [x, y, z, dx, dy, dz, heading],
                [x, y, z, dx, dy, dz, heading]
            ]
        },
        ...
    }
    """
    
    with open(refer_annotations, 'r') as f:
        annotations = json.load(f)
    
    kitti_path = Path(kitti_root)
    painted_lidar_dir = kitti_path / 'training' / 'painted_lidar'
    
    for frame_id, frame_data in annotations.items():
        # 检查点云文件是否存在
        point_cloud_file = painted_lidar_dir / f"{frame_id}.npy"
        if not point_cloud_file.exists():
            logger.warning(f"Point cloud file not found: {point_cloud_file}")
            continue
        
        # 处理每个文本描述和对应的目标框
        text_descriptions = frame_data['text_descriptions']
        target_boxes = frame_data['target_boxes']
        
        for text, target_box in zip(text_descriptions, target_boxes):
            training_sample = {
                'frame_id': frame_id,
                'point_cloud_path': str(point_cloud_file),
                'text_description': text,
                'target_box': target_box
            }
            training_data.append(training_sample)
    
    # 保存训练数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Prepared {len(training_data)} training samples")
    logger.info(f"Data saved to: {output_file}")


def create_synthetic_refer_data(
    kitti_root: str,
    output_file: str,
    num_samples: int = 100
):
    """
    创建合成的refer数据用于测试
    （实际使用时应该使用真实的refer-kitti标注数据）
    """
    
    synthetic_data = []
    kitti_path = Path(kitti_root)
    painted_lidar_dir = kitti_path / 'training' / 'painted_lidar'
    
    # 获取所有可用的点云文件
    point_cloud_files = list(painted_lidar_dir.glob("*.npy"))
    
    # 示例文本模板
    text_templates = [
        "the white car on the left",
        "the red vehicle in the center",
        "the car parked behind",
        "the vehicle on the right side",
        "the small car in front",
        "the truck on the left",
        "the sedan in the middle",
        "the SUV on the right",
        "the car closest to camera",
        "the furthest vehicle"
    ]
    
    for i in range(min(num_samples, len(point_cloud_files))):
        pc_file = point_cloud_files[i]
        frame_id = pc_file.stem
        
        # 生成随机的目标框（这里只是示例，实际应该使用真实标注）
        target_box = [
            np.random.uniform(0, 50),      # x
            np.random.uniform(-25, 25),    # y
            np.random.uniform(-3, 1),      # z
            np.random.uniform(1.5, 5),     # dx
            np.random.uniform(1.5, 2.5),   # dy
            np.random.uniform(1.2, 2),     # dz
            np.random.uniform(-np.pi, np.pi)  # heading
        ]
        
        text_desc = np.random.choice(text_templates)
        
        sample = {
            'frame_id': frame_id,
            'point_cloud_path': str(pc_file),
            'text_description': text_desc,
            'target_box': target_box
        }
        
        synthetic_data.append(sample)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(synthetic_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Created {len(synthetic_data)} synthetic samples")
    logger.info(f"Data saved to: {output_file}")


def split_data(
    input_file: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1
):
    """
    分割数据为训练集、验证集和测试集
    """
    
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    np.random.shuffle(data)
    total_samples = len(data)
    
    train_end = int(total_samples * train_ratio)
    val_end = int(total_samples * (train_ratio + val_ratio))
    
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    # 保存分割后的数据
    base_path = Path(input_file).parent
    
    with open(base_path / 'train_data.json', 'w', encoding='utf-8') as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    
    with open(base_path / 'val_data.json', 'w', encoding='utf-8') as f:
        json.dump(val_data, f, indent=2, ensure_ascii=False)
    
    with open(base_path / 'test_data.json', 'w', encoding='utf-8') as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Data split completed:")
    logger.info(f"  Train: {len(train_data)} samples")
    logger.info(f"  Val: {len(val_data)} samples")
    logger.info(f"  Test: {len(test_data)} samples")


if __name__ == "__main__":
    # 示例使用
    kitti_root = "/path/to/your/kitti/dataset"
    
    # 如果您有真实的refer-kitti标注文件
    # prepare_refer_kitti_data(
    #     kitti_root=kitti_root,
    #     refer_annotations="path/to/refer_annotations.json",
    #     output_file="refer_data.json"
    # )
    
    # 或者创建合成数据进行测试
    create_synthetic_refer_data(
        kitti_root=kitti_root,
        output_file="synthetic_refer_data.json",
        num_samples=200
    )
    
    # 分割数据
    split_data("synthetic_refer_data.json")