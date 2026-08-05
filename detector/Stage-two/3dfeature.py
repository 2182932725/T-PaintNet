import torch
from pathlib import Path
from det3d.models import build_detector
from det3d.torchie.trainer import load_checkpoint
from pcdet.datasets import build_dataloader, build_dataset
from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils
from tools.train_utils.optimization import build_optimizer, build_scheduler
from tools.train_utils.train_utils import train_model
from det3d.torchie.config import Config
import numpy as np

# ==============================
# 1. 加载配置和模型
# ==============================
cfg_file = "../output/kitti_models/pointpillar_painted/default/pointpillar_painted.yaml"
ckpt_file = "../output/kitti_models/pointpillar_painted/default/ckpt/checkpoint_epoch_80.pth"

cfg = Config.fromfile(cfg_file)
model = build_detector(cfg.model, train_cfg=None, test_cfg=cfg.test_cfg)
checkpoint = load_checkpoint(model, ckpt_file, map_location="cpu")
model.eval()

# ==============================
# 2. 构建数据加载器（KITTI点云）
# ==============================
dataset = build_dataset(cfg.data.test)
data_loader = build_dataloader(dataset, batch_size=1, workers_per_gpu=1, dist=False, shuffle=False)

# ==============================
# 3. 提取点云特征
# ==============================
save_dir = Path("./features")
save_dir.mkdir(exist_ok=True)

with torch.no_grad():
    for i, data_batch in enumerate(data_loader):
        # 将batch数据送入GPU（如果有）
        data_batch = example_convert_to_torch(data_batch, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

        # 仅执行到 backbone（不经过检测头）
        voxel_features, coords, num_points = model.reader(data_batch["voxels"], data_batch["num_points"])
        voxel_features = model.backbone(voxel_features, coords, data_batch["batch_size"])

        # backbone输出的特征
        feat = voxel_features.detach().cpu().numpy()
        np.save(save_dir / f"feat_{i:06d}.npy", feat)
        print(f"[{i}] saved feature shape:", feat.shape)

        if i > 20:  # 只提取前20帧测试
            break
