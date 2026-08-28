"""v8 (方向一+方向二) 小规模 smoke test:
加载 config -> 构建 dataset/dataloader/model -> 取 1 个 batch 跑 forward+backward,
验证 DensityAwareGate(VFE) 与 density-aided anchor assigner 代码路径无报错。

用法: python smoke_v8.py [config_path]   (默认 v8; 可传 v7 验证向后兼容)
"""
import sys, os
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
# 与 train.py 一致：_BASE_CONFIG_ 的相对路径以 tools/ 为基准
os.chdir(os.path.join(BASE, 'tools'))

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu

CFG = 'cfgs/kitti_models/pointpillar_painted_v8.yaml'


def main():
    if len(sys.argv) > 1:
        CFG = sys.argv[1]
    cfg_from_yaml_file(CFG, cfg)
    cfg.TAG = os.path.basename(CFG).replace('.yaml', '')
    cfg.EXP_GROUP_PATH = 'cfgs/kitti_models'

    dataset, dataloader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=2,
        dist=False,
        workers=2,
        logger=None,
        training=True,
    )
    print(f"[smoke] dataset ready, grid_size={dataset.grid_size}, "
          f"point_cloud_range={dataset.point_cloud_range}, voxel_size={dataset.voxel_size}")

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model = model.cuda()
    model.train()

    # 检查方向一模块是否构建
    if getattr(model, 'vfe', None) is not None:
        print(f"[smoke] VFE type={type(model.vfe).__name__}, density_gate={model.vfe.density_gate}")

    batch = next(iter(dataloader))
    print(f"[smoke] batch keys: {list(batch.keys())}")
    load_data_to_gpu(batch)

    ret_dict, tb_dict, disp_dict = model(batch)
    loss = ret_dict['loss'].mean()
    print(f"[smoke] forward+loss OK, loss={loss.item():.4f}")

    loss.backward()
    print("[smoke] backward OK")

    # 方向二诊断：密度辅助挖到的正样本数 (>0 说明确实在起作用)
    assigner = getattr(model, 'dense_head', None).target_assigner if hasattr(model, 'dense_head') else None
    if assigner is not None:
        print(f"[smoke] density-aided positives added this batch: {assigner.density_aided_positives}")
        assert assigner.density_aided_positives > 0, \
            "方向二未生效: 密度辅助没有挖到任何额外正样本, 请检查 density_map 构建/坐标映射!"
    print("[smoke] SMOKE TEST PASSED")


if __name__ == '__main__':
    main()
