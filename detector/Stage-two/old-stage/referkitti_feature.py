# extract_features_from_pointpainting.py
"""
提取步骤：
- 加载 PointPainting model (cfg + ckpt)
- 遍历 Refer-KITTI 的样本列表（samples），每帧用 DemoDataset 构建 data_dict
- model.forward -> pred_dicts, data_dict
- 保存 per-frame:
    - global_feat: data_dict['spatial_features_2d'] -> (C, H, W) numpy
    - pred_boxes_lidar: (N,7)
    - pred_scores: (N,)
    - pred_labels: (N,)
    - pred_bboxes_2d: (N,4) (通过投影得到)
    - pooled_feat: (N, D) if available else None
    - image_path, frame_id
- 最终保存为 proposal_feats.pkl (dict frame_id -> dict)
"""

import os
import pickle
from pathlib import Path
import numpy as np
import torch


import tqdm

# --------- repo-specific imports (PointPainting / OpenPCDet) ----------
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network, load_data_to_gpu

from demodataset import DemoDataset


from pcdet.utils import common_utils

# Optional: try import helper pooling function if repo provides
try:
    # some forks provide this helper
    from pcdet.models.roi_heads import extract_proposal_features_from_cfg
except Exception:
    extract_proposal_features_from_cfg = None

# ---------- User config: 修改为你的路径 ----------
CFG_FILE = "tools/cfgs/kitti_models/pointpillar_painted.yaml"
CKPT = "output/kitti_models/pointpillar_painted/default/ckpt/checkpoint_epoch_80.pth"
# 这里假设你已经有 refer samples list (list of dicts with keys 'img_path','pc_path' or 'frame_id')
REFER_SAMPLES_PT = "data/refer-kitti/referkitti_train_samples_relpath.pt"   # 或者 val samples
IMAGE_ROOT = "data/refer-kitti/training/image_2"
CALIB_ROOT = "data/refer-kitti/training/calib"   # 用于投影 3D->2D
OUT_PKL = "proposal_feats_temp.pkl"
MAX_PROPOSALS = 200    # 每帧最多保留多少proposal（节省空间）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# -------------------------------------------------------------------

# ------ helper: read calib (compatible with your dataset code) ------
def parse_calib_file(calib_path):
    data = {}
    with open(calib_path, 'r') as f:
        for line in f:
            if not line.strip():
                continue
            key, *vals = line.strip().split()
            key = key.rstrip(':')
            vals = list(map(float, vals))
            if key in ['P0','P1','P2','P3']:
                data[key] = np.array(vals).reshape(3,4)
            elif key == 'R_rect':
                data[key] = np.array(vals).reshape(3,3)
            elif key in ['Tr_velo_cam','Tr_velo_to_cam','Tr_velo_to_cam:']:
                # some variants call it Tr_velo_to_cam or Tr_velo_cam
                data['Tr_velo_to_cam'] = np.array(vals).reshape(3,4)
    # make 4x4 transforms
    if 'Tr_velo_to_cam' in data:
        Tr = data['Tr_velo_to_cam']
        Tr_4x4 = np.eye(4)
        Tr_4x4[:3,:4] = Tr
        data['Tr_velo_to_cam_4x4'] = Tr_4x4
    if 'P2' in data:
        data['P2'] = data['P2']  # (3,4)
    return data

def box3d_to_corners(box):
    # box in lidar: [x, y, z, dx, dy, dz, heading] (x,y center)
    x,y,z,dx,dy,dz,ry = box
    # corners in box coordinate (following convention: x forward, y left, z up?) Adapt if needed
    # create 8 corners centered at origin
    # using typical OpenPCDet ordering
    x_corners = dx / 2 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
    y_corners = dy / 2 * np.array([1, -1, -1, 1, 1, -1, -1, 1])
    z_corners = dz / 2 * np.array([-1, -1, -1, -1, 1, 1, 1, 1])
    corners = np.vstack([x_corners, y_corners, z_corners])  # (3,8)
    # rotation about z
    R = np.array([[np.cos(ry), -np.sin(ry), 0],
                  [np.sin(ry),  np.cos(ry), 0],
                  [0, 0, 1]])
    corners = R @ corners
    corners = corners + np.array([[x],[y],[z]])
    return corners.T  # (8,3)

def project_to_image(corners, Tr_4x4, P2):
    # corners: (8,3)
    pts4 = np.hstack([corners, np.ones((corners.shape[0],1))])  # (8,4)
    cam_pts = (Tr_4x4 @ pts4.T).T  # (8,4)
    # handle P2 (3x4)
    img_pts = (P2 @ cam_pts.T).T  # (8,3)
    img_xy = img_pts[:,:2] / img_pts[:,2:3]
    return img_xy  # (8,2)

# ----------------- load detector ------------------------------------
print("Loading config and detector ...")
cfg_from_yaml_file(CFG_FILE, cfg)
detector_dataset_dummy = DemoDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, root_path=Path("detector"), ext=None)
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=detector_dataset_dummy)
logger = common_utils.create_logger()
model.load_params_from_file(filename=CKPT, to_cpu=False, logger=logger)
model.to(DEVICE).eval()
print("Loaded model.")

# load refer samples array (user-provided)
if not os.path.exists(REFER_SAMPLES_PT):
    raise FileNotFoundError("请提供 refer samples 文件 (torch.save 的 list/dict)，路径: " + REFER_SAMPLES_PT)

import torch as _torch
samples = _torch.load(REFER_SAMPLES_PT)  # 你的 samples 格式参考你上传的代码
print("Loaded %d samples" % len(samples))

# iterate and extract features
out_dict = {}

samples=samples[0:10]
    
for s in tqdm.tqdm(samples):
    # # s should contain 'img_path' and optionally 'pc_path' or you can get frame_id from image filename
    # img_path = s.get("img_path") or s.get("image_path")
    # if img_path is not None:
    #     img_path = img_path.replace("\\", "/")  # 替换反斜杠

    # if img_path is None:
    #     # fallback: if you have frame id
    #     frame_id = s.get("frame_id")
    #     if frame_id is None:
    #         print("sample missing img_path/frame_id, skipping")
    #         continue
    #     img_path = os.path.join(IMAGE_ROOT, f"{frame_id}.png")
    # frame_id = Path(img_path).stem

    # # decide lidar file for this frame: prefer painted .npy if you have them
    # # typical painted path: data/kitti/training/painted/000123.npy  (按你仓库约定调整)
    # painted_path = os.path.join("data/refer-kitti/training/painted", frame_id + ".npy")
    # if os.path.exists(painted_path):
    #     lidar_root = painted_path
    #     ext = ".npy"
    # else:
    #     # fallback to original lidar bin contained in sample (pc_path)
    #     lidar_root = s.get("pc_path") or s.get("velodyne_path")
    #     if lidar_root is not None:
    #         lidar_root = lidar_root.replace("\\", "/")  # 替换反斜杠
    #     if lidar_root is None or not os.path.exists(lidar_root):
    #         print(f"[WARN] missing lidar for frame {frame_id}, skipping")
    #         continue
    #     ext = Path(lidar_root).suffix
    img_path = s["img_path"].replace("\\", "/")
    pc_path = s["pc_path"].replace("\\", "/")  # 原始 velodyne bin
    seq_id  = Path(pc_path).parent.name        # 例如 "0002"
    frame_id = Path(pc_path).stem              # 例如 "000154"

    # 先尝试加载 painted 点云 (推荐，因为模型需要7维输入)
    painted_path = os.path.join("data/refer-kitti/KITTI/training/painted_lidar", seq_id, frame_id + ".npy")
    if os.path.exists(painted_path):
        lidar_root = painted_path
        ext = ".npy"
    else:
        # fallback 到原始 bin (只能在非paint模型下用)
        lidar_root = pc_path
        ext = ".bin"


    # build DemoDataset for single sample (repo DemoDataset supports single file path)
    demo_ds = DemoDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, training=False,root_path=Path(lidar_root), ext=ext)
    data_dict = demo_ds[0]
    if data_dict is None:   # 跳过缺失/错误的文件
        continue
    data_dict = demo_ds.collate_batch([data_dict])
    load_data_to_gpu(data_dict)

    # forward
    with torch.no_grad():
        pred_dicts, recall_dicts = model.forward(data_dict)

    # extract global BEV feature (B=1)
    if 'spatial_features_2d' in data_dict:
        global_feat = data_dict['spatial_features_2d'].detach().cpu().numpy()[0]  # (C,H,W)
    else:
        global_feat = None

    # extract proposals
    pred = pred_dicts[0]
    # try common keys: pred_boxes (lidar), pred_scores/pred_labels
    pred_boxes_lidar = pred.get('pred_boxes', None)
    pred_scores = pred.get('pred_scores', pred.get('pred_scores', None))
    pred_labels = pred.get('pred_labels', pred.get('pred_labels', pred.get('pred_labels', None)))

    # convert to numpy safely
    if pred_boxes_lidar is not None:
        pred_boxes_lidar = pred_boxes_lidar.detach().cpu().numpy()
    else:
        pred_boxes_lidar = np.zeros((0,7), dtype=np.float32)
    if pred_scores is not None:
        pred_scores = pred_scores.detach().cpu().numpy()
    else:
        pred_scores = np.zeros((pred_boxes_lidar.shape[0],), dtype=np.float32)
    if pred_labels is not None:
        try:
            pred_labels = pred_labels.detach().cpu().numpy()
        except:
            pred_labels = np.array(pred_labels)
    else:
        pred_labels = np.zeros((pred_boxes_lidar.shape[0],), dtype=np.int32)

    # limit proposals
    N = pred_boxes_lidar.shape[0]
    if N > MAX_PROPOSALS:
        keep = np.argsort(-pred_scores)[:MAX_PROPOSALS]
        pred_boxes_lidar = pred_boxes_lidar[keep]
        pred_scores = pred_scores[keep]
        pred_labels = pred_labels[keep]
        N = pred_boxes_lidar.shape[0]

    # compute 2D bboxes by projecting 3D corners to image (need calib)
    calib_file = os.path.join(CALIB_ROOT, seq_id + ".txt")
    if os.path.exists(calib_file):
        calib = parse_calib_file(calib_file)
        P2 = calib.get('P2', None)  # (3,4)
        Tr4 = calib.get('Tr_velo_to_cam_4x4', None)
        pred_bboxes_2d = []
        for i in range(pred_boxes_lidar.shape[0]):
            corners = box3d_to_corners(pred_boxes_lidar[i])
            if P2 is None or Tr4 is None:
                pred_bboxes_2d.append([0,0,0,0])
                continue
            pts_img = project_to_image(corners, Tr4, P2)  # (8,2)
            xmin = float(np.min(pts_img[:,0])); ymin=float(np.min(pts_img[:,1]))
            xmax = float(np.max(pts_img[:,0])); ymax=float(np.max(pts_img[:,1]))
            pred_bboxes_2d.append([xmin,ymin,xmax,ymax])
        pred_bboxes_2d = np.array(pred_bboxes_2d, dtype=np.float32)
    else:
        pred_bboxes_2d = np.zeros((N,4), dtype=np.float32)

    # try to extract pooled features (BEV pooling) if helper exists
    pooled_feat = None
    if extract_proposal_features_from_cfg is not None:
        try:
            # function signature may vary between forks; try common patterns
            pooled = extract_proposal_features_from_cfg(global_feat[np.newaxis,...], pred_boxes_lidar, cfg, out_size=(1,1))
            # result expected shape (N, D) or (1, N, D)
            if isinstance(pooled, np.ndarray):
                pooled_feat = pooled
            else:
                pooled_feat = np.array(pooled)
        except Exception as e:
            print("extract_proposal_features_from_cfg failed:", e)
            pooled_feat = None

    # # assemble per-frame dict
    # out_dict[frame_id] = {
    #     "frame_id": frame_id,
    #     "image_path": img_path,
    #     "lidar_path": str(lidar_root),
    #     "global_feat": None if global_feat is None else global_feat.astype(np.float32),
    #     "pred_boxes_lidar": pred_boxes_lidar.astype(np.float32),
    #     "pred_scores": pred_scores.astype(np.float32),
    #     "pred_labels": pred_labels.astype(np.int32),
    #     "pred_bboxes_2d": pred_bboxes_2d.astype(np.float32),
    #     "pooled_feat": None if pooled_feat is None else np.asarray(pooled_feat).astype(np.float32)
    # }

    # 保存这一帧的信息
    out_dict[f"{seq_id}_{frame_id}"] = {
        "image_path": img_path,
        "lidar_path": lidar_root,
        "sentence": s["sentence"],       # refer-kitti 文本
        "gt_bbox_2d": np.array(s["bbox"], dtype=np.float32),  # refer-kitti 2D框
        "global_feat": np.zeros((0,), dtype=np.float32) if global_feat is None else global_feat.astype(np.float32),
        "pred_boxes_lidar": pred_boxes_lidar.astype(np.float32),
        "pred_scores": pred_scores.astype(np.float32),
        "pred_labels": pred_labels.astype(np.int32),
        "pred_bboxes_2d": pred_bboxes_2d.astype(np.float32),
        "pooled_feat": None if pooled_feat is None else np.asarray(pooled_feat).astype(np.float32)
    }





# save
print(f"saving {len(out_dict)} frames to {OUT_PKL} ...")
with open(OUT_PKL, "wb") as f:
    pickle.dump(out_dict, f)
print("done.")
