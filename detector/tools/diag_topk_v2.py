import sys
import torch
import numpy as np

sys.path.insert(0, '.')
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

CFG_FILE = 'cfgs/kitti_models/pointpillar_painted_topk_v2.yaml'
CKPT = '/data/data_ext2/cyw/bevfusion/pointpainting/PointPainting-main/detector/output/kitti_models/pointpillar_painted_topk_v2/default/ckpt/checkpoint_epoch_40.pth'
CLASS_NAMES = ['Car', 'Pedestrian', 'Cyclist']  # cls id 1/2/3
NUM_BATCHES = 20

cfg_from_yaml_file(CFG_FILE, cfg)
logger = common_utils.create_logger()

test_set, test_loader, _ = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=2,
    dist=False, workers=2, logger=logger, training=False
)
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
model.load_params_from_file(filename=CKPT, logger=logger, to_cpu=False)
model.cuda()
model.eval()

fusion = model.mm_fusion
captured = {}


def pre_hook(module, args):
    batch_dict = args[0]
    captured['bev_shape'] = batch_dict['spatial_features_2d'].shape
    captured['gt_boxes'] = batch_dict.get('gt_boxes', None)
    captured['num_orig_gt'] = batch_dict.get('num_orig_gt', None)
    captured['has_text'] = batch_dict.get('text_sentence_features', None) is not None


def fg_head_hook(module, inp, out):
    captured['fg_logits'] = out.detach()  # (B, 1, Hs, Ws)


h1 = fusion.register_forward_pre_hook(pre_hook)
h2 = fusion.fg_head.register_forward_hook(fg_head_hook)

pcr = cfg.DATA_CONFIG.POINT_CLOUD_RANGE
K = fusion.topk

stats = {c: {'gt_cells': 0, 'hit_cells': 0} for c in CLASS_NAMES}
topk_class_count = {c: 0 for c in CLASS_NAMES}
topk_bg_count = 0
topk_total = 0
n_batches = 0

with torch.no_grad():
    for i, batch_dict in enumerate(test_loader):
        if i >= NUM_BATCHES:
            break
        load_data_to_gpu(batch_dict)
        captured.clear()
        model(batch_dict)

        if not captured.get('has_text', False):
            print('no text features, skip')
            continue
        gt_boxes = captured.get('gt_boxes', None)
        fg_logits = captured.get('fg_logits', None)
        if gt_boxes is None or fg_logits is None:
            print(f'batch {i}: missing gt_boxes or fg_logits, keys captured={list(captured.keys())}')
            continue

        B, _, Hs, Ws = fg_logits.shape
        fg_flat = fg_logits.squeeze(1).flatten(1)  # (B, Hs*Ws)
        k = min(K, Hs * Ws)
        topk_idx = fg_flat.topk(k, dim=1).indices  # (B, K)

        for b in range(B):
            cls_col = gt_boxes[b, :, -1]
            valid = cls_col > 0
            gts = gt_boxes[b, valid]
            tk = set(topk_idx[b].tolist())
            topk_total += len(tk)

            # build per-cell class id map: for overlapping boxes, priority Car>Ped>Cyc arbitrary; use separate masks
            cell_class = torch.zeros(Hs * Ws, dtype=torch.long, device=fg_logits.device)  # 0=bg
            for cid, cname in enumerate(CLASS_NAMES, start=1):
                mask_boxes = gts[gts[:, -1] == cid]
                if mask_boxes.shape[0] == 0:
                    continue
                fg_mask = fusion._build_fg_target(
                    mask_boxes[None], Hs, Ws, pcr
                )[0][0].flatten()  # _build_fg_target 现在返回 (fg_target, fg_weight); 取 fg_target 的 batch0
                gt_cell_idx = torch.nonzero(fg_mask > 0, as_tuple=False).flatten()
                stats[cname]['gt_cells'] += gt_cell_idx.numel()
                hit = sum(1 for idx in gt_cell_idx.tolist() if idx in tk)
                stats[cname]['hit_cells'] += hit
                cell_class[gt_cell_idx] = cid  # later class overwrites overlap; fine for stats

            for idx in tk:
                cid = cell_class[idx].item()
                if cid == 0:
                    topk_bg_count += 1
                else:
                    topk_class_count[CLASS_NAMES[cid - 1]] += 1
        n_batches += 1

h1.remove()
h2.remove()

print(f'\n=== 诊断结果 (n_batches={n_batches}, K={K}, Hs*Ws per frame varies) ===')
for cname in CLASS_NAMES:
    gt_c = stats[cname]['gt_cells']
    hit_c = stats[cname]['hit_cells']
    recall = hit_c / gt_c * 100 if gt_c > 0 else float('nan')
    print(f'{cname:12s}: GT_cells={gt_c:6d}  hit={hit_c:6d}  recall={recall:.2f}%')

print(f'\nTop-K 组成: total_topk_slots={topk_total}')
for cname in CLASS_NAMES:
    frac = topk_class_count[cname] / topk_total * 100 if topk_total > 0 else 0
    print(f'  {cname:12s}: {topk_class_count[cname]:6d} ({frac:.2f}%)')
frac_bg = topk_bg_count / topk_total * 100 if topk_total > 0 else 0
print(f'  {"Background":12s}: {topk_bg_count:6d} ({frac_bg:.2f}%)')
