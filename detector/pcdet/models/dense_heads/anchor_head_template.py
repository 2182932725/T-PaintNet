import numpy as np
import torch
import torch.nn as nn

from ...utils import box_coder_utils, common_utils, loss_utils
from .target_assigner.anchor_generator import AnchorGenerator
from .target_assigner.atss_target_assigner import ATSSTargetAssigner
from .target_assigner.axis_aligned_target_assigner import AxisAlignedTargetAssigner


class AnchorHeadTemplate(nn.Module):
    def __init__(self, model_cfg, num_class, class_names, grid_size, point_cloud_range, predict_boxes_when_training):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_class = num_class
        self.class_names = class_names
        self.predict_boxes_when_training = predict_boxes_when_training
        self.use_multihead = self.model_cfg.get('USE_MULTIHEAD', False)
        self.grid_size = grid_size  # [nx, ny, nz], 原始 voxel 网格分辨率

        anchor_target_cfg = self.model_cfg.TARGET_ASSIGNER_CONFIG
        self.box_coder = getattr(box_coder_utils, anchor_target_cfg.BOX_CODER)(
            num_dir_bins=anchor_target_cfg.get('NUM_DIR_BINS', 6),
            **anchor_target_cfg.get('BOX_CODER_CONFIG', {})
        )

        anchor_generator_cfg = self.model_cfg.ANCHOR_GENERATOR_CONFIG
        anchors, self.num_anchors_per_location = self.generate_anchors(
            anchor_generator_cfg, grid_size=grid_size, point_cloud_range=point_cloud_range,
            anchor_ndim=self.box_coder.code_size
        )
        self.anchors = [x.cuda() for x in anchors]
        self.target_assigner = self.get_target_assigner(anchor_target_cfg)

        self.forward_ret_dict = {}
        self.build_losses(self.model_cfg.LOSS_CONFIG)

        # === 方案一：困难样本加权配置 ===
        loss_cfg = self.model_cfg.LOSS_CONFIG
        self.class_reweight = loss_cfg.get('CLASS_REWEIGHT', None)  # list,按 CLASS_NAMES 顺序
        self.small_object_boost = float(loss_cfg.get('SMALL_OBJECT_BOOST', 1.0))
        self.small_object_area_thresh = float(loss_cfg.get('SMALL_OBJECT_AREA_THRESH', 2.0))
        self.neg_weight = float(loss_cfg.get('NEG_WEIGHT', 1.0))
        if self.class_reweight is not None:
            assert len(self.class_reweight) == self.num_class, \
                f"CLASS_REWEIGHT 长度 {len(self.class_reweight)} 与 num_class {self.num_class} 不匹配"
        self._use_hard_sample_reweight = (
            self.class_reweight is not None
            or self.small_object_boost != 1.0
            or self.neg_weight != 1.0
        )

    @staticmethod
    def generate_anchors(anchor_generator_cfg, grid_size, point_cloud_range, anchor_ndim=7):
        anchor_generator = AnchorGenerator(
            anchor_range=point_cloud_range,
            anchor_generator_config=anchor_generator_cfg
        )
        feature_map_size = [grid_size[:2] // config['feature_map_stride'] for config in anchor_generator_cfg]
        anchors_list, num_anchors_per_location_list = anchor_generator.generate_anchors(feature_map_size)

        if anchor_ndim != 7:
            for idx, anchors in enumerate(anchors_list):
                pad_zeros = anchors.new_zeros([*anchors.shape[0:-1], anchor_ndim - 7])
                new_anchors = torch.cat((anchors, pad_zeros), dim=-1)
                anchors_list[idx] = new_anchors

        return anchors_list, num_anchors_per_location_list

    def get_target_assigner(self, anchor_target_cfg):
        if anchor_target_cfg.NAME == 'ATSS':
            target_assigner = ATSSTargetAssigner(
                topk=anchor_target_cfg.TOPK,
                box_coder=self.box_coder,
                use_multihead=self.use_multihead,
                match_height=anchor_target_cfg.MATCH_HEIGHT
            )
        elif anchor_target_cfg.NAME == 'AxisAlignedTargetAssigner':
            target_assigner = AxisAlignedTargetAssigner(
                model_cfg=self.model_cfg,
                class_names=self.class_names,
                box_coder=self.box_coder,
                match_height=anchor_target_cfg.MATCH_HEIGHT
            )
        else:
            raise NotImplementedError
        return target_assigner

    def build_losses(self, losses_cfg):
        # v10 方向: 尺度感知 Focal Loss (优先级最高)
        # v7 方向: Class-adaptive Focal Loss
        # 否则回退到原 SigmoidFocalClassificationLoss (标量 alpha)
        scale_cfg = losses_cfg.get('SCALE_AWARE_FOCAL', None)
        if scale_cfg is not None and scale_cfg.get('ENABLED', False):
            self.add_module(
                'cls_loss_func',
                loss_utils.ScaleAwareSigmoidFocalLoss(
                    alpha_base=list(scale_cfg.get('ALPHA_BASE', [0.25, 0.5, 0.5])),
                    gamma_base=float(scale_cfg.get('GAMMA_BASE', 2.0)),
                    anchor_sizes=scale_cfg.get('ANCHOR_SIZES', None),
                    scale_power=float(scale_cfg.get('SCALE_POWER', 0.5)),
                    gamma_clip=tuple(scale_cfg.get('GAMMA_CLIP', [1.0, 4.0])),
                )
            )
            print(f"[AnchorHead] ScaleAwareSigmoidFocalLoss enabled, "
                  f"scale={list(self.cls_loss_func.scale_per_class.cpu().numpy())}, "
                  f"alpha={list(self.cls_loss_func.alpha_per_class.cpu().numpy())}, "
                  f"gamma={list(self.cls_loss_func.gamma_per_class.cpu().numpy())}")
        else:
            focal_alpha = losses_cfg.get('FOCAL_ALPHA', 0.25)
            focal_gamma = losses_cfg.get('FOCAL_GAMMA', 2.0)
            if isinstance(focal_alpha, (list, tuple)):
                gamma_list = focal_gamma if isinstance(focal_gamma, (list, tuple)) else None
                gamma_default = focal_gamma if isinstance(focal_gamma, (int, float)) else 2.0
                self.add_module(
                    'cls_loss_func',
                    loss_utils.ClassAdaptiveSigmoidFocalLoss(
                        alpha_list=list(focal_alpha),
                        gamma_list=gamma_list,
                        gamma_default=float(gamma_default),
                    )
                )
            else:
                self.add_module(
                    'cls_loss_func',
                    loss_utils.SigmoidFocalClassificationLoss(
                        alpha=float(focal_alpha), gamma=float(focal_gamma)
                    )
                )
        reg_loss_name = 'WeightedSmoothL1Loss' if losses_cfg.get('REG_LOSS_TYPE', None) is None \
            else losses_cfg.REG_LOSS_TYPE
        self.add_module(
            'reg_loss_func',
            getattr(loss_utils, reg_loss_name)(code_weights=losses_cfg.LOSS_WEIGHTS['code_weights'])
        )
        self.add_module(
            'dir_loss_func',
            loss_utils.WeightedCrossEntropyLoss()
        )

    def assign_targets(self, gt_boxes, density_map=None):
        """
        Args:
            gt_boxes: (B, M, 8)
            density_map: (B, ny, nx) float, 每个原始 voxel 网格位置的点数 (可选, 方向二用)
        Returns:
        """
        if density_map is not None and self.target_assigner.density_enabled:
            # 把 density_map 映射到每个类别 anchor 上, 得到 per-anchor 密度 list
            anchor_density_list = self._build_anchor_density(density_map)
        else:
            anchor_density_list = None
        targets_dict = self.target_assigner.assign_targets(
            self.anchors, gt_boxes, anchor_density_list=anchor_density_list
        )
        return targets_dict

    def _build_anchor_density(self, density_map):
        """把 (B, ny, nx) 密度图映射到每个 anchor 的原始 grid 位置, 返回 per-anchor 密度 list.

        Args:
            density_map: (B, ny, nx) float
        Returns:
            list of [num_anchors] per 类别 (展平, 与 assign_targets_single 的 anchors 对齐)
        """
        B = density_map.shape[0]
        pc = self.target_assigner.point_cloud_range
        voxel_x = (pc[3] - pc[0]) / self.grid_size[0]
        voxel_y = (pc[4] - pc[1]) / self.grid_size[1]
        anchor_density_list = []
        for anchors in self.anchors:
            # anchors: [Z, Y, X, num_size, num_rot, 7]
            anchor_x = anchors[..., 0].reshape(-1)   # [num_anchors]
            anchor_y = anchors[..., 1].reshape(-1)
            gx = torch.clamp(((anchor_x - pc[0]) / voxel_x).long(), 0, self.grid_size[0] - 1)
            gy = torch.clamp(((anchor_y - pc[1]) / voxel_y).long(), 0, self.grid_size[1] - 1)
            # density_map: [B, ny, nx]; gy->y, gx->x
            density = density_map[:, gy, gx]   # [B, num_anchors]
            # 展平 anchor 内的 (z,size,rot) 是逐位置的, 同一 (x,y) 位置对 batch 全相同密度
            anchor_density_list.append(density.reshape(-1))
        return anchor_density_list

    def _compute_hard_sample_reweight(self, box_cls_labels):
        """
        方案一：为每个 anchor 计算额外的类别/尺度加权系数。
        Args:
            box_cls_labels: (B, num_anchors)-1=ignore, 0=neg, >0=cls id
        Returns:
            per_anchor_weight: (B, num_anchors) float, 每个 anchor 的加权系数
                               负样本 / ignored 均为 1.0（cls loss 侧仍受 neg_weight 影响，见调用处）
        """
        per_anchor_weight = torch.ones_like(box_cls_labels, dtype=torch.float32)
        if not self._use_hard_sample_reweight:
            return per_anchor_weight

        positives = box_cls_labels > 0

        # 1) 类别加权
        if self.class_reweight is not None:
            class_w = torch.tensor(
                self.class_reweight, dtype=torch.float32, device=box_cls_labels.device
            )
            # box_cls_labels 里正样本值为 1..num_class；索引减 1
            pos_labels = box_cls_labels.clamp(min=0).long()  # 让 -1/0 也能安全 index，随后用positives 掩码覆盖
            w_from_class = class_w[(pos_labels - 1).clamp(min=0)]
            per_anchor_weight = torch.where(positives, w_from_class, per_anchor_weight)

        # 2) 小目标尺度加权（按 GT 底面积 w*l）
        if self.small_object_boost != 1.0 and 'gt_ids' in self.forward_ret_dict \
                and 'gt_boxes' in self.forward_ret_dict:
            gt_ids = self.forward_ret_dict['gt_ids']  # (B, num_anchors) int, -1 表示未匹配
            gt_boxes = self.forward_ret_dict['gt_boxes']  # (B, M, 8)  x,y,z,dx,dy,dz,r,cls

            B = gt_boxes.shape[0]
            small_mask = torch.zeros_like(box_cls_labels, dtype=torch.bool)
            for b in range(B):
                pos_b = positives[b]
                if not pos_b.any():
                    continue
                ids_b = gt_ids[b][pos_b].long()  # (P,)
                # 越界保护
                valid = (ids_b >= 0) & (ids_b < gt_boxes.shape[1])
                if not valid.any():
                    continue
                pos_indices = pos_b.nonzero(as_tuple=False).view(-1)[valid]
                ids_b_valid = ids_b[valid]
                # dx, dy = idx 3,4
                wl = gt_boxes[b, ids_b_valid, 3] * gt_boxes[b, ids_b_valid, 4]
                small_b = wl < self.small_object_area_thresh
                if small_b.any():
                    small_mask[b, pos_indices[small_b]] = True
            per_anchor_weight = torch.where(
                small_mask,
                per_anchor_weight * self.small_object_boost,
                per_anchor_weight,
            )

        return per_anchor_weight

    def get_cls_layer_loss(self):
        cls_preds = self.forward_ret_dict['cls_preds']
        box_cls_labels = self.forward_ret_dict['box_cls_labels']
        batch_size = int(cls_preds.shape[0])
        cared = box_cls_labels >= 0  # [N, num_anchors]
        positives = box_cls_labels > 0
        negatives = box_cls_labels == 0
        negative_cls_weights = negatives *1.0
        cls_weights = (negative_cls_weights +1.0 * positives).float()
        reg_weights = positives.float()
        if self.num_class == 1:
            # class agnostic
            box_cls_labels[positives] = 1

        # === 方案一：困难样本加权 ===
        if self._use_hard_sample_reweight:
            per_anchor_w = self._compute_hard_sample_reweight(box_cls_labels)# (B, N)
            # 负样本单独乘 neg_weight
            neg_scale = torch.where(
                negatives,
                torch.full_like(per_anchor_w, self.neg_weight),
                torch.ones_like(per_anchor_w),
            )
            cls_weights = cls_weights * per_anchor_w * neg_scale
            reg_weights = reg_weights * per_anchor_w  # 只影响正样本

        pos_normalizer = positives.sum(1, keepdim=True).float()
        reg_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_weights /= torch.clamp(pos_normalizer, min=1.0)
        cls_targets = box_cls_labels * cared.type_as(box_cls_labels)
        cls_targets = cls_targets.unsqueeze(dim=-1)

        cls_targets = cls_targets.squeeze(dim=-1)
        one_hot_targets = torch.zeros(
            *list(cls_targets.shape), self.num_class + 1, dtype=cls_preds.dtype, device=cls_targets.device
        )
        one_hot_targets.scatter_(-1, cls_targets.unsqueeze(dim=-1).long(), 1.0)
        cls_preds = cls_preds.view(batch_size, -1, self.num_class)
        one_hot_targets = one_hot_targets[..., 1:]
        cls_loss_src = self.cls_loss_func(cls_preds, one_hot_targets, weights=cls_weights)  # [N, M]
        cls_loss = cls_loss_src.sum() / batch_size

        cls_loss = cls_loss * self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['cls_weight']
        tb_dict = {
            'rpn_loss_cls': cls_loss.item()
        }
        # 把 reg_weights 存起来，供 reg loss 复用（保持归一化一致）
        self.forward_ret_dict['_reweighted_reg_weights'] = reg_weights
        return cls_loss, tb_dict

    @staticmethod
    def add_sin_difference(boxes1, boxes2, dim=6):
        assert dim != -1
        rad_pred_encoding = torch.sin(boxes1[..., dim:dim + 1]) * torch.cos(boxes2[..., dim:dim + 1])
        rad_tg_encoding = torch.cos(boxes1[..., dim:dim + 1]) * torch.sin(boxes2[..., dim:dim + 1])
        boxes1 = torch.cat([boxes1[..., :dim], rad_pred_encoding, boxes1[..., dim + 1:]], dim=-1)
        boxes2 = torch.cat([boxes2[..., :dim], rad_tg_encoding, boxes2[..., dim + 1:]], dim=-1)
        return boxes1, boxes2

    @staticmethod
    def get_direction_target(anchors, reg_targets, one_hot=True, dir_offset=0, num_bins=2):
        batch_size = reg_targets.shape[0]
        anchors = anchors.view(batch_size, -1, anchors.shape[-1])
        rot_gt = reg_targets[..., 6] + anchors[..., 6]
        offset_rot = common_utils.limit_period(rot_gt - dir_offset, 0, 2 * np.pi)
        dir_cls_targets = torch.floor(offset_rot / (2 * np.pi / num_bins)).long()
        dir_cls_targets = torch.clamp(dir_cls_targets, min=0, max=num_bins - 1)

        if one_hot:
            dir_targets = torch.zeros(*list(dir_cls_targets.shape), num_bins, dtype=anchors.dtype,
                                      device=dir_cls_targets.device)
            dir_targets.scatter_(-1, dir_cls_targets.unsqueeze(dim=-1).long(), 1.0)
            dir_cls_targets = dir_targets
        return dir_cls_targets

    def get_box_reg_layer_loss(self):
        box_preds = self.forward_ret_dict['box_preds']
        box_dir_cls_preds = self.forward_ret_dict.get('dir_cls_preds', None)
        box_reg_targets = self.forward_ret_dict['box_reg_targets']
        box_cls_labels = self.forward_ret_dict['box_cls_labels']
        batch_size = int(box_preds.shape[0])

        positives = box_cls_labels > 0
        # === 方案一：优先复用 cls loss 里已计算好的加权 reg_weights ===
        if '_reweighted_reg_weights' in self.forward_ret_dict:
            reg_weights = self.forward_ret_dict['_reweighted_reg_weights']
        else:
            reg_weights = positives.float()
            pos_normalizer = positives.sum(1, keepdim=True).float()
            reg_weights /= torch.clamp(pos_normalizer, min=1.0)

        if isinstance(self.anchors, list):
            if self.use_multihead:
                anchors = torch.cat(
                    [anchor.permute(3, 4, 0, 1, 2, 5).contiguous().view(-1, anchor.shape[-1]) for anchor in
                     self.anchors], dim=0)
            else:
                anchors = torch.cat(self.anchors, dim=-3)
        else:
            anchors = self.anchors
        anchors = anchors.view(1, -1, anchors.shape[-1]).repeat(batch_size, 1, 1)
        box_preds = box_preds.view(batch_size, -1,
                                   box_preds.shape[-1] // self.num_anchors_per_location if not self.use_multihead else
                                   box_preds.shape[-1])
        # sin(a - b) = sinacosb-cosasinb
        box_preds_sin, reg_targets_sin = self.add_sin_difference(box_preds, box_reg_targets)
        loc_loss_src = self.reg_loss_func(box_preds_sin, reg_targets_sin, weights=reg_weights)  # [N, M]
        loc_loss = loc_loss_src.sum() / batch_size

        loc_loss = loc_loss * self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['loc_weight']
        box_loss = loc_loss
        tb_dict = {
            'rpn_loss_loc': loc_loss.item()
        }

        if box_dir_cls_preds is not None:
            dir_targets = self.get_direction_target(
                anchors, box_reg_targets,
                dir_offset=self.model_cfg.DIR_OFFSET,
                num_bins=self.model_cfg.NUM_DIR_BINS
            )

            dir_logits = box_dir_cls_preds.view(batch_size, -1, self.model_cfg.NUM_DIR_BINS)
            weights = positives.type_as(dir_logits)
            weights /= torch.clamp(weights.sum(-1, keepdim=True), min=1.0)
            dir_loss = self.dir_loss_func(dir_logits, dir_targets, weights=weights)
            dir_loss = dir_loss.sum() / batch_size
            dir_loss = dir_loss * self.model_cfg.LOSS_CONFIG.LOSS_WEIGHTS['dir_weight']
            box_loss += dir_loss
            tb_dict['rpn_loss_dir'] = dir_loss.item()

        return box_loss, tb_dict

    def get_loss(self):
        cls_loss, tb_dict = self.get_cls_layer_loss()
        box_loss, tb_dict_box = self.get_box_reg_layer_loss()
        tb_dict.update(tb_dict_box)
        rpn_loss = cls_loss + box_loss

        tb_dict['rpn_loss'] = rpn_loss.item()
        return rpn_loss, tb_dict

    def generate_predicted_boxes(self, batch_size, cls_preds, box_preds, dir_cls_preds=None):
        """
        Args:
            batch_size:
            cls_preds: (N, H, W, C1)
            box_preds: (N, H, W, C2)
            dir_cls_preds: (N, H, W, C3)

        Returns:
            batch_cls_preds: (B, num_boxes, num_classes)
            batch_box_preds: (B, num_boxes, 7+C)

        """
        if isinstance(self.anchors, list):
            if self.use_multihead:
                anchors = torch.cat([anchor.permute(3, 4, 0, 1, 2, 5).contiguous().view(-1, anchor.shape[-1])
                                     for anchor in self.anchors], dim=0)
            else:
                anchors = torch.cat(self.anchors, dim=-3)
        else:
            anchors = self.anchors
        num_anchors = anchors.view(-1, anchors.shape[-1]).shape[0]
        batch_anchors = anchors.view(1, -1, anchors.shape[-1]).repeat(batch_size, 1, 1)
        batch_cls_preds = cls_preds.view(batch_size, num_anchors, -1).float() \
            if not isinstance(cls_preds, list) else cls_preds
        batch_box_preds = box_preds.view(batch_size, num_anchors, -1) if not isinstance(box_preds, list) \
            else torch.cat(box_preds, dim=1).view(batch_size, num_anchors, -1)
        batch_box_preds = self.box_coder.decode_torch(batch_box_preds, batch_anchors)

        if dir_cls_preds is not None:
            dir_offset = self.model_cfg.DIR_OFFSET
            dir_limit_offset = self.model_cfg.DIR_LIMIT_OFFSET
            dir_cls_preds = dir_cls_preds.view(batch_size, num_anchors, -1) if not isinstance(dir_cls_preds, list) \
                else torch.cat(dir_cls_preds, dim=1).view(batch_size, num_anchors, -1)
            dir_labels = torch.max(dir_cls_preds, dim=-1)[1]

            period = (2 * np.pi / self.model_cfg.NUM_DIR_BINS)
            dir_rot = common_utils.limit_period(
                batch_box_preds[..., 6] - dir_offset, dir_limit_offset, period
            )
            batch_box_preds[..., 6] = dir_rot + dir_offset + period * dir_labels.to(batch_box_preds.dtype)

        if isinstance(self.box_coder, box_coder_utils.PreviousResidualDecoder):
            batch_box_preds[..., 6] = common_utils.limit_period(
                -(batch_box_preds[..., 6] + np.pi / 2), offset=0.5, period=np.pi * 2
            )

        return batch_cls_preds, batch_box_preds

    def forward(self, **kwargs):
        raise NotImplementedError
