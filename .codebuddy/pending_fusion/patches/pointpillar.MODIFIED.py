from .detector3d_template import Detector3DTemplate
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointPillar(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        # module_topology (from parent):
        #   ['vfe','backbone_3d','map_to_bev_module','pfe',
        #    'backbone_2d','fusion_module','dense_head','point_head','roi_head']
        self.module_list = self.build_networks()

        # 兼容 yaml 里没写 TEXT_LOSS_WEIGHT 的情况
        self.text_loss_weight = float(getattr(self.model_cfg, 'TEXT_LOSS_WEIGHT', 0.0))

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss(batch_dict)
            ret_dict = {'loss': loss}
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self, batch_dict):
        disp_dict = {}

        loss_rpn, tb_dict = self.dense_head.get_loss()
        tb_dict = {'loss_rpn': loss_rpn.item(), **tb_dict}
        loss = loss_rpn

        # ---- Target-level alignment loss (可选) ----
        if self.text_loss_weight > 0 and \
                'text_sentence_features' in batch_dict and \
                'anchor_feats' in batch_dict and \
                'box_cls_labels' in batch_dict:
            text_loss = self.compute_text_alignment_loss(
                anchor_feats=batch_dict['anchor_feats'],
                labels=batch_dict['box_cls_labels'],
                text_feats=batch_dict['text_sentence_features'],
            )
            loss = loss + self.text_loss_weight * text_loss
            tb_dict['loss_text'] = text_loss.item()

        tb_dict['loss_total'] = loss.item()
        return loss, tb_dict, disp_dict

    @staticmethod
    def compute_text_alignment_loss(anchor_feats, labels, text_feats):
        """
        anchor_feats: [B, H, W, C]  (来自 AnchorHeadSingle)
        labels:       [B, N_anchors]  正样本 anchor 标签 > 0
        text_feats:   [B, max_gt, D]  BERT sentence features (0-padded)

        计算正样本 anchor 与该sample 平均文本向量之间的 cosine alignment loss.
        为了让 anchor 数量与 H*W 匹配, 我们对labels 做 anchor→BEV 的下采样对齐:
            anchor_feats.view(B, -1, C) 后长度 = H*W
            labels 通常是 H*W*num_anchor_per_loc, 需要压缩到每个位置一个
        """
        if not torch.is_tensor(text_feats):
            text_feats = torch.as_tensor(text_feats, device=anchor_feats.device)
        text_feats = text_feats.float()

        B, H, W, C = anchor_feats.shape
        anchor_feats = anchor_feats.reshape(B, H * W, C)                  # [B, HW, C]

        # 把 labels 压到每 BEV 位置(取 anchor 维度的max),得到 [B, HW]
        labels_flat = labels.reshape(B, H * W, -1).max(dim=-1).values     # [B, HW]
        pos_mask = labels_flat > 0                                        # [B, HW]

        if pos_mask.sum() == 0:
            return anchor_feats.new_zeros(())

        # 每个 sample 的平均句向量 (忽略全零padding)
        valid_mask = (text_feats.abs().sum(dim=-1) > 0).float()           # [B, max_gt]
        valid_cnt = valid_mask.sum(dim=1, keepdim=True).clamp(min=1.0)    # [B, 1]
        text_mean = (text_feats * valid_mask.unsqueeze(-1)).sum(dim=1) / valid_cnt  # [B, D]

        # 投影到与 anchor_feats 相同通道 (若维度不同则截取/pad, 简化处理: 用 linear 会更好, 这里用零填充避免额外参数)
        if text_mean.shape[-1] != C:
            if text_mean.shape[-1] > C:
                text_mean = text_mean[..., :C]
            else:
                pad = anchor_feats.new_zeros(B, C - text_mean.shape[-1])
                text_mean = torch.cat([text_mean, pad], dim=-1)

        anchor_pos = anchor_feats[pos_mask]                               # [N_pos, C]
        # 把每个正样本 anchor 对应到它所在 batch 的 text_mean
        batch_idx = torch.nonzero(pos_mask, as_tuple=False)[:, 0]         # [N_pos]
        text_pos = text_mean[batch_idx]                                   # [N_pos, C]

        anchor_pos = F.normalize(anchor_pos, dim=-1)
        text_pos = F.normalize(text_pos, dim=-1)
        loss = 1.0 - (anchor_pos * text_pos).sum(dim=-1).mean()
        return loss
