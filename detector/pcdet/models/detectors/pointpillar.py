from .detector3d_template import Detector3DTemplate
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointPillar(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        # module_topology:
        #   vfe → backbone_3d → map_to_bev → pfe → backbone_2d → mm_fusion → dense_head → point_head → roi_head
        self.module_list = self.build_networks()

        # === v6 方案β: InfoNCE contrastive loss 投影头 ===
        # BEV anchor 特征通道 (C=384, 3x128 拼接) 与 text sentence 维度 (D=384) 语义空间不同,
        # 需可学习投影层把两者映射到共同的对比学习空间。
        # PROJ_DIM: 投影后共享空间维度 (默认 128)
        self.contrastive_loss_weight = float(model_cfg.get('TEXT_CONTRASTIVE_LOSS_WEIGHT', 0.0))
        self.contrastive_temp = float(model_cfg.get('TEXT_CONTRASTIVE_TEMP', 0.1))
        self.contrastive_proj_dim = int(model_cfg.get('TEXT_CONTRASTIVE_PROJ_DIM', 128))
        if self.contrastive_loss_weight > 0:
            bev_c = 384    # BEV 特征通道 (backbone_2d 输出 3x128=384)
            text_d = int(model_cfg.get('MM_FUSION', {}).get('TEXT_DIM', 384))
            self.anchor_proj_head = nn.Sequential(
                nn.Linear(bev_c, self.contrastive_proj_dim * 2),
                nn.ReLU(inplace=True),
                nn.Linear(self.contrastive_proj_dim * 2, self.contrastive_proj_dim),
            )
            self.text_proj_head = nn.Sequential(
                nn.Linear(text_d, self.contrastive_proj_dim * 2),
                nn.ReLU(inplace=True),
                nn.Linear(self.contrastive_proj_dim * 2, self.contrastive_proj_dim),
            )
        else:
            self.anchor_proj_head = None
            self.text_proj_head = None

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        #缓存供alignment loss 使用
        self._last_batch_dict = batch_dict

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss(batch_dict)

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self, batch_dict):
        disp_dict = {}

        loss_rpn, tb_dict = self.dense_head.get_loss()
        tb_dict = {
            'loss_rpn': loss_rpn.item(),
            **tb_dict
        }

        loss = loss_rpn

        # ------方案三: Top-K 前景稀疏融合的前景辅助 loss ------
        if 'topk_fg_loss' in batch_dict:
            fg_loss = batch_dict['topk_fg_loss']
            loss = loss + fg_loss
            tb_dict['loss_fg'] = fg_loss.item()

        # ------ Target-level alignment loss ------
        text_loss_weight = self.model_cfg.get('TEXT_LOSS_WEIGHT', 0.0)
        if text_loss_weight > 0 and 'text_sentence_features' in batch_dict:
            text_loss = self.compute_text_alignment_loss(batch_dict)
            if text_loss is not None:
                loss = loss + text_loss_weight * text_loss
                tb_dict['loss_text'] = text_loss.item()

        # ------ v5(B+C): 文本辅助分类 loss (由 mm_fusion 计算并写入 batch_dict) ------
        if 'text_cls_loss' in batch_dict:
            text_cls_loss = batch_dict['text_cls_loss']
            loss = loss + text_cls_loss
            tb_dict['loss_text_cls'] = text_cls_loss.item()

        # ------ 创新点1: 类别原型对齐 loss (由 mm_fusion 计算并写入 batch_dict) ------
        if 'class_proto_loss' in batch_dict:
            proto_loss = batch_dict['class_proto_loss']
            loss = loss + proto_loss
            tb_dict['loss_class_proto'] = proto_loss.item()

        # ------ v6 方案β: InfoNCE contrastive loss ------
        if (self.contrastive_loss_weight > 0
                and 'text_sentence_features' in batch_dict
                and self.anchor_proj_head is not None):
            contra_loss = self.compute_text_contrastive_loss(batch_dict)
            if contra_loss is not None:
                loss = loss + self.contrastive_loss_weight * contra_loss
                tb_dict['loss_contra'] = contra_loss.item()

        tb_dict['loss_total'] = loss.item()
        return loss, tb_dict, disp_dict

    def compute_text_alignment_loss(self, batch_dict):
        """
        Target-level alignment (对齐框架图右侧):
            - anchor 特征取自 backbone_2d 输出的 spatial_features_2d
              (在 BEV grid 上每个位置对应 num_anchors_per_location 个 anchor,
               这里对每个 anchor 用其所属grid 位置的 BEV 特征作为代表)
            - 对每个 GT 使用所有匹配到该 GT 的正 anchor 平均后作为该 GT 的 anchor 特征
            - 与该 GT 的 sentence feature 对齐 (1 - cosine)
            - 新增(gt_sampling)的 GT 由于没有文本，mask 掉

        依赖:
            batch_dict['spatial_features_2d']:   (B, C, H, W)
            batch_dict['text_sentence_features']:(B, N_gt, D)
            batch_dict['num_orig_gt']:           (B,)   原始 GT 个数 (前N_orig 个 GT 有效)
            self.dense_head.forward_ret_dict['gt_ids']:        (B, num_anchors)
            self.dense_head.forward_ret_dict['box_cls_labels']:(B, num_anchors)
        """
        forward_ret = self.dense_head.forward_ret_dict
        if 'gt_ids' not in forward_ret or 'box_cls_labels' not in forward_ret:
            return None

        spatial_feats = batch_dict['spatial_features_2d']       # (B, C, H, W)
        text_feats = batch_dict['text_sentence_features']       # (B, N_gt, D)
        if not torch.is_tensor(text_feats):
            text_feats = torch.as_tensor(text_feats, dtype=spatial_feats.dtype,
                                         device=spatial_feats.device)
        else:
            text_feats = text_feats.to(spatial_feats.dtype).to(spatial_feats.device)

        num_orig_gt = batch_dict.get('num_orig_gt', None)
        if num_orig_gt is not None and not torch.is_tensor(num_orig_gt):
            num_orig_gt = torch.as_tensor(num_orig_gt, dtype=torch.long,
                                          device=spatial_feats.device)

        gt_ids = forward_ret['gt_ids']                          # (B, num_anchors)
        cls_labels = forward_ret['box_cls_labels']              # (B, num_anchors)

        # v5 方向B: 按类别加权 alignment loss (Car/Ped/Cyc)
        # 从 model_cfg 读取, 默认 [1,1,1] 保持向后兼容
        cls_weight_cfg = self.model_cfg.get('TEXT_LOSS_CLASS_WEIGHT', None)
        if cls_weight_cfg is not None:
            cls_weight_list = [float(x) for x in cls_weight_cfg]
        else:
            cls_weight_list = None

        # 从 gt_boxes 读取每个 GT 的类别 (1-based: 1=Car, 2=Ped, 3=Cyc)
        gt_boxes = batch_dict.get('gt_boxes', None)  # (B, N_gt, 8+): x,y,z,dx,dy,dz,rz,cls

        B, C, H, W = spatial_feats.shape
        num_anchors = gt_ids.shape[1]
        num_anchors_per_loc = num_anchors // (H * W)
        # (B, HW, C)
        bev_seq = spatial_feats.flatten(2).transpose(1, 2)
        # 把BEV 特征扩展到 anchor 维度: (B, HW, num_per_loc, C) → (B, num_anchors, C)
        bev_anchor = bev_seq.unsqueeze(2).expand(B, H * W, num_anchors_per_loc, C).contiguous()
        bev_anchor = bev_anchor.view(B, num_anchors, C)

        N_gt = text_feats.shape[1]

        pos_losses = []
        for b in range(B):
            pos_mask = cls_labels[b] > 0                         # (num_anchors,)
            if pos_mask.sum() == 0:
                continue
            gt_idx_b = gt_ids[b][pos_mask].long()                # (N_pos,)
            anc_feat_b = bev_anchor[b][pos_mask]                 # (N_pos, C)

            # mask 掉超出原始 GT 范围的采样目标 & 越界
            if num_orig_gt is not None:
                n_orig = int(num_orig_gt[b].item())
            else:
                n_orig = N_gt
            valid = (gt_idx_b >= 0) & (gt_idx_b < n_orig)
            if valid.sum() == 0:
                continue
            gt_idx_b = gt_idx_b[valid]
            anc_feat_b = anc_feat_b[valid]

            # 按 gt 分组聚合（用 scatter mean）
            # 每个 GT 的 anchor 特征 =所有匹配该 GT 的正 anchor 的均值
            uniq_gt = torch.unique(gt_idx_b)
            for g in uniq_gt.tolist():
                mask_g = gt_idx_b == g
                anc_mean = anc_feat_b[mask_g].mean(dim=0)        # (C,)
                sent = text_feats[b, g]                          # (D,)
                # 若 sentence 全 0 视为无效
                if sent.abs().sum() < 1e-6:
                    continue
                # 对齐: cosine 距离
                anc_n = F.normalize(anc_mean, dim=-1)
                sent_n = F.normalize(sent, dim=-1)
                # 维度可能不同 (C=384 vs D=384通常相同)；若不同则线性投影匹配（此处假设相同）
                if anc_n.shape[-1] != sent_n.shape[-1]:
                    # 简单截断/pad 到最小维度做对齐，避免崩溃
                    d = min(anc_n.shape[-1], sent_n.shape[-1])
                    anc_n = anc_n[..., :d]
                    sent_n = sent_n[..., :d]
                    anc_n = F.normalize(anc_n, dim=-1)
                    sent_n = F.normalize(sent_n, dim=-1)

                # v5 方向B: 按类别加权
                w = 1.0
                if cls_weight_list is not None and gt_boxes is not None:
                    cid = int(gt_boxes[b, g, -1].item())  # 1-based
                    if 1 <= cid <= len(cls_weight_list):
                        w = cls_weight_list[cid - 1]
                pos_losses.append(w * (1.0 - (anc_n * sent_n).sum()))

        if len(pos_losses) == 0:
            return spatial_feats.new_zeros(())
        return torch.stack(pos_losses).mean()

    def compute_text_contrastive_loss(self, batch_dict):
        """
        v6 方案β: 基于 InfoNCE 的跨模态对比学习 loss。
        参考 ContrastAlign (CVPR 2024), 但适配 target-level (GT-anchor pairs)。

        核心思路:
          - 正样本对 (anchor_feat, gt_sentence): 每个正 anchor 与它匹配的 GT 的 sentence
          - 负样本对: batch 内其他 GT 的 sentence (自动包含不同类别的负样本)
          - InfoNCE loss: 拉近正样本, 推开负样本
          - 相比 alignment loss 只拉近正样本, contrastive 加入"消歧信号",
            天然解决 Ped/Cyc 混淆问题, 且不会像 CE loss 那样早期坍塌

        依赖 (与 compute_text_alignment_loss 相同):
            batch_dict['spatial_features_2d']:   (B, C, H, W)
            batch_dict['text_sentence_features']:(B, N_gt, D)
            batch_dict['num_orig_gt']:           (B,)
            self.dense_head.forward_ret_dict['gt_ids']:        (B, num_anchors)
            self.dense_head.forward_ret_dict['box_cls_labels']:(B, num_anchors)
        """
        forward_ret = self.dense_head.forward_ret_dict
        if 'gt_ids' not in forward_ret or 'box_cls_labels' not in forward_ret:
            return None

        spatial_feats = batch_dict['spatial_features_2d']       # (B, C, H, W)
        text_feats = batch_dict['text_sentence_features']       # (B, N_gt, D)
        if not torch.is_tensor(text_feats):
            text_feats = torch.as_tensor(text_feats, dtype=spatial_feats.dtype,
                                         device=spatial_feats.device)
        else:
            text_feats = text_feats.to(spatial_feats.dtype).to(spatial_feats.device)

        num_orig_gt = batch_dict.get('num_orig_gt', None)
        if num_orig_gt is not None and not torch.is_tensor(num_orig_gt):
            num_orig_gt = torch.as_tensor(num_orig_gt, dtype=torch.long,
                                          device=spatial_feats.device)

        gt_ids = forward_ret['gt_ids']                          # (B, num_anchors)
        cls_labels = forward_ret['box_cls_labels']              # (B, num_anchors)

        B, C, H, W = spatial_feats.shape
        num_anchors = gt_ids.shape[1]
        num_anchors_per_loc = num_anchors // (H * W)
        bev_seq = spatial_feats.flatten(2).transpose(1, 2)
        bev_anchor = bev_seq.unsqueeze(2).expand(B, H * W, num_anchors_per_loc, C).contiguous()
        bev_anchor = bev_anchor.view(B, num_anchors, C)

        N_gt = text_feats.shape[1]

        # 收集 batch 内所有 (anchor_feat, gt_sentence, global_gt_id)
        # 每个正 anchor 是一个样本, 但多个 anchor 匹配同一 GT 时, 需要 mask 掉"同一 GT 的其他 anchor" 不算负样本
        MAX_GT = 128  # 假设每 batch 内 GT 数 < 128
        anc_list = []
        sent_list = []
        gid_list = []   # 全局唯一 GT 标识 = b * MAX_GT + gt_local_idx

        for b in range(B):
            pos_mask = cls_labels[b] > 0
            if pos_mask.sum() == 0:
                continue
            gt_idx_b = gt_ids[b][pos_mask].long()
            anc_feat_b = bev_anchor[b][pos_mask]

            if num_orig_gt is not None:
                n_orig = int(num_orig_gt[b].item())
            else:
                n_orig = N_gt
            valid = (gt_idx_b >= 0) & (gt_idx_b < n_orig)
            if valid.sum() == 0:
                continue
            gt_idx_b = gt_idx_b[valid]
            anc_feat_b = anc_feat_b[valid]

            # 每个 GT 汇聚成一条 anchor (取匹配它的正 anchor 均值), 以减少同 GT 内 anchor 冗余
            uniq_gt = torch.unique(gt_idx_b)
            for g in uniq_gt.tolist():
                mask_g = gt_idx_b == g
                anc_mean = anc_feat_b[mask_g].mean(dim=0)         # (C,)
                sent = text_feats[b, g]                            # (D,)
                if sent.abs().sum() < 1e-6:
                    continue
                anc_list.append(anc_mean)
                sent_list.append(sent)
                gid_list.append(b * MAX_GT + g)

        if len(anc_list) < 2:
            # 至少要 2 个样本才能构造对比 (1 个正 + 1 个负)
            return spatial_feats.new_zeros(())

        A_raw = torch.stack(anc_list)   # (N, C)
        T_raw = torch.stack(sent_list)  # (N, D)
        gids = torch.tensor(gid_list, device=spatial_feats.device)  # (N,)

        # 投影到共享空间
        A = self.anchor_proj_head(A_raw)  # (N, P)
        T = self.text_proj_head(T_raw)    # (N, P)

        # L2 归一化 (cosine 相似度)
        A = F.normalize(A, dim=-1)
        T = F.normalize(T, dim=-1)

        # 相似度矩阵 (N, N): logits[i, j] = <A[i], T[j]> / temp
        logits = A @ T.t() / self.contrastive_temp   # (N, N)

        # 正样本对: 对角线 (每个 anchor 对应它自己的 GT sentence)
        # mask "同一 GT 的其他 anchor" (在 target-level 场景下不会发生,因为已经按 GT 汇聚,
        # 但保留 mask 逻辑以防未来改回 anchor-level)
        same_gt_mask = gids[:, None] == gids[None, :]  # (N, N), 对角线为 True, 同 GT 其他 anchor 也 True

        # InfoNCE (双向): L_L2T + L_T2L (对称,更稳定)
        # L_L2T: anchor 作为 query, 找到匹配的 sentence
        # 负样本 = 所有其他不同 GT 的 sentence
        exp_logits = torch.exp(logits)
        # 分子: 对角线正样本
        pos_L2T = torch.diag(exp_logits)                       # (N,)
        # 分母 = 正样本 + 所有非同 GT 的负样本
        neg_mask = (~same_gt_mask).float()                     # (N, N)
        neg_L2T = (exp_logits * neg_mask).sum(dim=1)           # (N,)
        loss_L2T = -torch.log(pos_L2T / (pos_L2T + neg_L2T + 1e-6)).mean()

        # L_T2L: sentence 作为 query, 找到匹配的 anchor
        pos_T2L = torch.diag(exp_logits)                       # 对称
        neg_T2L = (exp_logits * neg_mask).sum(dim=0)           # 沿另一个方向
        loss_T2L = -torch.log(pos_T2L / (pos_T2L + neg_T2L + 1e-6)).mean()

        return 0.5 * (loss_L2T + loss_T2L)
