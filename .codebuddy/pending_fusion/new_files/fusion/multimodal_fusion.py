"""
Multimodal Fusion Module
------------------------
输入:
    LiDAR Feature:    [B, C_lidar, H, W]   (BEV backbone 输出 spatial_features_2d)
    Sentence Feature: [B, max_gt, d_t]     (per-target BERT sentence embeddings)
    Word Feature:     [B, max_N, max_L, d_w] (per-target BERT token embeddings)

流程(对应框架图右侧红色区域):
    1) LiDAR --Cross-Attn(Q=lidar, KV=sentence)--> lidar_s
    2) lidar_s --Self-Attn--> lidar_ss
    3) Word --FFN--> word_ffn --Gated Semantics--> word_gated
    4) lidar_ss --Cross-Attn(Q=lidar_ss, KV=word_gated)--> lidar_w
    5) fused = lidar_ss * sigmoid(gate(lidar_w))   (⊗融合)
    6) reshape 回 [B, C_out, H, W] 供 DENSE_HEAD 使用

输出:
    fused_spatial_features_2d: [B, C_out, H, W]  (C_out 通常仍等于 C_lidar，即 384)

如果一个 batch 里所有样本都没有文本(text_valid_mask 全为 False),
模块会退化为恒等映射, 直接返回原 spatial_features_2d, 保证鲁棒。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttentionBlock(nn.Module):
    """一个薄封装, 供 Cross-Attn 和 Self-Attn 复用.

    兼容 torch<1.9 (无 batch_first 参数): 内部自己转置为 [N, B, D].
    """

    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, key_padding_mask=None):
        # query/key/value: [B, N, D]; key_padding_mask: [B, N_kv], True 表示要屏蔽
        q = query.transpose(0, 1)  # [Nq, B, D]
        k = key.transpose(0, 1)    # [Nkv, B, D]
        v = value.transpose(0, 1)
        out, _ = self.attn(q, k, v, key_padding_mask=key_padding_mask, need_weights=False)
        out = out.transpose(0, 1)  # [B, Nq, D]
        out = self.dropout(out)
        out = self.norm(query + out)  # residual + LN
        return out


class MultimodalFusion(nn.Module):
    """
    LiDAR × Sentence × Word 多模态融合模块.
    """

    def __init__(self, model_cfg, input_channels):
        super().__init__()
        self.model_cfg = model_cfg
        cfg = model_cfg

        self.lidar_channels = input_channels
        self.embed_dim = cfg.get('EMBED_DIM', 256)
        self.num_heads = cfg.get('NUM_HEADS', 8)
        self.text_dim = cfg.get('TEXT_DIM', 768)          # BERT hidden = 768
        self.word_dim = cfg.get('WORD_DIM', self.text_dim)
        self.dropout = cfg.get('DROPOUT', 0.1)
        self.out_channels = cfg.get('OUT_CHANNELS', input_channels)
        # BEV Q端下采样因子(节省 attn 显存); 建议2或 4;
        # 例如 H=248,W=216, factor=4 后 token 数 = 62*54 ≈ 3348, 远低于原 53568.
        self.q_down_factor = cfg.get('Q_DOWN_FACTOR', 4)

        # 投影到统一 embed_dim
        self.lidar_proj = nn.Linear(self.lidar_channels, self.embed_dim)
        self.sent_proj = nn.Linear(self.text_dim, self.embed_dim)
        self.word_proj = nn.Linear(self.word_dim, self.embed_dim)

        # 1) LiDAR × Sentence Cross Attention
        self.cross_attn_sent = MultiHeadAttentionBlock(self.embed_dim, self.num_heads, self.dropout)
        # 2) Self Attention (对 BEV 全序列做真正 self-attn 显存爆炸,
        #    这里替换成 point-wise FFN + residual + LN, 保留"逐位置自我细化"的语义)
        self.self_refine = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.embed_dim * 2, self.embed_dim),
        )
        self.self_refine_norm = nn.LayerNorm(self.embed_dim)
        # 3) Word FFN
        self.word_ffn = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.embed_dim * 2, self.embed_dim),
        )
        # 3b) Gated Semantics: 用一个 gate 网络挑选与目标相关的词
        self.word_gate = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.Sigmoid(),
        )
        # 4) LiDAR × Word Cross Attention
        self.cross_attn_word = MultiHeadAttentionBlock(self.embed_dim, self.num_heads, self.dropout)

        # 5) ⊗ 融合门控 (对word 分支再做一次 sigmoid gate)
        self.fuse_gate = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.Sigmoid(),
        )

        # 输出投回原通道数, 保持与后续 DENSE_HEAD 接口一致
        self.out_proj = nn.Linear(self.embed_dim, self.out_channels)

        self.num_bev_features = self.out_channels

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_key_padding_mask(feat):
        """
        输入: feat [B, N, D]. 全零向量视为 padding (来自 collate_batch 的 zero-pad).
        返回: mask [B, N], True 表示要屏蔽.
        """
        mask = (feat.abs().sum(dim=-1) == 0)  # [B, N]
        # 若某一 batch 全为 padding,会让 attention 出现 NaN, 至少保留第 0 个位置
        all_pad = mask.all(dim=1, keepdim=True)  # [B, 1]
        if all_pad.any():
            fix = torch.zeros_like(mask)
            fix[:, 0] = True  # 第 0 个位置置False(不屏蔽)
            mask = torch.where(all_pad,~fix, mask)
        return mask

    # ------------------------------------------------------------------ #
    def forward(self, batch_dict):
        spatial_features_2d = batch_dict['spatial_features_2d']  # [B, C, H, W]
        B, C, H, W = spatial_features_2d.shape

        # 若数据里没有文本, 直接透传
        sent_feat = batch_dict.get('text_sentence_features', None)  # [B, max_gt, d_t] or None
        word_feat = batch_dict.get('text_token_features', None)     # [B, max_N, max_L, d_w] or None
        if sent_feat is None or word_feat is None:
            batch_dict['spatial_features_2d'] = spatial_features_2d
            return batch_dict

        # numpy -> tensor (collate_batch 之后一般已经是 numpy; load_data_to_gpu 会转tensor)
        if not torch.is_tensor(sent_feat):
            sent_feat = torch.from_numpy(sent_feat).to(spatial_features_2d.device)
        if not torch.is_tensor(word_feat):
            word_feat = torch.from_numpy(word_feat).to(spatial_features_2d.device)
        sent_feat = sent_feat.float()
        word_feat = word_feat.float()

        # 若整批文本都为空(极端 corner case), 直接透传, 避免 attention 报错
        if sent_feat.numel() == 0 or word_feat.numel() == 0 or \
                sent_feat.shape[1] == 0 or word_feat.shape[1] == 0 or word_feat.shape[2] == 0:
            batch_dict['spatial_features_2d'] = spatial_features_2d
            return batch_dict

        # ----下采样 BEV, 减少 attention Q 长度 ----
        if self.q_down_factor > 1:
            lidar_lr = F.avg_pool2d(spatial_features_2d,
                                    kernel_size=self.q_down_factor,
                                    stride=self.q_down_factor)   # [B, C, H/s, W/s]
        else:
            lidar_lr = spatial_features_2d
        Bl, Cl, Hs, Ws = lidar_lr.shape

        # ---- 展平 LiDAR 特征 ----
        lidar_seq = lidar_lr.flatten(2).transpose(1, 2)              # [B, N_p=Hs*Ws, C]
        lidar_seq = self.lidar_proj(lidar_seq)                       # [B, N_p, D]

        # ---- Sentence:保持逐目标 token, 作为 KV ----
        # sent_feat: [B, max_gt, d_t]
        sent_kv = self.sent_proj(sent_feat)# [B, max_gt, D]
        sent_mask = self._build_key_padding_mask(sent_feat)          # [B, max_gt]

        # 1) LiDAR × Sentence Cross Attn
        lidar_s = self.cross_attn_sent(lidar_seq, sent_kv, sent_kv, key_padding_mask=sent_mask)

        # 2) Self-refine (pointwise FFN + residual, 替代原 self-attn 以节省显存)
        lidar_ss = self.self_refine_norm(lidar_s + self.self_refine(lidar_s))

        # ---- Word: 展平max_N × max_L 到序列维----
        B_, N, L, Dw = word_feat.shape
        word_flat = word_feat.reshape(B_, N * L, Dw)                 # [B, N_w, d_w]
        word_kv = self.word_proj(word_flat)                          # [B, N_w, D]
        word_kv = word_kv + self.word_ffn(word_kv)                   # FFN + residual
        # Gated Semantics:逐 token gate
        word_kv = word_kv * self.word_gate(word_kv)
        word_mask = self._build_key_padding_mask(word_flat)          # [B, N_w]

        # 4) LiDAR × Word Cross Attn (Q=lidar_ss)
        lidar_w = self.cross_attn_word(lidar_ss, word_kv, word_kv, key_padding_mask=word_mask)

        # 5) ⊗ 融合: 用 word 分支产生 gate, 调制 sentence 分支
        gate = self.fuse_gate(lidar_w)
        fused = lidar_ss * gate + lidar_w * (1 - gate)               # [B, N_p, D]

        # ---- 投回原通道, reshape 成BEV 特征图, 再上采样回原分辨率 ----
        fused = self.out_proj(fused)                                 # [B, N_p, C_out]
        fused = fused.transpose(1, 2).contiguous().view(Bl, self.out_channels, Hs, Ws)
        if self.q_down_factor > 1:
            fused = F.interpolate(fused, size=(H, W), mode='bilinear', align_corners=False)
        # 残差回原 BEV 特征, 保证即使 fusion 效果差也不会破坏 baseline
        if fused.shape[1] == C:
            fused = fused + spatial_features_2d

        batch_dict['spatial_features_2d'] = fused
        # 也把纯 lidar 版本留一个副本, 供 alignment loss 使用
        batch_dict['spatial_features_2d_raw'] = spatial_features_2d
        return batch_dict
