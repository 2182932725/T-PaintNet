"""
Multimodal Fusion Module.

结构（对齐框架图右侧）:
    LiDAR BEV Feature (B, C_l, H, W)                       ┐
       │  → 展平为 (B, H*W, C_l)                            │
       │                                                    │
       ▼                                                    │
    Sentence Cross-Attn  (Q=LiDAR, K/V=Sentence(B,N_s,C_t)) │
       │                                                    │
       ▼                                                    │
    Self-Attn│
       │                                                    │
       ├────────────────────────────┐                        │
       │                │                        │
       │            Word Feature (B, N_w, C_w)               │
       │                │                                    │
       │                ▼                                    │
       │              FFN                                    │
       │                │                                    │
       │                ▼                                    │
       │       Gated Semantics(σ)  ──逐词门控挑选           │
       │                │                                    │
       ▼                ▼                                    │
    Word Cross-Attn (Q=LiDAR, K/V=Gated Word)                │
       │                                                     │
       ▼                                                     │
    Gate Fusion  (⊗ + FFN)  → (B, H*W, C_l)                │
       │                                                     │
       ▼                                                     │
    reshape back → (B, C_l, H, W)                            │

外部只需要:
    batch_dict['spatial_features_2d']       (B, C, H, W)     ← 来自 BACKBONE_2D
    batch_dict['text_sentence_features']    (B, N_s, D_s)    ← 来自 dataset (D_s=384)
    batch_dict['text_token_features']       (B, N_s, L, D_w) ← 来自 dataset (D_w=384)

融合后仍写回:
    batch_dict['spatial_features_2d']       (B, C, H, W)
以保持通道数不变、后续 AnchorHead 直接使用。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mask_from_lengths(lengths, max_len):
    # lengths: (B,)  → mask (B, max_len)  True 表示 padding
    device = lengths.device
    ar = torch.arange(max_len, device=device).unsqueeze(0)  # (1, max_len)
    return ar >= lengths.unsqueeze(1)  # (B, max_len)


def _mha(attn_layer, query, key, value, key_padding_mask=None):
    """兼容旧版 PyTorch(无 batch_first) 的 MultiheadAttention 包装。

    输入均为 (B, L, D)。内部转成 (L, B, D) 调用，再转回 (B, L, D)。
    """
    q = query.transpose(0, 1)
    k = key.transpose(0, 1)
    v = value.transpose(0, 1)
    out, attn = attn_layer(q, k, v, key_padding_mask=key_padding_mask)
    return out.transpose(0, 1), attn


class MMFusion(nn.Module):
    def __init__(self, model_cfg, input_channels):
        """
        Args:
            model_cfg:
                D_MODEL:融合内部 hidden dim (推荐 = input_channels)
                TEXT_DIM:         sentence feature dim  (默认 384)
                WORD_DIM:         word feature dim      (默认 384)
                NUM_HEADS:        注意力头数            (默认 4)
                DROPOUT:          注意力 dropout        (默认 0.1)
                USE_WORD_BRANCH:  是否启用 Word 分支    (默认 True)
        """
        super().__init__()
        self.model_cfg = model_cfg

        d_model = model_cfg.get('D_MODEL', input_channels)
        text_dim = model_cfg.get('TEXT_DIM', 384)
        word_dim = model_cfg.get('WORD_DIM', 384)
        n_heads = model_cfg.get('NUM_HEADS', 4)
        dropout = model_cfg.get('DROPOUT', 0.1)
        self.use_word = model_cfg.get('USE_WORD_BRANCH', True)
        # BEV 下采样步长: 在做 cross-attn 前把 (H,W) 下采样到 (H/s, W/s)
        # 减少 Q 序列长度以避免 OOM
        self.down_stride = model_cfg.get('DOWN_STRIDE', 4)

        self.input_channels = input_channels
        self.d_model = d_model
        self.num_bev_features = input_channels  # 保持不变，供 AnchorHead 使用

        # 投影: BEV 特征 → d_model, sentence/word → d_model
        self.lidar_proj = nn.Linear(input_channels, d_model)
        self.sent_proj = nn.Linear(text_dim, d_model)
        if self.use_word:
            self.word_proj = nn.Linear(word_dim, d_model)

        # 1. Sentence Cross-Attention (Q=LiDAR, K/V=Sentence)
        self.sent_cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, dropout=dropout
        )
        self.sent_norm = nn.LayerNorm(d_model)

        # 2. LiDAR 自身增强 (原本的 self-attn 在 BEV 上 L=H*W 太大会 OOM，改用轻量 FFN + 3x3 Conv)
        self.self_ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, d_model),
        )
        self.self_norm = nn.LayerNorm(d_model)

        if self.use_word:
            # 3. Word FFN + Gated Semantics
            self.word_ffn = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(inplace=True),
                nn.Linear(d_model, d_model),
            )
            self.word_gate = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )

            # 4. Word Cross-Attention (Q=LiDAR, K/V=Gated Word)
            self.word_cross_attn = nn.MultiheadAttention(
                embed_dim=d_model, num_heads=n_heads, dropout=dropout
            )
            self.word_norm = nn.LayerNorm(d_model)

            # 5. Gate Fusion (sentence-fused ⊗ word-fused)
            self.fuse_gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.Sigmoid(),
            )
            self.fuse_ffn = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(inplace=True),
                nn.Linear(d_model, d_model),
            )
            self.fuse_norm = nn.LayerNorm(d_model)

        # 输出投影: d_model → input_channels (保持通道数)
        self.out_proj = nn.Linear(d_model, input_channels)

    # ---------- 辅助:汇聚 sentence / word 特征 ----------
    @staticmethod
    def _prepare_sentence(text_sent, num_orig_gt):
        """
        text_sent: (B, N_s, D_s) 其中前 num_orig_gt[b] 个是有效的原始 GT 句子特征，
                   其余（gt_sampling 新增或 padding）为 0
        返回:
            sent_feat: (B, N_s, D_s)  原样
            sent_pad_mask: (B, N_s)True 表示 padding（不参与 attention）
        """
        B, N_s, _ = text_sent.shape
        device = text_sent.device
        if num_orig_gt is None:
            # 未传入长度，用非零判断
            valid = (text_sent.abs().sum(-1) > 0)  # (B, N_s)
            pad_mask = ~valid
        else:
            pad_mask = _mask_from_lengths(num_orig_gt.to(device), N_s)
        # 至少保证每帧有 1 个有效 token，避免 attention softmax NaN
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False
        return text_sent, pad_mask

    @staticmethod
    def _prepare_words(text_word, num_orig_gt):
        """
        text_word: (B, N_s, L, D_w)  → 沿 N_s 维展平成 (B, N_s*L, D_w)，只保留原始 GT 的词
        为了减少无效词，我们只保留 num_orig_gt 内的目标的所有词，其余置零并mask。
        """
        B, N_s, L, D = text_word.shape
        device = text_word.device
        # (B, N_s*L, D)
        flat = text_word.reshape(B, N_s * L, D)

        # padding mask
        # 1) N_s 维度上超过 num_orig_gt 的目标全部 mask
        # 2) 每个目标内 pad token（feature 全 0）mask
        if num_orig_gt is None:
            gt_valid = (text_word.abs().sum(-1).sum(-1) > 0)  # (B, N_s)
        else:
            gt_valid = ~_mask_from_lengths(num_orig_gt.to(device), N_s)  # (B, N_s) True 表示有效
        # (B, N_s, L): 每个 word token 是否有效（非零）
        word_valid = (text_word.abs().sum(-1) > 0)  # (B, N_s, L)
        word_valid = word_valid & gt_valid.unsqueeze(-1)  # (B, N_s, L)
        pad_mask = ~word_valid.reshape(B, N_s * L)  # True表示 padding

        # 保证每帧至少有 1 个有效 token
        all_pad = pad_mask.all(dim=1)
        if all_pad.any():
            pad_mask = pad_mask.clone()
            pad_mask[all_pad, 0] = False

        return flat, pad_mask

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                spatial_features_2d: (B, C, H, W)
                text_sentence_features: (B, N_s, D_s) or None
                text_token_features:    (B, N_s, L, D_w) or None
                num_orig_gt:            (B,) int64, 每帧原始有效 GT 数目 (可选)
        """
        bev = batch_dict['spatial_features_2d']  # (B, C, H, W)
        B, C, H, W = bev.shape

        text_sent = batch_dict.get('text_sentence_features', None)
        text_word = batch_dict.get('text_token_features', None)
        num_orig_gt = batch_dict.get('num_orig_gt', None)

        # 没有文本时直接透传
        if text_sent is None:
            return batch_dict

        # 类型统一
        if not torch.is_tensor(text_sent):
            text_sent = torch.as_tensor(text_sent, dtype=bev.dtype, device=bev.device)
        else:
            text_sent = text_sent.to(dtype=bev.dtype, device=bev.device)

        if text_word is not None:
            if not torch.is_tensor(text_word):
                text_word = torch.as_tensor(text_word, dtype=bev.dtype, device=bev.device)
            else:
                text_word = text_word.to(dtype=bev.dtype, device=bev.device)

        if num_orig_gt is not None and not torch.is_tensor(num_orig_gt):
            num_orig_gt = torch.as_tensor(num_orig_gt, dtype=torch.long, device=bev.device)

        # (B, H*W, C) → (B, H*W, d_model)
        # 若配置下采样，则先在 (H,W) 上avg_pool 减小 Q 序列长度
        s = self.down_stride
        if s > 1:
            # 保证可整除
            pad_h = (s - H % s) % s
            pad_w = (s - W % s) % s
            if pad_h != 0 or pad_w != 0:
                bev_lr = F.pad(bev, (0, pad_w, 0, pad_h))
            else:
                bev_lr = bev
            bev_lr = F.avg_pool2d(bev_lr, kernel_size=s, stride=s)
        else:
            bev_lr = bev
        _, _, Hs, Ws = bev_lr.shape
        L_bev = Hs * Ws
        lidar_seq = bev_lr.flatten(2).transpose(1, 2)  # (B, Hs*Ws, C)
        lidar_seq = self.lidar_proj(lidar_seq)

        # -------- 1. Sentence Cross-Attn --------
        sent_feat, sent_pad_mask = self._prepare_sentence(text_sent, num_orig_gt)
        sent_kv = self.sent_proj(sent_feat)  # (B, N_s, d_model)
        sent_out, _ = _mha(
            self.sent_cross_attn,
            query=lidar_seq, key=sent_kv, value=sent_kv, key_padding_mask=sent_pad_mask
        )
        lidar_seq = self.sent_norm(lidar_seq + sent_out)

        # -------- 2. LiDAR FFN 增强（替代 self-attn，避免 O(HW^2) OOM） --------
        self_out = self.self_ffn(lidar_seq)
        lidar_seq = self.self_norm(lidar_seq + self_out)

        # -------- 3~5. Word 分支 --------
        if self.use_word and text_word is not None:
            word_flat, word_pad_mask = self._prepare_words(text_word, num_orig_gt)  # (B, N_s*L, D_w)
            expect_dim = self.word_proj.in_features
            if word_flat.shape[-1] != expect_dim:
                # 数据实际维度与配置不符，跳过 word 分支（例如 pkl 用了不同 BERT）
                # 也可选择训练前更正 WORD_DIM
                pass
            else:
                word_kv = self.word_proj(word_flat)                # (B, N_s*L, d_model)
                word_kv = word_kv + self.word_ffn(word_kv)         # FFN
                gate = self.word_gate(word_kv)                     # (B, N_s*L, d_model)
                word_kv = word_kv * gate                           # Gated Semantics

                word_out, _ = _mha(
                    self.word_cross_attn,
                    query=lidar_seq, key=word_kv, value=word_kv, key_padding_mask=word_pad_mask
                )
                word_out = self.word_norm(word_out)

                fuse_gate = self.fuse_gate(torch.cat([lidar_seq, word_out], dim=-1))  # (B, HW, d)
                fused = lidar_seq * fuse_gate + word_out * (1 - fuse_gate)
                fused = self.fuse_norm(fused + self.fuse_ffn(fused))
                lidar_seq = fused

        # 输出投影回原通道
        out = self.out_proj(lidar_seq)                         # (B, Hs*Ws, C)
        out = out.transpose(1, 2).reshape(B, C, Hs, Ws)        # (B, C, Hs, Ws)
        # 上采样回原分辨率
        if s > 1:
            out = F.interpolate(out, size=(H + (s - H % s) % s, W + (s - W % s) % s),
                                mode='bilinear', align_corners=False)
            # 裁剪掉 padding
            out = out[:, :, :H, :W]

        # 残差连接（稳定训练）
        batch_dict['spatial_features_2d'] = bev + out

        # 缓存 fused BEV 序列供 alignment loss 使用（可选）
        batch_dict['fused_bev_seq'] = lidar_seq  # (B, Hs*Ws, d_model)
        return batch_dict
