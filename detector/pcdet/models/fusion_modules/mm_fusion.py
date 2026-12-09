"""
Multimodal Fusion Module.

结构（对齐框架图右侧）:
    LiDAR BEV Feature (B, C_l, H, W)                ┐
       │  → 展平为 (B, H*W, C_l)                            │
       │                                                    │
       ▼                                                    │
    Sentence Cross-Attn  (Q=LiDAR, K/V=Sentence(B,N_s,C_t)) │
       │                                                    │
       ▼                                                    │
    Self-Attn                │
       │                                                    │
       ├────────────────────────────┐                       │
       │                            │                       │
       │            Word Feature (B, N_w, C_w)              │
       │                            │                       │
       │                ▼                       │
       │                          FFN                       │
       │                            │                       │
       │                            ▼                       │
       │Gated Semantics(σ)  ──逐词门控挑选  │
       │                            │                       │
       ▼                            ▼                       │
    Word Cross-Attn (Q=LiDAR, K/V=Gated Word)│
       │                                                    │
       ▼                                                    │
    Gate Fusion  (⊗ + FFN)  → (B, H*W, C_l)                │
       │                                                    │
       ▼                                                    │
    reshape back → (B, C_l, H, W)

方案三 - Top-K 前景稀疏融合 (可选,USE_TOPK_SPARSE=True 启用):
    1) 一个 1x1 Conv 头在 bev_lr 上预测每像素前景概率 p_fg (Bx1xHsxWs)
    2) 训练时用 GT boxes 投影到 bev_lr 得到二值 mask，做 sigmoid BCE 监督
       loss 通过 batch_dict['topk_fg_loss'] 传给 detector 主loss
    3) 每帧按 p_fg 取top-K 个位置作为 Query;
       其它位置保留原 lidar_seq 特征
    4) cross-attn 只在 K 个 Query 上做, Q/KV 复杂度从 O(HW * N) 降到 O(K * N)
       显著节省显存，可解锁 word 分支 + 减小 DOWN_STRIDE

外部只需要:
    batch_dict['spatial_features_2d']       (B, C, H, W)     ← 来自 BACKBONE_2D
    batch_dict['text_sentence_features']    (B, N_s, D_s)    ← 来自 dataset (D_s=384)
    batch_dict['text_token_features']       (B, N_s, L, D_w) ← 来自 dataset (D_w=384)

融合后仍写回:
    batch_dict['spatial_features_2d']       (B, C, H, W)
以保持通道数不变、后续 AnchorHead 直接使用。
"""

import math
import os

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
                DOWN_STRIDE:      BEV attention 前下采样倍数(默认 4)
                USE_TOPK_SPARSE:  是否启用 Top-K 前景稀疏 (默认 False)
                TOPK:             Top-K 个数(默认 256)
                FG_LOSS_WEIGHT:   前景辅助 loss 的权重   (默认 1.0)
                FG_POS_WEIGHT:    正样本 BCE 权重(标量,对所有类别一致) (默认 5.0，前景像素稀疏)
                FG_CLASS_POS_WEIGHT: 按类别的正样本 BCE 权重列表,顺序与全局 CLASS_NAMES
                                  一致(如 [Car, Pedestrian, Cyclist])。若设置则覆盖
                                  FG_POS_WEIGHT，对每个前景 cell 按其所属 GT 类别加权，
                                  解决 Car 数量远超 Ped/Cyc 导致 fg_head 排序被 Car 主导、
                                  Ped/Cyc 挤不进 Top-K 的问题(默认 None,不启用)。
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

        # === 方案三:Top-K 前景稀疏融合 ===
        self.use_topk_sparse = model_cfg.get('USE_TOPK_SPARSE', False)
        self.topk = int(model_cfg.get('TOPK', 256))
        self.fg_loss_weight = float(model_cfg.get('FG_LOSS_WEIGHT', 1.0))
        self.fg_pos_weight = float(model_cfg.get('FG_POS_WEIGHT', 5.0))
        # 按类别的正样本权重(如 [1.0, 15.0, 25.0] 对应 Car/Ped/Cyc),None 表示不启用,
        # 退回标量 fg_pos_weight(旧行为,保持向后兼容)
        fg_class_pos_weight = model_cfg.get('FG_CLASS_POS_WEIGHT', None)
        self.fg_class_pos_weight = (
            [float(x) for x in fg_class_pos_weight] if fg_class_pos_weight is not None else None
        )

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

        # === 方案 D: 尺度条件文本增强 (Scale-Conditioned Text Modulation) ===
        # 动机: "小目标"本质是像素尺度属性, 而现有文本模板不含尺度信息。
        #       本模块按每个 GT 的 2D 像素高度生成门控向量, 调制其句子特征。
        #
        # v13b 修正 (针对 v13 失败的根因):
        #   [问题] v13 中 gamma 作为可学习参数, 其梯度正比于 mod 的幅值
        #          (初始仅 ~1e-3), 实测梯度仅 2.78e-10, 80 轮后 gamma 完全未变;
        #          而 scale_encoder 为补偿强度不足, 权重 std 从 0.02 涨到 0.235
        #          (11 倍), 破坏了文本特征, 导致三项指标全面下降。
        #   [修正 A] gamma 改为固定常数, 不再参与学习 -> 消除梯度断裂;
        #   [修正 B] 对 mod 做 LayerNorm 并缩放, 限制幅值 -> 防止编码器野蛮放大。
        scale_cfg = model_cfg.get('SCALE_TEXT', None)
        self.scale_text_enabled = bool(scale_cfg.get('ENABLED', False)) if scale_cfg else False
        if self.scale_text_enabled:
            num_bins = int(scale_cfg.get('NUM_BINS', 4))
            scale_hidden = int(scale_cfg.get('HIDDEN_DIM', 64))
            # 参考像素高度边界, 用于把连续高度离散化 (单位: 像素)
            #   默认与 COCO 的 small/medium/large 划分对齐, 并额外细分
            self.scale_bins = [float(x) for x in
                               scale_cfg.get('HEIGHT_BINS', [32, 64, 128])]
            # [修正 A] gamma 固定常数 (不学习), 直接控制调制强度上限
            self.scale_gamma = float(scale_cfg.get('GAMMA', 0.15))

            self.scale_encoder = nn.Sequential(
                nn.Linear(num_bins, scale_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(scale_hidden, d_model),
            )
            # [修正 B] 输出归一化: 无论编码器权重如何增长, 都把 mod 的
            #   逐样本幅值稳定在单位量级, 再乘以固定的 ANCHOR 缩放。
            #   这从根本上杜绝了 v13 中"编码器权重放大 11 倍破坏文本特征"的问题。
            self.scale_norm = nn.LayerNorm(d_model)
            self.scale_mod_scale = float(scale_cfg.get('MOD_SCALE', 1.0))

            # 小方差初始化: 初始 mod 接近 0, 训练初期近似等价于基线,
            # 同时保证梯度可正常回传 (gamma 固定为常数, 不存在梯度断裂)。
            nn.init.normal_(self.scale_encoder[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.scale_encoder[-1].bias)

            print(f"[MMFusion] Scale-Conditioned Text Modulation (v13b): "
                  f"num_bins={num_bins}, height_bins={self.scale_bins}, "
                  f"gamma={self.scale_gamma:.3f} (fixed), "
                  f"mod_scale={self.scale_mod_scale}, LayerNorm on mod")

        # === 创新点1: 类别原型对齐 (Class-Prototype Alignment) ===
        # 为 Car/Ped/Cyc 各维护一个可学习的类别原型 (d_model 维),
        # 训练时让前景 cell 的融合特征向其 GT 类别的原型对齐、远离其他类别原型,
        # 强化小目标(尤其 Cyclist)的类别语义, 弥补点云稀疏。
        # 关键区别: 相比 v6 的无类别 InfoNCE, 这里用 _build_cls_target 提供精确的
        # GT 类别标签, 做"类别感知"的精细对齐。
        proto_cfg = model_cfg.get('CLASS_PROTO_ALIGN', None)
        self.proto_align_enabled = bool(proto_cfg.get('ENABLED', False)) if proto_cfg else False
        self.proto_align_loss_weight = float(proto_cfg.get('LOSS_WEIGHT', 1.0)) if proto_cfg else 1.0
        self.proto_align_temperature = float(proto_cfg.get('TEMPERATURE', 0.1)) if proto_cfg else 0.1
        proto_num_class = int(model_cfg.get('TEXT_CLS_NUM_CLASS', 3))
        if self.proto_align_enabled:
            # 每类一个可学习原型, 用小的随机初始化 (训练中逐步学到各类别的语义中心)
            self.class_proto = nn.Parameter(
                torch.randn(proto_num_class, d_model) * 0.01
            )
            print(f"[MMFusion] Class-Prototype Alignment enabled, "
                  f"loss_weight={self.proto_align_loss_weight}, temp={self.proto_align_temperature}")

        # === 方案三 前景 head:1x1 Conv 预测每像素前景概率 ===
        if self.use_topk_sparse:
            # 输入是投影后的 d_model 特征 (Bxd_modelxHsxWs)
            self.fg_head = nn.Sequential(
                nn.Conv2d(d_model, d_model // 2, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(d_model // 2, 1, kernel_size=1),
            )

        # === v5 方向C: 文本辅助分类头 ===
        # 在融合后的 fused_bev_seq (d_model) 上加一个小分类头, 用 GT 类别监督,
        # 强制融合特征包含"类别可分性",对小样本类特别有效
        # 输入配置: TEXT_CLS_LOSS_WEIGHT (默认 0, 不启用), TEXT_CLS_NUM_CLASS (默认 3)
        self.text_cls_loss_weight = float(model_cfg.get('TEXT_CLS_LOSS_WEIGHT', 0.0))
        self.text_cls_num_class = int(model_cfg.get('TEXT_CLS_NUM_CLASS', 3))
        # 类别加权 (对应 Car/Ped/Cyc), 默认全 1
        text_cls_cw = model_cfg.get('TEXT_CLS_CLASS_WEIGHT', None)
        self.text_cls_class_weight = (
            [float(x) for x in text_cls_cw] if text_cls_cw is not None else None
        )
        if self.text_cls_loss_weight > 0:
            self.text_cls_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, self.text_cls_num_class),
            )
        else:
            self.text_cls_head = None

    # ----------辅助:汇聚 sentence / word 特征 ----------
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
        # 2) 每个目标内pad token（feature 全 0）mask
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

    # ---------- 方案三 辅助: 生成前景 GT mask ----------
    def _build_fg_target(self, gt_boxes, Hs, Ws, point_cloud_range, num_orig_gt=None,
                          class_pos_weight=None):
        """
        把 GT boxes 的 BEV 底面投影到低分BEV grid (Hs, Ws)，生成前景 mask。
        用椭圆近似(dx/2, dy/2)对底面 footprint 做栅格化，忽略朝向以简化。
        Args:
            gt_boxes: (B, M, 8+) x,y,z,dx,dy,dz,rz,cls (最后一列 cls>0 为有效,cls 为
                      1-based 索引,与全局 CLASS_NAMES 顺序对应)
            Hs, Ws:   低分 BEV size
            point_cloud_range: 长度 6 tensor/list: xmin,ymin,zmin,xmax,ymax,zmax
            class_pos_weight: 可选, list[float], 按 CLASS_NAMES 顺序的每类正样本权重。
                      若提供, 会额外生成 fg_weight (每个前景 cell 按其所属 GT 类别
                      赋权; 同一 cell 被多个类别覆盖时取权重较大者)。
        Returns:
            fg_target: (B, Hs, Ws) float, 0/1
            fg_weight: (B, Hs, Ws) float, 默认全 1；若 class_pos_weight 为 None 则为 None
        """
        B = gt_boxes.shape[0]
        device = gt_boxes.device
        xmin, ymin = float(point_cloud_range[0]), float(point_cloud_range[1])
        xmax, ymax = float(point_cloud_range[3]), float(point_cloud_range[4])
        cell_x = (xmax - xmin) / Ws  # 每个 grid cell 沿 x 方向的物理长度
        cell_y = (ymax - ymin) / Hs

        # 预生成 grid 中心坐标 (Hs, Ws)
        # BEV 坐标: x 对应 W方向, y 对应 H 方向
        # x 从 xmin 到 xmax 均分,像素中心
        xs = xmin + (torch.arange(Ws, device=device, dtype=torch.float32) + 0.5) * cell_x
        ys = ymin + (torch.arange(Hs, device=device, dtype=torch.float32) + 0.5) * cell_y
        # grid_x: (Hs, Ws), grid_y: (Hs, Ws)
        #旧版 torch.meshgrid 无 indexing 参数,默认就是 'ij'
        grid_y, grid_x = torch.meshgrid(ys, xs)

        fg_target = torch.zeros(B, Hs, Ws, dtype=torch.float32, device=device)
        fg_weight = torch.ones(B, Hs, Ws, dtype=torch.float32, device=device) \
            if class_pos_weight is not None else None

        for b in range(B):
            # 过滤有效 GT: 最后一列 cls > 0
            cls_col = gt_boxes[b, :, -1]
            valid_mask = cls_col > 0
            # 若指定 num_orig_gt，只用原始 GT（避免 gt_sampling 里 padding 影响；但 padding 通常 cls=0 已经被过滤）
            if num_orig_gt is not None:
                n_orig = int(num_orig_gt[b].item())
                idx_range = torch.arange(gt_boxes.shape[1], device=device)
                valid_mask = valid_mask & (idx_range < max(n_orig, 0))
            if not valid_mask.any():
                continue
            gts = gt_boxes[b, valid_mask]  # (P, 8+)
            cx, cy = gts[:, 0], gts[:, 1]
            dx, dy = gts[:, 3], gts[:, 4]
            cls_ids = gts[:, -1]
            # 半轴: 稍微膨胀 1.1 倍以容忍量化误差,同时避免小目标覆盖不到任何 cell
            rx = torch.clamp(dx / 2.0 * 1.1, min=cell_x * 0.6)
            ry = torch.clamp(dy / 2.0 * 1.1, min=cell_y * 0.6)

            # 对每个 GT 用椭圆栅格化,把落在椭圆内的 cell 标为 1
            # 为高效:逐 GT bbox 计算候选 cell 范围
            for p in range(gts.shape[0]):
                cxp, cyp = float(cx[p]), float(cy[p])
                rxp, ryp = float(rx[p]), float(ry[p])
                # 候选 x/y cell 索引范围
                x_lo = int(max(0, (cxp - rxp - xmin) / cell_x))
                x_hi = int(min(Ws - 1, (cxp + rxp - xmin) / cell_x))
                y_lo = int(max(0, (cyp - ryp - ymin) / cell_y))
                y_hi = int(min(Hs - 1, (cyp + ryp - ymin) / cell_y))
                if x_hi < x_lo or y_hi < y_lo:
                    continue
                sub_x = grid_x[y_lo:y_hi + 1, x_lo:x_hi + 1]
                sub_y = grid_y[y_lo:y_hi + 1, x_lo:x_hi + 1]
                inside = ((sub_x - cxp) / rxp) ** 2 + ((sub_y - cyp) / ryp) ** 2 <= 1.0
                if inside.any():
                    fg_target[b, y_lo:y_hi + 1, x_lo:x_hi + 1][inside] = 1.0
                    if fg_weight is not None:
                        cid = int(cls_ids[p].item())
                        w_val = class_pos_weight[cid - 1] if 1 <= cid <= len(class_pos_weight) else 1.0
                        sub_w = fg_weight[b, y_lo:y_hi + 1, x_lo:x_hi + 1]
                        sub_w[inside] = torch.maximum(
                            sub_w[inside], torch.full_like(sub_w[inside], w_val)
                        )

        return fg_target, fg_weight

    # ---------- v5 方向C 辅助: 生成 per-cell 类别标签 ----------
    def _build_cls_target(self, gt_boxes, Hs, Ws, point_cloud_range, num_orig_gt=None):
        """
        为每个 BEV cell 生成类别标签 (0=背景, 1=Car, 2=Ped, 3=Cyc)。
        与 _build_fg_target 类似, 但保存类别 id 而非 0/1;
        重叠时优先记录 id 更大的类别 (Cyc > Ped > Car), 让少数类不被 Car 覆盖。
        Args:
            gt_boxes: (B, M, 8+): x,y,z,dx,dy,dz,rz,cls (cls 1-based)
            Hs, Ws:   BEV size
            point_cloud_range: xmin,ymin,zmin,xmax,ymax,zmax
        Returns:
            cls_target: (B, Hs, Ws) long, 0=bg
        """
        B = gt_boxes.shape[0]
        device = gt_boxes.device
        xmin, ymin = float(point_cloud_range[0]), float(point_cloud_range[1])
        xmax, ymax = float(point_cloud_range[3]), float(point_cloud_range[4])
        cell_x = (xmax - xmin) / Ws
        cell_y = (ymax - ymin) / Hs

        xs = xmin + (torch.arange(Ws, device=device, dtype=torch.float32) + 0.5) * cell_x
        ys = ymin + (torch.arange(Hs, device=device, dtype=torch.float32) + 0.5) * cell_y
        grid_y, grid_x = torch.meshgrid(ys, xs)

        cls_target = torch.zeros(B, Hs, Ws, dtype=torch.long, device=device)

        for b in range(B):
            cls_col = gt_boxes[b, :, -1]
            valid_mask = cls_col > 0
            if num_orig_gt is not None:
                n_orig = int(num_orig_gt[b].item())
                idx_range = torch.arange(gt_boxes.shape[1], device=device)
                valid_mask = valid_mask & (idx_range < max(n_orig, 0))
            if not valid_mask.any():
                continue
            gts = gt_boxes[b, valid_mask]
            cx, cy = gts[:, 0], gts[:, 1]
            dx, dy = gts[:, 3], gts[:, 4]
            cls_ids = gts[:, -1]
            rx = torch.clamp(dx / 2.0 * 1.1, min=cell_x * 0.6)
            ry = torch.clamp(dy / 2.0 * 1.1, min=cell_y * 0.6)

            # 排序: 先渲染 Car (id=1), 再 Ped (2), 再 Cyc (3), 后写入的覆盖先写入的
            # 这样少数类 (Cyc/Ped) 在重叠时优先保留, 不被 Car 淹没
            order = torch.argsort(cls_ids)
            for p_ord in order.tolist():
                cxp, cyp = float(cx[p_ord]), float(cy[p_ord])
                rxp, ryp = float(rx[p_ord]), float(ry[p_ord])
                cid = int(cls_ids[p_ord].item())
                x_lo = int(max(0, (cxp - rxp - xmin) / cell_x))
                x_hi = int(min(Ws - 1, (cxp + rxp - xmin) / cell_x))
                y_lo = int(max(0, (cyp - ryp - ymin) / cell_y))
                y_hi = int(min(Hs - 1, (cyp + ryp - ymin) / cell_y))
                if x_hi < x_lo or y_hi < y_lo:
                    continue
                sub_x = grid_x[y_lo:y_hi + 1, x_lo:x_hi + 1]
                sub_y = grid_y[y_lo:y_hi + 1, x_lo:x_hi + 1]
                inside = ((sub_x - cxp) / rxp) ** 2 + ((sub_y - cyp) / ryp) ** 2 <= 1.0
                if inside.any():
                    sub_t = cls_target[b, y_lo:y_hi + 1, x_lo:x_hi + 1]
                    sub_t[inside] = cid

        return cls_target

    def _encode_scale(self, heights):
        """把连续的 2D 像素高度编码为 num_bins 维的软 one-hot。

        采用"线性插值"的软分箱而非硬 one-hot, 使相邻尺度之间平滑过渡,
        避免高度在边界附近抖动带来的训练不稳定。

        Args:
            heights: (B, N) 每个 GT 的像素框高度, 0 表示该目标无尺度信息
        Returns:
            (B, N, num_bins) 尺度编码; 无尺度信息处全 0
        """
        device = heights.device
        # 用参考边界构造分箱中心 (从最小到最大目标尺寸均匀铺开)
        bounds = torch.tensor(self.scale_bins, dtype=heights.dtype, device=device)
        # 分箱中心: 相邻边界的中点, 两端外扩
        centers = torch.cat([
            bounds[:1] * 0.5,
            (bounds[:-1] + bounds[1:]) / 2,
            bounds[-1:] * 2,
        ])
        n_bins = centers.numel()

        h = heights.unsqueeze(-1)                       # (B, N, 1)
        valid = (heights > 0).unsqueeze(-1)             # (B, N, 1)
        # 依据各分箱中心的距离做软分配 (高斯核, 宽度取平均间距)
        # 注: 兼容旧版 PyTorch (无 torch.diff), 手动计算相邻间距
        gaps = centers[1:] - centers[:-1]
        width = gaps.mean().clamp(min=1.0)
        logits = -((h - centers) / width) ** 2
        enc = torch.softmax(logits, dim=-1)             # (B, N, n_bins)
        # 无尺度信息的目标: 编码置 0 (调制量为 0, 退化为原始文本特征)
        enc = enc * valid.to(enc.dtype)
        if n_bins != self.scale_encoder[0].in_features:
            # 配置的 NUM_BINS 与实际边界数不一致时, 做一次线性投影兜底
            enc = enc[..., :self.scale_encoder[0].in_features]
        return enc

    def _apply_scale_text(self, sent_kv, sent_pad_mask, batch_dict, num_orig_gt):
        """方案 D: 用尺度条件门控调制句子特征。

        sent_kv' = sent_kv * (1 + gamma * (2*sigmoid(MLP(scale_enc)) - 1))

        其中 (2*sigmoid-1) ∈ (-1, 1) 为双向调制 (可增可减),
        gamma 初始为 0 => 初始调制量为 0, 与基线完全等价。
        """
        heights = batch_dict.get('gt_boxes_2d_h', None)
        if heights is None:
            return sent_kv
        if not torch.is_tensor(heights):
            heights = torch.as_tensor(heights, dtype=sent_kv.dtype, device=sent_kv.device)
        else:
            heights = heights.to(dtype=sent_kv.dtype, device=sent_kv.device)

        B, N_s, _ = sent_kv.shape
        # 高度序列与句子序列按 GT 顺序一一对应; 补齐/截断到 N_s
        if heights.dim() == 1:
            heights = heights.unsqueeze(0)
        if heights.shape[0] != B:
            # 形状异常时放弃调制, 保证训练稳定
            return sent_kv
        if heights.shape[1] < N_s:
            pad = heights.new_zeros(B, N_s - heights.shape[1])
            heights = torch.cat([heights, pad], dim=1)
        elif heights.shape[1] > N_s:
            heights = heights[:, :N_s]
        # padding 位置不参与调制
        if sent_pad_mask is not None:
            heights = heights.masked_fill(sent_pad_mask, 0.0)

        scale_enc = self._encode_scale(heights)          # (B, N_s, num_bins)
        # [修正 B] 编码器输出先 tanh 限制在 (-1,1), 再经 LayerNorm 稳定逐样本幅值,
        # 最后乘以固定缩放系数。这样 mod 的幅值与编码器权重量级解耦,
        # 不会出现 v13 中"权重暴涨 11 倍导致文本特征被破坏"的问题。
        raw = torch.tanh(self.scale_encoder(scale_enc))   # (B, N_s, d_model)
        mod = self.scale_norm(raw) * self.scale_mod_scale
        # LayerNorm 会把 padding 位置也归一化成非零值, 必须重新置零,
        # 否则无效位置也会被施加调制, 干扰注意力计算。
        if sent_pad_mask is not None:
            mod = mod.masked_fill(sent_pad_mask.unsqueeze(-1), 0.0)
        mod = torch.tanh(mod)                             # 再次有界, 双保险
        # [修正 A] gamma 为固定常数, 不做学习 -> 不存在"强度梯度断裂"
        return sent_kv * (1.0 + self.scale_gamma * mod)

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                spatial_features_2d: (B, C, H, W)
                text_sentence_features: (B, N_s, D_s) or None
                text_token_features:    (B, N_s, L, D_w) or None
                num_orig_gt:            (B,) int64, 每帧原始有效 GT 数目 (可选)
                gt_boxes_2d_h:          (B, N) 每个 GT 的 2D 像素框高度 (方案 D)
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
        lidar_seq = self.lidar_proj(lidar_seq)  # (B, Hs*Ws, d_model)

        # =============== 方案三: 选择 Top-K 前景位置作为 Query ===============
        # topk_idx: (B, K) long, 若不启用则为None
        topk_idx = None
        if self.use_topk_sparse:
            # 用当前投影后的 d_model 特征预测前景 logits
            feat_lr = lidar_seq.transpose(1, 2).reshape(B, self.d_model, Hs, Ws)
            fg_logits = self.fg_head(feat_lr).squeeze(1)  # (B, Hs, Ws)
            fg_flat = fg_logits.flatten(1)  # (B, Hs*Ws)

            # ---- 前景辅助 loss (仅训练) ----
            if self.training and 'gt_boxes' in batch_dict:
                pcr = batch_dict.get('point_cloud_range', None)
                if pcr is None:
                    # 从 dataset 拿:兜底逻辑—— OpenPCDet 通常把 point_cloud_range 放在 dataset 里
                    # 允许通过 batch_dict 显式传入,否则跳过 loss (但一般都会有)
                    pcr = getattr(self, '_point_cloud_range', None)
                if pcr is not None:
                    with torch.no_grad():
                        fg_target, fg_weight_map = self._build_fg_target(
                            batch_dict['gt_boxes'], Hs, Ws, pcr, num_orig_gt=num_orig_gt,
                            class_pos_weight=self.fg_class_pos_weight
                        )  # (B, Hs, Ws), (B, Hs, Ws) or None
                    fg_target_flat = fg_target.flatten(1)  # (B, Hs*Ws)
                    if fg_weight_map is not None:
                        # 按类别的逐 cell 正样本权重(只对 y=1 的 cell 生效)
                        pos_w = fg_weight_map.flatten(1).to(dtype=bev.dtype)  # (B, Hs*Ws)
                    else:
                        pos_w = torch.tensor(self.fg_pos_weight, device=bev.device, dtype=bev.dtype)
                    fg_loss = F.binary_cross_entropy_with_logits(
                        fg_flat, fg_target_flat, pos_weight=pos_w
                    )
                    batch_dict['topk_fg_loss'] = fg_loss * self.fg_loss_weight

            # ---- 选 Top-K ----
            # 保证 K 不超过总位置数
            k = min(self.topk, L_bev)
            # 用 detach 避免让 top-k 选择本身的梯度污染融合分支——梯度只从 attn 输出流回 Q
            fg_score = fg_flat.detach()
            topk_idx = fg_score.topk(k, dim=1).indices  # (B, K)

            # gather 出 Top-K Query
            idx_expand = topk_idx.unsqueeze(-1).expand(-1, -1, self.d_model)
            q_seq = torch.gather(lidar_seq, dim=1, index=idx_expand)  # (B, K, d_model)
        else:
            q_seq = lidar_seq# 全部 (B, Hs*Ws, d_model)

        # -------- 1. Sentence Cross-Attn --------
        sent_feat, sent_pad_mask = self._prepare_sentence(text_sent, num_orig_gt)
        sent_kv = self.sent_proj(sent_feat)  # (B, N_s, d_model)
        # 方案 D: 按像素尺度调制句子特征 (初始为恒等映射, 不改变基线行为)
        if self.scale_text_enabled:
            sent_kv = self._apply_scale_text(sent_kv, sent_pad_mask, batch_dict, num_orig_gt)
        sent_out, _ = _mha(
            self.sent_cross_attn,
            query=q_seq, key=sent_kv, value=sent_kv, key_padding_mask=sent_pad_mask
        )
        q_seq = self.sent_norm(q_seq + sent_out)

        # -------- 2. LiDAR FFN 增强（替代self-attn，避免 O(HW^2) OOM） --------
        self_out = self.self_ffn(q_seq)
        q_seq = self.self_norm(q_seq + self_out)

        # -------- 3~5. Word 分支 --------
        if self.use_word and text_word is not None:
            word_flat, word_pad_mask = self._prepare_words(text_word, num_orig_gt)  # (B, N_s*L, D_w)
            expect_dim = self.word_proj.in_features
            if word_flat.shape[-1] != expect_dim:
                # 数据实际维度与配置不符，跳过 word 分支（例如 pkl 用了不同 BERT）
                pass
            else:
                word_kv = self.word_proj(word_flat)                # (B, N_s*L, d_model)
                word_kv = word_kv + self.word_ffn(word_kv)         # FFN
                gate = self.word_gate(word_kv)                     # (B, N_s*L, d_model)
                word_kv = word_kv * gate                           # Gated Semantics

                word_out, _ = _mha(
                    self.word_cross_attn,
                    query=q_seq, key=word_kv, value=word_kv, key_padding_mask=word_pad_mask
                )
                word_out = self.word_norm(word_out)

                fuse_gate = self.fuse_gate(torch.cat([q_seq, word_out], dim=-1))  # (B, K/HW, d)
                fused = q_seq * fuse_gate + word_out * (1 - fuse_gate)
                fused = self.fuse_norm(fused + self.fuse_ffn(fused))
                q_seq = fused

        # =============== 方案三: scatter 回原位置 ===============
        if self.use_topk_sparse and topk_idx is not None:
            # 输出投影
            q_out = self.out_proj(q_seq)  # (B, K, C)
            # 只对 Top-K 位置施加增量，其余位置为 0
            full = bev_lr.new_zeros(B, L_bev, C)
            idx_expand_c = topk_idx.unsqueeze(-1).expand(-1, -1, C)
            full.scatter_(dim=1, index=idx_expand_c, src=q_out)
            out_seq = full  # (B, Hs*Ws, C)
            # 缓存 sparse fused (K, d_model) 供 alignment loss 使用: 仍存 lidar_seq (全序列, d_model)
            # 为了与旧接口兼容,把 lidar_seq (K 处已更新, 其余保留原值) 组合回来:
            fused_full = lidar_seq.clone()
            fused_full.scatter_(
                dim=1,
                index=topk_idx.unsqueeze(-1).expand(-1, -1, self.d_model),
                src=q_seq,
            )
            batch_dict['fused_bev_seq'] = fused_full  # (B, Hs*Ws, d_model)
        else:
            out_seq = self.out_proj(q_seq)  # (B, Hs*Ws, C)
            batch_dict['fused_bev_seq'] = q_seq  # (B, Hs*Ws, d_model)

        # === 创新点1: 类别原型对齐 loss ===
        # 让前景 cell 的融合特征向其 GT 类别的原型对齐、远离其他类别原型。
        # 用小目标(Cyc/Ped)的类别原型强化其语义, 弥补点云稀疏。
        if (self.training and self.proto_align_enabled
                and 'gt_boxes' in batch_dict):
            fused_seq = batch_dict['fused_bev_seq']  # (B, Hs*Ws, d_model)
            pcr = batch_dict.get('point_cloud_range', None)
            if pcr is None:
                pcr = getattr(self, '_point_cloud_range', None)
            if pcr is not None:
                with torch.no_grad():
                    cls_target = self._build_cls_target(
                        batch_dict['gt_boxes'], Hs, Ws, pcr, num_orig_gt=num_orig_gt
                    )  # (B, Hs, Ws) long, 0=bg
                cls_flat = cls_target.flatten(1)  # (B, Hs*Ws)
                fg_mask = cls_flat > 0  # 只在前景 cell 计算

                if fg_mask.any():
                    # 前景 cell 的特征
                    fg_feat = fused_seq[fg_mask]  # (N_fg, d_model)
                    # 归一化
                    fg_feat_n = F.normalize(fg_feat, dim=-1)
                    proto_n = F.normalize(self.class_proto, dim=-1)  # (3, d_model)

                    # 相似度: (N_fg, 3)
                    logits = fg_feat_n @ proto_n.t() / self.proto_align_temperature

                    # GT 类别 (1-based -> 0-based)
                    target = cls_flat[fg_mask] - 1  # (N_fg,), 0/1/2

                    # InfoNCE 对比损失: 正样本 = 其 GT 类别原型, 负样本 = 其他类别原型
                    proto_loss = F.cross_entropy(logits, target)
                    batch_dict['class_proto_loss'] = proto_loss * self.proto_align_loss_weight

        # === v5 方向C: 文本辅助分类 loss ===
        # 在 fused_bev_seq (d_model) 上加分类头, 强制融合特征包含"类别可分性"
        if (self.training and self.text_cls_head is not None
                and self.text_cls_loss_weight > 0
                and 'gt_boxes' in batch_dict):
            fused_seq = batch_dict['fused_bev_seq']  # (B, Hs*Ws, d_model)
            cls_logits = self.text_cls_head(fused_seq)  # (B, Hs*Ws, num_cls)
            pcr = batch_dict.get('point_cloud_range', None)
            if pcr is None:
                pcr = getattr(self, '_point_cloud_range', None)
            if pcr is not None:
                with torch.no_grad():
                    cls_target = self._build_cls_target(
                        batch_dict['gt_boxes'], Hs, Ws, pcr, num_orig_gt=num_orig_gt
                    )  # (B, Hs, Ws) long, 0=bg
                cls_target_flat = cls_target.flatten(1)  # (B, Hs*Ws)
                # 只在前景 cell 计算 loss (0=背景跳过)
                fg_mask = cls_target_flat > 0
                if fg_mask.any():
                    logits_fg = cls_logits[fg_mask]  # (N_fg, num_cls)
                    # target 是 1-based (1/2/3), 转成 0-based (0/1/2) 供 CE 使用
                    target_fg = cls_target_flat[fg_mask] - 1  # (N_fg,)
                    if self.text_cls_class_weight is not None:
                        weight_t = torch.tensor(
                            self.text_cls_class_weight, device=fused_seq.device,
                            dtype=fused_seq.dtype
                        )
                        cls_loss = F.cross_entropy(logits_fg, target_fg, weight=weight_t)
                    else:
                        cls_loss = F.cross_entropy(logits_fg, target_fg)
                    batch_dict['text_cls_loss'] = cls_loss * self.text_cls_loss_weight

        # (B, C, Hs, Ws)
        out = out_seq.transpose(1, 2).reshape(B, C, Hs, Ws)
        # 上采样回原分辨率
        if s > 1:
            out = F.interpolate(out, size=(H + (s - H % s) % s, W + (s - W % s) % s),
                                mode='bilinear', align_corners=False)
            # 裁剪掉 padding
            out = out[:, :, :H, :W]

        # 残差连接（稳定训练）
        batch_dict['spatial_features_2d'] = bev + out
        return batch_dict
