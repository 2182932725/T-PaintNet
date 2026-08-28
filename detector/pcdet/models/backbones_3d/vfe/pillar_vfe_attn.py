import torch
import torch.nn as nn
import torch.nn.functional as F
from .vfe_template import VFETemplate


# ===============================
# 🔹 PFN Layer: 点 -> voxel 特征
# ===============================
class PFNLayer(nn.Module):
    def __init__(self, 
                 in_channels, 
                 out_channels, 
                 use_norm=True, 
                 last_layer=False):
        super().__init__()
        self.last_vfe = last_layer
        self.use_norm = use_norm
        if not self.last_vfe:
            out_channels = out_channels // 2

        self.linear = nn.Linear(in_channels, out_channels, bias=not use_norm)
        self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01) if use_norm else None
        self.part = 50000

    def forward(self, inputs):
        # Linear
        if inputs.shape[0] > self.part:
            num_parts = inputs.shape[0] // self.part
            parts = [self.linear(inputs[i*self.part:(i+1)*self.part]) 
                     for i in range(num_parts+1)]
            x = torch.cat(parts, dim=0)
        else:
            x = self.linear(inputs)

        # BN + ReLU
        if self.use_norm:
            x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = F.relu(x)

        # 聚合
        x_max = torch.max(x, dim=1, keepdim=True)[0]
        if self.last_vfe:
            return x_max
        else:
            x_repeat = x_max.repeat(1, inputs.shape[1], 1)
            return torch.cat([x, x_repeat], dim=2)



class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads)

    def forward(self, x):
        # 输入 x: [num_voxels, seq_len, dim] -> 这里 seq_len 可以看做是 voxel 数量
        # 注意力计算（Query, Key, Value）
          # 输入 x: [batch, seq_len, dim]
        # 旧版本 MultiheadAttention 需要输入: [seq_len, batch, dim]
        x = x.permute(1, 0, 2)  # [seq_len, batch, dim]
        attn_output, attn_weights = self.attn(x, x, x)
        attn_output = attn_output.permute(1, 0, 2)  # 再转回来 [batch, seq_len, dim]
        return attn_output
    

class WordCrossAttention(nn.Module):
    def __init__(self, dim_voxel, dim_word, dim_hidden):
        super().__init__()
        self.query_proj = nn.Linear(dim_voxel, dim_hidden)
        self.key_proj = nn.Linear(dim_word, dim_hidden)
        self.value_proj = nn.Linear(dim_word, dim_hidden)
        self.out_proj = nn.Linear(dim_voxel + dim_hidden, dim_voxel)


    def forward(self, voxel_feats, word_feats):
        """
        voxel_feats: [N, C]
        word_feats:  [B, L, D] 每帧文本的所有 token 特征
        """


        # 取出当前 batch 的平均词特征或 cross attention
        # 这里可以做一个跨模态注意力
        Q = self.query_proj(voxel_feats)     # [N, H]
        K = self.key_proj(word_feats.mean(dim=1))  # [B, H]
        V = self.value_proj(word_feats.mean(dim=1))

        attn = torch.softmax(torch.matmul(Q, K.T) / (Q.shape[-1] ** 0.5), dim=-1)
        fused = torch.matmul(attn, V)  # [N, H]

        combined = torch.cat([voxel_feats, fused], dim=-1)
        out = self.out_proj(combined)
        return out

class SemanticGating(nn.Module):
    def __init__(self, dim_voxel, dim_text, hidden_dim=128):
        super().__init__()

        self.gate_net = nn.Sequential(
            nn.Linear(dim_voxel + dim_text, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, dim_voxel),
            nn.Sigmoid()
        )

    def forward(self, voxel_feat, text_feat):
        """
        voxel_feat: [N, C]
        text_feat:  [N, C]  (已经对齐并映射到 voxel 维度)
        """
        gate_input = torch.cat([voxel_feat, text_feat], dim=-1)
        gate = self.gate_net(gate_input)      # [N, C] in (0,1)

        fused = voxel_feat + gate * text_feat
        return fused, gate




class DensityAwareGate(nn.Module):
    """方向一：点密度感知的特征门控 (自适应体素精神).

    动机：小目标（Pedestrian/Cyclist）在固定 VOXEL_SIZE 下，其 voxel 往往只含 1~5 个点，
    经过 PFN max-pooling 后特征被大量零填充稀释，容易被大目标淹没。
    这里根据每个 voxel 的实际点密度，用可学习网络对 pillar 特征做通道级自适应缩放：
      稀疏 voxel（点少）-> 特征被放大，保留小目标信息；
      稠密 voxel（点多）-> 保持/轻微抑制，避免大目标过热。

    公式（对每个通道 c）：
        log_density = log(num_points / max_points_per_voxel + eps)   # [N]
        scale_c = 1 + tanh(MLP(log_density)_c)                        # [N, C], 范围 (0, 2)
        feats = feats * scale_c

    config（VFE 下）:
        DENSITY_AWARE:
            ENABLED: True
            MAX_POINTS_PER_VOXEL: 32
    """
    def __init__(self, channels, max_points_per_voxel=32):
        super().__init__()
        self.max_points = max_points_per_voxel
        self.fc1 = nn.Linear(1, channels)
        self.fc2 = nn.Linear(channels, channels)
        self.act = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, feats, voxel_num_points):
        """
        feats: [N, C]             # pillar 特征 (PFN 输出, 已 squeeze)
        voxel_num_points: [N]     # 每个 voxel 的实际点数
        """
        density = voxel_num_points.float() / self.max_points            # [N], 0~1
        log_density = torch.log(density + 1e-6).unsqueeze(-1)           # [N, 1]
        h = self.act(self.fc1(log_density))
        h = self.fc2(h)                                                 # [N, C]
        scale = 1.0 + self.tanh(h)                                      # [N, C], 范围 (0, 2)
        return feats * scale


# =========================================
# 🔹 注意力模块：Voxel ↔ Text 对齐
# =========================================
class TextVoxelAttention(nn.Module):
    def __init__(self, dim_voxel, dim_text, dim_hidden):
        super().__init__()
        self.query_proj = nn.Linear(dim_voxel, dim_hidden)
        self.key_proj = nn.Linear(dim_text, dim_hidden)
        self.value_proj = nn.Linear(dim_text, dim_hidden)
        self.out_proj = nn.Linear(dim_voxel + dim_hidden, dim_voxel)
        
        # 自注意力部分
        self.self_attention = SelfAttention(dim=dim_voxel)

    def forward(self, voxel_feats, text_feats):
        """
        voxel_feats: [N, C]
        text_feats:  [B, D] 或 [N, D]（每个 voxel 匹配到的文本）
        """
        Q = self.query_proj(voxel_feats)  # [N, H]
        K = self.key_proj(text_feats)     # [N, H] or broadcast
        V = self.value_proj(text_feats)   # [N, H]

        # === 注意力计算（点积注意力） ===
        attn = torch.softmax(torch.sum(Q * K, dim=-1, keepdim=True) / (Q.shape[-1] ** 0.5), dim=0)
        fused = attn * V  # [N, H]

        # 拼接原始 voxel 特征
        combined = torch.cat([voxel_feats, fused], dim=-1)
                # 交叉注意力输出
        cross_attn_output = self.out_proj(combined)

        # 加入自注意力
        self_attn_output = self.self_attention(cross_attn_output.unsqueeze(1))
        return self_attn_output.squeeze(1)  # [N, C + H] 输出与输入大小一致
        # return cross_attn_output.squeeze(1)  # [N, C]


# =========================================
# 🔹 PillarVFE: 加入 Text-Attention 融合
# =========================================
class PillarVFE(VFETemplate):
    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range):
        super().__init__(model_cfg=model_cfg)

        # 基本设置
        self.use_norm = model_cfg.USE_NORM
        self.with_distance = model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = model_cfg.USE_ABSLOTE_XYZ

        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        # PFN 层堆叠
        num_filters = [num_point_features] + list(model_cfg.NUM_FILTERS)
        self.pfn_layers = nn.ModuleList([
            PFNLayer(num_filters[i], num_filters[i+1], self.use_norm, last_layer=(i == len(num_filters)-2))
            for i in range(len(num_filters)-1)
        ])

        # 几何参数
        self.voxel_x, self.voxel_y, self.voxel_z = voxel_size
        self.point_cloud_range = point_cloud_range
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        # === 文本注意力模块 ===
        self.text_voxel_attn = TextVoxelAttention(
            dim_voxel=num_filters[-1],
            dim_text=384,       # BERT 特征维度
            dim_hidden=128
        )

        #词注意力模块
        self.word_cross_attn = WordCrossAttention(
            dim_voxel=num_filters[-1],
            dim_word=768,   # BERT token feature dim
            dim_hidden=128
        )

        # 语义门控融合模块
        self.semantic_gate = SemanticGating(
            dim_voxel=num_filters[-1],
            dim_text=num_filters[-1],   # 注意：text 已经被投影到 voxel dim
            hidden_dim=128
        )

        # === 方向一：密度感知 VFE 门控 ===
        density_cfg = model_cfg.get('DENSITY_AWARE', None)
        self.density_gate = None
        if density_cfg is not None and density_cfg.get('ENABLED', False):
            self.density_gate = DensityAwareGate(
                channels=num_filters[-1],
                max_points_per_voxel=density_cfg.get('MAX_POINTS_PER_VOXEL', 32)
            )
            print(f"[PillarVFE] DensityAwareGate enabled, max_points={density_cfg.get('MAX_POINTS_PER_VOXEL', 32)}")


    def get_output_feature_dim(self):
        return self.pfn_layers[-1].linear.out_features

    def get_paddings_indicator(self, actual_num, max_num, axis=0):
        actual_num = torch.unsqueeze(actual_num, axis + 1)
        max_num = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(
            [1 if i != axis + 1 else -1 for i in range(len(actual_num.shape))]
        )
        return (actual_num.int() > max_num)

    # === voxel -> center ===
    def get_voxel_centers(self, coords):
        centers = torch.zeros((coords.shape[0], 3), device=coords.device)
        centers[:, 0] = coords[:, 3].float() * self.voxel_x + self.x_offset
        centers[:, 1] = coords[:, 2].float() * self.voxel_y + self.y_offset
        centers[:, 2] = coords[:, 1].float() * self.voxel_z + self.z_offset
        return centers


    def assign_text_to_voxels(self, batch_dict, coords, voxel_size, point_cloud_range):
        """
        为每个 voxel 分配对应最近目标的文本特征（目标框和文本对齐）。
        输入:
            batch_dict: 包含 'gt_boxes' 和 'text_features'
            coords: voxel 坐标
            voxel_size: voxel 尺寸
            point_cloud_range: 点云范围
        返回:
            voxel_text_feats: 每个 voxel 对应的文本特征
        """
        # 获取每一帧的目标框与文本特征
        gt_boxes = batch_dict['gt_boxes']  # [B, N, 7] (每帧目标框)
        text_feats = batch_dict['text_sentence_features']  # [B, max_gt, D] (每帧目标对应的文本特征)
        
        # 获取 batch_size
        batch_size = len(gt_boxes)
        voxel_text_feats = []

        for b in range(batch_size):
            # 获取当前帧的目标框和文本特征
            current_gt_boxes = gt_boxes[b]  # [N, 7] (N个目标框，每个目标框有7个参数)
            current_text_feats = text_feats[b]  # [N, D] (N个目标的文本特征)
            
            # 获取当前帧的 voxel 坐标
            cur_coords = coords[coords[:, 0] == b]  # [num_voxels_b, 4] (该帧的所有 voxel 坐标)
            num_voxels_b = cur_coords.shape[0]
            
            # 如果当前帧没有目标框，跳过
            if current_gt_boxes.shape[0] == 0:
                voxel_text_feats.append(torch.zeros((num_voxels_b, current_text_feats.shape[1]), device=coords.device))
                continue

            # 计算每个 voxel 的中心位置
            centers = self.get_voxel_centers(cur_coords)  # [num_voxels_b, 3]
            box_centers = current_gt_boxes[:, :3]  # [N, 3] (目标框的中心点)

            # 计算 voxel 中心与每个目标框的距离
            dist = torch.cdist(centers, box_centers)  # [num_voxels_b, N] (每个 voxel 到每个目标框的距离)
            
            # 对于每个 voxel 选择与之距离最近的目标框
            min_idx = torch.argmin(dist, dim=1)  # [num_voxels_b] (每个 voxel 选择距离最近的目标框索引)

            # 如果某个目标框没有对应的文本描述，使用默认文本（例如 "Unknown"）
            default_text_feat = torch.zeros(current_text_feats.shape[1], device=coords.device)

            # 获取对应的文本特征
            selected_text_feats = []
            for idx in min_idx:
                if idx < current_text_feats.shape[0]:
                    selected_text_feats.append(current_text_feats[idx])  # 选取最近目标框的文本
                else:
                    selected_text_feats.append(default_text_feat)  # 如果目标没有文本，使用默认文本

            # 将文本特征汇聚成 tensor
            voxel_text_feats.append(torch.stack(selected_text_feats, dim=0))  # [num_voxels_b, D]

        # 拼接所有帧的文本特征
        voxel_text_feats = torch.cat(voxel_text_feats, dim=0)  # [num_voxels, D]
        return voxel_text_feats



    # === forward ===
    def forward(self, batch_dict, **kwargs):
        voxel_features = batch_dict['voxels']
        voxel_num_points = batch_dict['voxel_num_points']
        coords = batch_dict['voxel_coords']

        voxel_size = self.model_cfg.get('VOXEL_SIZE', [0.16, 0.16, 4])
        point_cloud_range = self.model_cfg.get('POINT_CLOUD_RANGE', [0, -39.68, -3, 69.12, 39.68, 1])


        # === 基础 voxel 特征 ===
        points_mean = voxel_features[:, :, :3].sum(dim=1, keepdim=True) / voxel_num_points.type_as(voxel_features).view(-1, 1, 1)
        f_cluster = voxel_features[:, :, :3] - points_mean

        f_center = torch.zeros_like(voxel_features[:, :, :3])
        f_center[:, :, 0] = voxel_features[:, :, 0] - (coords[:, 3].unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = voxel_features[:, :, 1] - (coords[:, 2].unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = voxel_features[:, :, 2] - (coords[:, 1].unsqueeze(1) * self.voxel_z + self.z_offset)

        if self.use_absolute_xyz:
            features = [voxel_features, f_cluster, f_center]
        else:
            features = [voxel_features[..., 3:], f_cluster, f_center]

        if self.with_distance:
            points_dist = torch.norm(voxel_features[:, :, :3], 2, 2, keepdim=True)
            features.append(points_dist)

        features = torch.cat(features, dim=-1)
        mask = self.get_paddings_indicator(voxel_num_points, features.shape[1])
        features *= mask.unsqueeze(-1).type_as(voxel_features)

        # === PFN 层 ===
        for pfn in self.pfn_layers:
            features = pfn(features)
        features = features.squeeze(1)  # [num_voxels, C]

        # === 方向一：密度感知门控（对稀疏小目标 voxel 放大特征） ===
        if self.density_gate is not None:
            features = self.density_gate(features, voxel_num_points)

        # === 文本特征注意力融合 ===
        if 'text_sentence_features' in batch_dict:
            text_feats = batch_dict['text_sentence_features']  # [B, max_gt, D]
            coords = batch_dict['voxel_coords']       # [num_voxels, 4]
            batch_ids = coords[:, 0].long()

            # 每帧平均文本特征 [B, D]
            text_global = text_feats.mean(dim=1)
            text_for_voxels = text_global[batch_ids]  # [num_voxels, D]
             
            # 为每个 voxel 计算最近目标并选择其文本特征
            text_for_voxels = self.assign_text_to_voxels(batch_dict, coords, voxel_size, point_cloud_range)

            voxel_residual= features
            # 注意力融合
            features = self.text_voxel_attn(features, text_for_voxels)

            # 语义门控融合
            features, gate = self.semantic_gate(voxel_residual, features)

        # === 融合词级 token 特征 ===
        if 'text_token_features' in batch_dict:
            token_feats = batch_dict['text_token_features']  # [B, max_gt, max_len, D]
            # 取平均或拼接，这里采用平均每个目标的所有 token 特征
            token_mean = token_feats.mean(dim=2)  # [B, max_gt, D]
            token_global = token_mean.mean(dim=1) # [B, D]
            token_for_voxels = token_global[batch_ids]  # [num_voxels, D]
            features = self.word_cross_attn(features, token_for_voxels.unsqueeze(1))

        batch_dict['pillar_features'] = features
        return batch_dict
    


    
