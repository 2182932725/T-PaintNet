import torch
import torch.nn as nn
import torch.nn.functional as F

from .vfe_template import VFETemplate


# 点特征 -> voxel特征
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

        if self.use_norm:
            self.linear = nn.Linear(in_channels, out_channels, bias=False)
            self.norm = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)
        else:
            self.linear = nn.Linear(in_channels, out_channels, bias=True)

        self.part = 50000

    def forward(self, inputs):
        if inputs.shape[0] > self.part:
            # nn.Linear performs randomly when batch size is too large
            num_parts = inputs.shape[0] // self.part
            part_linear_out = [self.linear(inputs[num_part*self.part:(num_part+1)*self.part])
                               for num_part in range(num_parts+1)]
            x = torch.cat(part_linear_out, dim=0)
        else:
            x = self.linear(inputs)
        torch.backends.cudnn.enabled = False
        x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1) if self.use_norm else x
        torch.backends.cudnn.enabled = True
        x = F.relu(x)
        x_max = torch.max(x, dim=1, keepdim=True)[0]

        if self.last_vfe:
            return x_max
        else:
            x_repeat = x_max.repeat(1, inputs.shape[1], 1)
            x_concatenated = torch.cat([x, x_repeat], dim=2)
            return x_concatenated



class TextVoxelAttention(nn.Module):
    def __init__(self, dim_voxel, dim_text, dim_hidden):
        super().__init__()
        self.query_proj = nn.Linear(dim_voxel, dim_hidden)
        self.key_proj = nn.Linear(dim_text, dim_hidden)
        self.value_proj = nn.Linear(dim_text, dim_hidden)
        self.out_proj = nn.Linear(dim_voxel + dim_hidden, dim_voxel)

    def forward(self, voxel_feats, text_feats_voxel):
        """
        voxel_feats: [N, C]           # 每个体素的几何特征
        text_feats_voxel: [N, D]      # 每个体素对应的文本特征
        """
        Q = self.query_proj(voxel_feats)   # [N, H]
        K = self.key_proj(text_feats_voxel)  # [N, H]
        V = self.value_proj(text_feats_voxel)  # [N, H]

        # 注意力权重
        attn = torch.softmax((Q * K).sum(dim=-1, keepdim=True) / (Q.shape[-1] ** 0.5), dim=0)
        fused = attn * V  # [N, H]
        
        # 拼接原始 voxel 特征
        out = torch.cat([voxel_feats, fused], dim=-1)
        out = self.out_proj(out)
        return out




# 输出pillar特征
class PillarVFE(VFETemplate):
    def __init__(self, model_cfg, num_point_features, voxel_size, point_cloud_range):
        super().__init__(model_cfg=model_cfg)

        self.use_norm = self.model_cfg.USE_NORM
        self.with_distance = self.model_cfg.WITH_DISTANCE
        self.use_absolute_xyz = self.model_cfg.USE_ABSLOTE_XYZ
        num_point_features += 6 if self.use_absolute_xyz else 3
        if self.with_distance:
            num_point_features += 1

        self.num_filters = self.model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        num_filters = [num_point_features] + list(self.num_filters)

        pfn_layers = []
        for i in range(len(num_filters) - 1):
            in_filters = num_filters[i]
            out_filters = num_filters[i + 1]
            pfn_layers.append(
                PFNLayer(in_filters, out_filters, self.use_norm, last_layer=(i >= len(num_filters) - 2))
            )
        self.pfn_layers = nn.ModuleList(pfn_layers)

        self.voxel_x = voxel_size[0]
        self.voxel_y = voxel_size[1]
        self.voxel_z = voxel_size[2]

        self.point_cloud_range = point_cloud_range
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

        self.text_voxel_attn = TextVoxelAttention(dim_voxel=self.num_filters[-1], dim_text=384, dim_hidden=128)

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    def get_paddings_indicator(self, actual_num, max_num, axis=0):
        actual_num = torch.unsqueeze(actual_num, axis + 1)
        max_num_shape = [1] * len(actual_num.shape)
        max_num_shape[axis + 1] = -1
        max_num = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(max_num_shape)
        paddings_indicator = actual_num.int() > max_num
        return paddings_indicator
    
    
    def get_voxel_centers(self,coords, voxel_size, point_cloud_range):
        """
        将 voxel 索引坐标转换为实际 3D 空间中心坐标
        coords: [num_voxels, 4]  (batch_idx, z, y, x)
        """
        voxel_x, voxel_y, voxel_z = voxel_size
        x_offset = voxel_x / 2 + point_cloud_range[0]
        y_offset = voxel_y / 2 + point_cloud_range[1]
        z_offset = voxel_z / 2 + point_cloud_range[2]

        centers = torch.zeros((coords.shape[0], 3), device=coords.device)
        centers[:, 0] = coords[:, 3].float() * voxel_x + x_offset
        centers[:, 1] = coords[:, 2].float() * voxel_y + y_offset
        centers[:, 2] = coords[:, 1].float() * voxel_z + z_offset
        return centers  # [num_voxels, 3]


    def assign_text_to_voxels(self, batch_dict, coords, voxel_size, point_cloud_range):
        """
        根据 voxel 的中心位置，找到最近的目标框，并为该 voxel 分配对应的文本特征
        """
        batch_size = len(batch_dict['gt_boxes'])
        voxel_text_feats = []
        print(batch_size, "frames in batch")
        for b in range(batch_size):
            gt_boxes = batch_dict['gt_boxes'][b]        # [num_gt, 7]
            text_feats = batch_dict['text_features'][b] # [num_gt, D]
            print("frame_id",batch_dict["frame_id"])

            # 当前 batch 的 voxel
            mask = coords[:, 0] == b
            cur_coords = coords[mask]  # [num_voxels_this_frame, 4]
            if cur_coords.shape[0] == 0:
                continue

            # === 计算 voxel 的实际中心坐标 ===
            x_min, y_min, z_min = point_cloud_range[:3]
            voxel_centers = torch.zeros((cur_coords.shape[0], 3), device=text_feats.device)
            voxel_centers[:, 0] = cur_coords[:, 3].float() * voxel_size[0] + x_min + voxel_size[0] / 2
            voxel_centers[:, 1] = cur_coords[:, 2].float() * voxel_size[1] + y_min + voxel_size[1] / 2
            voxel_centers[:, 2] = cur_coords[:, 1].float() * voxel_size[2] + z_min + voxel_size[2] / 2

            num_voxels = voxel_centers.shape[0]
            num_gt = gt_boxes.shape[0]
            D = text_feats.shape[1]
            print("gtboxes shape:", gt_boxes.shape)
            print("num_voxels:", num_voxels, "num_gt:", num_gt, "text_feat_dim:", D)

            if num_gt == 0:
                voxel_text_feats.append(torch.zeros((num_voxels, D), device=text_feats.device))
                continue

            # === 计算 voxel 到每个目标的欧式距离 ===
            box_centers = gt_boxes[:, :3]  # [num_gt, 3]
            dist = torch.cdist(voxel_centers, box_centers)  # [num_voxels, num_gt]
            min_idx = torch.argmin(dist, dim=1)             # [num_voxels]
            print("min_idx range: ", min_idx)
            print(" max:", min_idx.max().item(), " num_gt:", num_gt)
            print("text_feats shape:", text_feats.shape)

            # === 按照最近目标的索引取文本特征 ===
            assigned_text_feats = text_feats[min_idx]       # [num_voxels, D]
            voxel_text_feats.append(assigned_text_feats)

        # 拼接所有 batch 的 voxel 文本特征
        voxel_text_feats = torch.cat(voxel_text_feats, dim=0)
        return voxel_text_feats
    # def assign_text_to_voxels(self, batch_dict, coords, voxel_size, point_cloud_range):
    #     """
    #     为每个 voxel 分配对应最近目标的文本特征（稳健实现，避免 GPU 索引错误）
    #     输入:
    #     batch_dict['gt_boxes']      : list of tensors, 每帧 [num_gt, 7]
    #     batch_dict['text_features'] : list of tensors, 每帧 [num_gt, D]
    #     coords                      : tensor [num_voxels, 4] (batch_idx, z, y, x)
    #     voxel_size                  : (vx, vy, vz)
    #     point_cloud_range           : [x_min, y_min, z_min, x_max, y_max, z_max]
    #     返回:
    #     voxel_text_feats : tensor [num_voxels, D] (按 coords 顺序)
    #     """
    #     device = coords.device
    #     coords = coords.long().to(device)

    #     batch_size = len(batch_dict['gt_boxes'])
    #     all_voxel_text_feats = []
    #     # 先拿出 coords 中哪些 batch 存在 voxel —— 在 CPU 上安全判断
    #     unique_batch_ids = coords[:, 0].unique().cpu().tolist()

    #     # iterate per frame index 0..batch_size-1
    #     for b in range(batch_size):
    #         # 如果该帧在 coords 中没有 voxel，则跳过（后续保持顺序）
    #         if b not in unique_batch_ids:
    #             continue

    #         # 取出该帧的 gt_boxes / text_feats，保证在同一 device
    #         gt_boxes = batch_dict['gt_boxes'][b]
    #         text_feats = batch_dict['text_features'][b]

    #         # 如果 gt_boxes 或 text_feats 是 numpy，转成 tensor
    #         if not torch.is_tensor(gt_boxes):
    #             gt_boxes = torch.from_numpy(gt_boxes).to(device)
    #         else:
    #             gt_boxes = gt_boxes.to(device)

    #         if not torch.is_tensor(text_feats):
    #             text_feats = torch.from_numpy(text_feats).to(device)
    #         else:
    #             text_feats = text_feats.to(device)

    #         # 取出该帧对应的 voxel coords
    #         mask = (coords[:, 0] == b)
    #         # mask 在 coords.device，且为 bool
    #         mask = mask.bool().to(device)
    #         cur_coords = coords[mask]  # [num_voxels_b, 4]
    #         num_voxels_b = cur_coords.shape[0]
    #         if num_voxels_b == 0:
    #             continue

    #         # 计算 voxel 中心点（物理坐标）
    #         x_min, y_min, z_min = point_cloud_range[0], point_cloud_range[1], point_cloud_range[2]
    #         vx, vy, vz = voxel_size
    #         # 注意：cur_coords 列顺序假定为 [batch, z, y, x]
    #         centers = torch.zeros((num_voxels_b, 3), device=device, dtype=torch.float)
    #         centers[:, 0] = cur_coords[:, 3].float() * vx + x_min + vx / 2.0
    #         centers[:, 1] = cur_coords[:, 2].float() * vy + y_min + vy / 2.0
    #         centers[:, 2] = cur_coords[:, 1].float() * vz + z_min + vz / 2.0

    #         # 若该帧没有 gt_boxes（num_gt==0），返回全 0 文本特征
    #         num_gt = 0 if gt_boxes.numel() == 0 else gt_boxes.shape[0]
    #         D = 0 if text_feats.numel() == 0 else text_feats.shape[1]
    #         if num_gt == 0 or D == 0:
    #             # 返回 zeros (num_voxels_b, D)；若 D==0，填成 1 dim 0
    #             if D == 0:
    #                 all_voxel_text_feats.append(torch.zeros((num_voxels_b, 0), device=device))
    #             else:
    #                 all_voxel_text_feats.append(torch.zeros((num_voxels_b, D), device=device))
    #             continue

    #         # 确保 gt_boxes 在 device，并取其中心
    #         gt_boxes = gt_boxes.to(device).float()
    #         # 通常 box center 就是 gt_boxes[:, :3]
    #         box_centers = gt_boxes[:, :3].float()  # [num_gt, 3]

    #         # 计算距离矩阵并选最小索引（cdist 在 GPU 上可用）
    #         # 捕获可能的异常（防止 CUDA assert 未同步）
    #         try:
    #             dist = torch.cdist(centers, box_centers)  # [num_voxels_b, num_gt]
    #         except RuntimeError as e:
    #             # 把关键 diagnostics 打印到 stdout，方便排查
    #             print("[assign_text_to_voxels] torch.cdist failed:", e)
    #             print(" centers.shape:", centers.shape, " box_centers.shape:", box_centers.shape)
    #             # 将异常抛出，使调试更明确
    #             raise

    #         min_idx = torch.argmin(dist, dim=1)  # [num_voxels_b]

    #         # === 按最近目标的索引取文本特征 ===
    #         if (min_idx < 0).any() or (min_idx >= num_gt).any():
    #             print(f"[Error] Frame {b} min_idx 超出范围! min={min_idx.min().item()}, max={min_idx.max().item()}, num_gt={num_gt}")
    #             print(f"text_feats.shape: {text_feats.shape}, gt_boxes.shape: {gt_boxes.shape}, dist.shape: {dist.shape}")
    #             print(f"coords shape: {coords.shape}, cur_coords shape: {cur_coords.shape}")
    #             raise RuntimeError("Index out of bounds in assign_text_to_voxels")
    #         # clamp 防止极端越界（保险）
    #         min_idx = min_idx.clamp(min=0, max=num_gt - 1)

    #         # 从 text_feats 中选取（text_feats 在 device）
            
    #         assigned = text_feats[min_idx]  # [num_voxels_b, D]
            
    #         all_voxel_text_feats.append(assigned)

    #     # 现在需要按 coords 的原顺序输出 per-voxel 文本特征
    #     if len(all_voxel_text_feats) == 0:
    #         # 没有任何 voxel（极端情况）
    #         return torch.zeros((0, 0), device=device)

    #     # cat 按顺序已经是按 coords 中 batch_id 顺序拼接（因为我们以 coords unique 的顺序遍历）
    #     voxel_text_feats = torch.cat(all_voxel_text_feats, dim=0)  # [num_voxels_total, D]
    #     # 最后保证 voxel_text_feats 与 coords 的 num_voxels 数量一致
    #     if voxel_text_feats.shape[0] != coords.shape[0]:
    #         # 有时 coords 包含一些 batch 没有 voxel 的索引位置被跳过，上面拼接的长度 < coords 总数
    #         # 我们需要构建跟 coords 对应的输出：对没有 voxel 的那一行不会有对应输出，所以这里做一个简单对齐
    #         # 但在通常流程中，voxel_text_feats.shape[0] 应等于 coords.shape[0]（因为我们只跳过没有 voxel 的 frame）
    #         # 若不一致，抛出错误以便调试
    #         raise RuntimeError(f"[assign_text_to_voxels] mismatch lengths: voxel_text_feats={voxel_text_feats.shape[0]} coords={coords.shape[0]}")

    #     return voxel_text_feats





    def forward(self, batch_dict, **kwargs):
  
        voxel_features, voxel_num_points, coords = batch_dict['voxels'], batch_dict['voxel_num_points'], batch_dict['voxel_coords']
        points_mean = voxel_features[:, :, :3].sum(dim=1, keepdim=True) / voxel_num_points.type_as(voxel_features).view(-1, 1, 1)
        f_cluster = voxel_features[:, :, :3] - points_mean

        f_center = torch.zeros_like(voxel_features[:, :, :3])
        f_center[:, :, 0] = voxel_features[:, :, 0] - (coords[:, 3].to(voxel_features.dtype).unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = voxel_features[:, :, 1] - (coords[:, 2].to(voxel_features.dtype).unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = voxel_features[:, :, 2] - (coords[:, 1].to(voxel_features.dtype).unsqueeze(1) * self.voxel_z + self.z_offset)

        if self.use_absolute_xyz:
            features = [voxel_features, f_cluster, f_center]
        else:
            features = [voxel_features[..., 3:], f_cluster, f_center]

        if self.with_distance:
            points_dist = torch.norm(voxel_features[:, :, :3], 2, 2, keepdim=True)
            features.append(points_dist)
        features = torch.cat(features, dim=-1)

        voxel_count = features.shape[1]
        mask = self.get_paddings_indicator(voxel_num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(voxel_features)
        features *= mask
        for pfn in self.pfn_layers:
            features = pfn(features)
        features = features.squeeze()


            # === ✅ 文本特征融合 ===
        # if 'text_features' in batch_dict:
        #     text_feats = batch_dict['text_features']  # [num_obj, D]
        #     text_global = text_feats.mean(dim=0, keepdim=True)  # [1, D]
        #     text_global = text_global.repeat(features.shape[0], 1)  # broadcast
        #     features = torch.cat([features, text_global], dim=1)

        # === ✅ 帧级（全局）文本特征融合 ===
        if 'text_features' in batch_dict:
            text_feats = batch_dict['text_features']  # [B, max_gt, D]
            coords = batch_dict['voxel_coords']       # [num_voxels, 4]
            batch_ids = coords[:, 0].long()
            B, max_gt, D = text_feats.shape

            # 每帧平均文本特征 -> [B, D]
            text_global = text_feats.mean(dim=1)
            text_global = text_global[batch_ids]  # [num_voxels, D]

            # 拼接到 voxel 特征
            features = self.text_voxel_attn(features, text_global)


        # # === ✅ 目标级文本特征融合 ===
        # if 'text_features' in batch_dict and 'gt_boxes' in batch_dict:
        #     text_feats_voxel = self.assign_text_to_voxels(
        #         batch_dict,
        #         coords=batch_dict['voxel_coords'],
        #         voxel_size=(self.voxel_x, self.voxel_y, self.voxel_z),
        #         point_cloud_range=self.point_cloud_range
        #     )
        #     # 拼接 voxel 特征和匹配到的文本特征
        #     features = torch.cat([features, text_feats_voxel], dim=-1)


        batch_dict['pillar_features'] = features
        return batch_dict
