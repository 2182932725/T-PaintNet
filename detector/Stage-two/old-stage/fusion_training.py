import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import clip
import numpy as np
import json
import random
from pathlib import Path
from tqdm import tqdm
import logging
from typing import Dict, List, Tuple, Optional

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ReferDataset(Dataset):
    """
    用于加载refer-kitti数据集的Dataset类
    数据格式应该包含：
    - point_cloud_path: 点云文件路径
    - text_description: 文本描述
    - target_box: 目标框 [x,y,z,dx,dy,dz,heading]
    - scene_boxes: 场景中所有检测到的框
    """
    
    def __init__(self, data_file: str, model, cfg, clip_model, device):
        """
        Args:
            data_file: JSON文件路径，包含训练数据
            model: 预训练的PointPainting模型
            cfg: 配置文件
            clip_model: CLIP模型
            device: 设备
        """
        self.device = device
        self.model = model
        self.cfg = cfg
        self.clip_model = clip_model
        
        # 加载数据
        with open(data_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        logger.info(f"Loaded {len(self.data)} training samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        
        # 加载点云并进行检测
        point_cloud_path = sample['point_cloud_path']
        text_description = sample['text_description']
        target_box = torch.tensor(sample['target_box'], dtype=torch.float32)
        
        # 使用PointPainting模型进行检测
        with torch.no_grad():
            # 这里需要根据您的数据加载方式调整
            data_dict = self._load_point_cloud(point_cloud_path)
            pred_dicts, _ = self.model.forward(data_dict)
            
            # 提取特征
            global_feat = data_dict['spatial_features_2d']  # [1, C, H, W]
            pred_boxes = pred_dicts[0]['pred_boxes']  # [N, 7]
            pred_scores = pred_dicts[0]['pred_scores']  # [N]
            
            # 提取候选框特征
            from your_dataset_file import extract_proposal_features_from_cfg
            pooled_feat = extract_proposal_features_from_cfg(
                global_feat, pred_boxes, self.cfg, out_size=(7,7)
            )  # [N, C]
        
        # 编码文本
        with torch.no_grad():
            text_token = clip.tokenize([text_description]).to(self.device)
            text_feat = self.clip_model.encode_text(text_token)  # [1, 512]
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        
        # 计算正样本标签（与目标框IoU最高的候选框）
        target_label = self._compute_target_label(pred_boxes, target_box)
        
        return {
            'pooled_feat': pooled_feat,  # [N, C]
            'global_feat': global_feat.mean(dim=[2,3]).squeeze(0),  # [C]
            'text_feat': text_feat.squeeze(0),  # [512]
            'pred_boxes': pred_boxes,  # [N, 7]
            'pred_scores': pred_scores,  # [N]
            'target_label': target_label,  # int, 目标框索引
            'text_description': text_description
        }
    
    def _load_point_cloud(self, path):
        """加载点云数据，需要根据您的具体实现调整"""
        # 这里需要实现点云加载逻辑
        # 返回format好的data_dict用于模型推理
        pass
    
    def _compute_target_label(self, pred_boxes, target_box):
        """计算目标标签（IoU最高的候选框）"""
        if len(pred_boxes) == 0:
            return -1
        
        # 计算3D IoU（这里简化为中心距离）
        distances = torch.norm(pred_boxes[:, :3] - target_box[:3], dim=1)
        return distances.argmin().item()


class ContrastiveLoss(nn.Module):
    """对比学习损失函数"""
    
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, fused_features, text_features, target_labels):
        """
        Args:
            fused_features: [N, D] 融合后的视觉特征
            text_features: [D] 文本特征
            target_labels: [1] 目标框索引
        """
        # 归一化
        fused_features = F.normalize(fused_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # 计算相似度矩阵
        similarities = torch.matmul(fused_features, text_features) / self.temperature  # [N]
        
        # 创建标签（只有目标框为正样本）
        labels = torch.zeros(len(similarities), device=similarities.device)
        if target_labels >= 0 and target_labels < len(similarities):
            labels[target_labels] = 1
        
        # 使用交叉熵损失
        loss = F.cross_entropy(similarities.unsqueeze(0), target_labels.unsqueeze(0).long())
        
        return loss


class RankingLoss(nn.Module):
    """排序损失函数"""
    
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin
    
    def forward(self, fused_features, text_features, target_labels):
        """
        Args:
            fused_features: [N, D] 融合后的视觉特征
            text_features: [D] 文本特征
            target_labels: int 目标框索引
        """
        if target_labels < 0 or target_labels >= len(fused_features):
            return torch.tensor(0.0, device=fused_features.device, requires_grad=True)
        
        # 计算相似度
        similarities = F.cosine_similarity(fused_features, text_features.unsqueeze(0), dim=-1)
        
        # 正样本相似度
        pos_sim = similarities[target_labels]
        
        # 负样本相似度
        neg_mask = torch.ones(len(similarities), dtype=torch.bool, device=similarities.device)
        neg_mask[target_labels] = False
        neg_sims = similarities[neg_mask]
        
        if len(neg_sims) == 0:
            return torch.tensor(0.0, device=fused_features.device, requires_grad=True)
        
        # 计算ranking loss
        losses = torch.clamp(self.margin - pos_sim + neg_sims, min=0)
        return losses.mean()


def train_fusion_model(
    train_dataset: ReferDataset,
    val_dataset: Optional[ReferDataset],
    fusion_model: nn.Module,
    num_epochs: int = 50,
    batch_size: int = 1,  # 由于每个样本的候选框数量不同，通常batch_size=1
    learning_rate: float = 1e-4,
    save_dir: str = './checkpoints'
):
    """训练融合模型"""
    
    # 创建保存目录
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0) if val_dataset else None
    
    # 优化器和损失函数
    optimizer = optim.AdamW(fusion_model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    
    contrastive_loss = ContrastiveLoss(temperature=0.07)
    ranking_loss = RankingLoss(margin=0.2)
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # 训练阶段
        fusion_model.train()
        train_losses = []
        train_accs = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            
            # 提取批次数据
            pooled_feat = batch['pooled_feat'][0]  # [N, C]
            global_feat = batch['global_feat'][0]  # [C]
            text_feat = batch['text_feat'][0]  # [512]
            target_label = batch['target_label'][0].item()
            
            if pooled_feat.size(0) == 0:  # 没有检测到任何目标
                continue
            
            # 前向传播
            fused_feat = fusion_model(pooled_feat, global_feat)  # [N, 512]
            
            # 计算损失
            loss1 = contrastive_loss(fused_feat, text_feat, target_label)
            loss2 = ranking_loss(fused_feat, text_feat, target_label)
            total_loss = loss1 + 0.5 * loss2
            
            # 反向传播
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion_model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # 计算准确率
            with torch.no_grad():
                fused_feat_norm = F.normalize(fused_feat, dim=-1)
                text_feat_norm = F.normalize(text_feat, dim=-1)
                similarities = F.cosine_similarity(fused_feat_norm, text_feat_norm.unsqueeze(0), dim=-1)
                pred_idx = similarities.argmax().item()
                acc = 1.0 if pred_idx == target_label and target_label >= 0 else 0.0
            
            train_losses.append(total_loss.item())
            train_accs.append(acc)
            
            # 更新进度条
            pbar.set_postfix({
                'Loss': f"{total_loss.item():.4f}",
                'Acc': f"{acc:.4f}",
                'LR': f"{optimizer.param_groups[0]['lr']:.2e}"
            })
        
        # 验证阶段
        val_acc = 0.0
        if val_loader:
            val_acc = evaluate_model(fusion_model, val_loader)
            logger.info(f"Epoch {epoch+1}: Train Loss: {np.mean(train_losses):.4f}, "
                       f"Train Acc: {np.mean(train_accs):.4f}, Val Acc: {val_acc:.4f}")
        else:
            logger.info(f"Epoch {epoch+1}: Train Loss: {np.mean(train_losses):.4f}, "
                       f"Train Acc: {np.mean(train_accs):.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': fusion_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, f"{save_dir}/best_fusion_model.pth")
            logger.info(f"保存最佳模型，验证准确率: {val_acc:.4f}")
        
        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': fusion_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, f"{save_dir}/fusion_model_epoch_{epoch+1}.pth")
        
        scheduler.step()
    
    logger.info(f"训练完成！最佳验证准确率: {best_val_acc:.4f}")


def evaluate_model(fusion_model: nn.Module, data_loader: DataLoader) -> float:
    """评估模型性能"""
    fusion_model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in data_loader:
            pooled_feat = batch['pooled_feat'][0]  # [N, C]
            global_feat = batch['global_feat'][0]  # [C]
            text_feat = batch['text_feat'][0]  # [512]
            target_label = batch['target_label'][0].item()
            
            if pooled_feat.size(0) == 0 or target_label < 0:
                continue
            
            # 前向传播
            fused_feat = fusion_model(pooled_feat, global_feat)  # [N, 512]
            
            # 计算相似度并预测
            fused_feat_norm = F.normalize(fused_feat, dim=-1)
            text_feat_norm = F.normalize(text_feat, dim=-1)
            similarities = F.cosine_similarity(fused_feat_norm, text_feat_norm.unsqueeze(0), dim=-1)
            pred_idx = similarities.argmax().item()
            
            if pred_idx == target_label:
                correct += 1
            total += 1
    
    return correct / total if total > 0 else 0.0


# 使用示例
def main():
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载预训练的PointPainting模型和CLIP模型（使用您现有的代码）
    # model = ...  # 您的PointPainting模型
    # clip_model = ...  # CLIP模型
    # cfg = ...  # 配置
    
    # 创建融合模型
    fusion_model = Fusion(
        dim_local=384,  # PointPainting特征维度，需要根据实际情况调整
        dim_global=384,  # 全局特征维度
        dim_out=512     # CLIP特征维度
    ).to(device)
    
    # 创建数据集
    train_dataset = ReferDataset(
        data_file='path/to/train_data.json',
        model=model,
        cfg=cfg,
        clip_model=clip_model,
        device=device
    )
    
    val_dataset = ReferDataset(
        data_file='path/to/val_data.json',
        model=model,
        cfg=cfg,
        clip_model=clip_model,
        device=device
    )
    
    # 开始训练
    train_fusion_model(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        fusion_model=fusion_model,
        num_epochs=50,
        batch_size=1,
        learning_rate=1e-4,
        save_dir='./fusion_checkpoints'
    )


if __name__ == "__main__":
    main()