import torch
import torch.nn.functional as F
import clip
import numpy as np
from pathlib import Path
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ReferInference:
    """用于refer检测的推理类"""
    
    def __init__(self, 
                 pointpainting_model, 
                 fusion_model, 
                 clip_model, 
                 cfg, 
                 device="cuda"):
        """
        Args:
            pointpainting_model: 预训练的PointPainting模型
            fusion_model: 训练好的融合模型
            clip_model: CLIP模型
            cfg: 配置文件
            device: 计算设备
        """
        self.device = device
        self.pointpainting_model = pointpainting_model.to(device)
        self.fusion_model = fusion_model.to(device)
        self.clip_model = clip_model
        self.cfg = cfg
        
        # 设置为评估模式
        self.pointpainting_model.eval()
        self.fusion_model.eval()
    
    def detect_refer_objects(self, point_cloud_path, text_description, 
                           confidence_threshold=0.5, max_detections=50):
        """
        对给定的点云和文本描述进行refer检测
        
        Args:
            point_cloud_path: 点云文件路径
            text_description: 文本描述
            confidence_threshold: 置信度阈值
            max_detections: 最大检测数量
            
        Returns:
            dict: 包含检测结果的字典
        """
        
        with torch.no_grad():
            # 1. 加载点云数据
            data_dict = self._load_point_cloud(point_cloud_path)
            
            # 2. 使用PointPainting进行3D目标检测
            pred_dicts, _ = self.pointpainting_model.forward(data_dict)
            
            # 提取检测结果
            global_feat = data_dict['spatial_features_2d']  # [1, C, H, W]
            pred_boxes = pred_dicts[0]['pred_boxes']  # [N, 7]
            pred_scores = pred_dicts[0]['pred_scores']  # [N]
            pred_labels = pred_dicts[0]['pred_labels']  # [N]
            
            # 过滤低置信度检测结果
            high_conf_mask = pred_scores > confidence_threshold
            pred_boxes = pred_boxes[high_conf_mask]
            pred_scores = pred_scores[high_conf_mask]
            pred_labels = pred_labels[high_conf_mask]
            
            # 限制检测数量
            if len(pred_boxes) > max_detections:
                top_indices = torch.topk(pred_scores, max_detections)[1]
                pred_boxes = pred_boxes[top_indices]
                pred_scores = pred_scores[top_indices]
                pred_labels = pred_labels[top_indices]
            
            if len(pred_boxes) == 0:
                logger.warning("没有检测到任何目标")
                return {
                    'refer_box': None,
                    'refer_score': 0.0,
                    'similarity': 0.0,
                    'all_boxes': [],
                    'all_scores': [],
                    'all_similarities': []
                }
            
            # 3. 提取候选框特征
            from your_dataset_file import extract_proposal_features_from_cfg
            pooled_feat = extract_proposal_features_from_cfg(
                global_feat, pred_boxes, self.cfg, out_size=(7,7)
            )  # [N, C]
            
            # 4. 编码文本描述
            text_token = clip.tokenize([text_description]).to(self.device)
            text_feat = self.clip_model.encode_text(text_token)  # [1, 512]
            text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
            text_feat = text_feat.squeeze(0)  # [512]
            
            # 5. 使用融合模型计算视觉-文本相似度
            global_vec = global_feat.mean(dim=[2,3]).squeeze(0)  # [C]
            fused_feat = self.fusion_model(pooled_feat, global_vec)  # [N, 512]
            fused_feat = F.normalize(fused_feat, dim=-1)
            
            # 计算相似度
            similarities = F.cosine_similarity(fused_feat, text_feat.unsqueeze(0), dim=-1)  # [N]
            
            # 找到最佳匹配
            best_idx = similarities.argmax()
            best_similarity = similarities[best_idx].item()
            
            # 返回结果
            result = {
                'refer_box': pred_boxes[best_idx].cpu().numpy(),
                'refer_score': pred_scores[best_idx].item(),
                'refer_label': pred_labels[best_idx].item(),
                'similarity': best_similarity,
                'all_boxes': pred_boxes.cpu().numpy(),
                'all_scores': pred_scores.cpu().numpy(),
                'all_labels': pred_labels.cpu().numpy(),
                'all_similarities': similarities.cpu().numpy(),
                'text_description': text_description
            }
            
            return result
    
    def _load_point_cloud(self, point_cloud_path):
        """加载点云数据并准备用于模型推理"""
        from your_dataset_file import DemoDataset
        
        # 创建临时数据集
        demo_dataset = DemoDataset(
            self.cfg.DATA_CONFIG, 
            self.cfg.CLASS_NAMES,
            root_path=Path(point_cloud_path),
            ext=".npy"
        )
        
        # 准备数据
        data_dict = demo_dataset[0]
        data_dict = demo_dataset.collate_batch([data_dict])
        
        # 移动到GPU
        from pcdet.models import load_data_to_gpu
        load_data_to_gpu(data_dict)
        
        return data_dict
    
    def batch_inference(self, test_data_file, output_file=None):
        """批量推理"""
        with open(test_data_file, 'r') as f:
            test_data = json.load(f)
        
        results = []
        correct_predictions = 0
        total_samples = 0
        
        logger.info(f"开始批量推理，共{len(test_data)}个样本")
        
        for i, sample in enumerate(test_data):
            try:
                # 进行推理
                result = self.detect_refer_objects(
                    point_cloud_path=sample['point_cloud_path'],
                    text_description=sample['text_description']
                )
                
                # 如果有真实标签，计算准确率
                if 'target_box' in sample:
                    target_box = np.array(sample['target_box'])
                    pred_box = result['refer_box']
                    
                    if pred_box is not None:
                        # 计算中心距离作为简单的评估指标
                        distance = np.linalg.norm(pred_box[:3] - target_box[:3])
                        is_correct = distance < 2.0  # 2米阈值
                        
                        if is_correct:
                            correct_predictions += 1
                        
                        result['target_box'] = target_box.tolist()
                        result['center_distance'] = distance
                        result['is_correct'] = is_correct
                    
                    total_samples += 1
                
                result['frame_id'] = sample.get('frame_id', f"sample_{i}")
                results.append(result)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"已处理 {i+1}/{len(test_data)} 个样本")
                    
            except Exception as e:
                logger.error(f"处理样本 {i} 时出错: {str(e)}")
                continue
        
        # 计算总体准确率
        if total_samples > 0:
            accuracy = correct_predictions / total_samples
            logger.info(f"总体准确率: {accuracy:.4f} ({correct_predictions}/{total_samples})")
        
        # 保存结果
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'results': results,
                    'summary': {
                        'total_samples': len(results),
                        'accuracy': accuracy if total_samples > 0 else None,
                        'correct_predictions': correct_predictions,
                        'total_with_gt': total_samples
                    }
                }, f, indent=2, ensure_ascii=False)
            logger.info(f"结果已保存到: {output_file}")
        
        return results


def visualize_detection_result(result, point_cloud_path=None, save_path=None):
    """可视化检测结果"""
    
    fig = plt.figure(figsize=(15, 5))
    
    # 1. 3D点云可视化（如果提供了点云路径）
    if point_cloud_path:
        ax1 = fig.add_subplot(131, projection='3d')
        
        # 加载点云
        if point_cloud_path.endswith('.npy'):
            points = np.load(point_cloud_path)
        elif point_cloud_path.endswith('.bin'):
            points = np.fromfile(point_cloud_path, dtype=np.float32).reshape(-1, 4)
        
        # 绘制点云（采样以提高性能）
        indices = np.random.choice(len(points), min(5000, len(points)), replace=False)
        sample_points = points[indices]
        
        ax1.scatter(sample_points[:, 0], sample_points[:, 1], sample_points[:, 2], 
                   c=sample_points[:, 2], cmap='viridis', s=0.5, alpha=0.6)
        
        # 绘制refer目标框
        if result['refer_box'] is not None:
            refer_box = result['refer_box']
            draw_3d_box(ax1, refer_box, color='red', linewidth=3, label='Refer Target')
        
        # 绘制其他检测框
        for i, box in enumerate(result['all_boxes']):
            if i < 10:  # 只显示前10个框避免过于拥挤
                alpha = 0.3 if result['all_similarities'][i] < 0.3 else 0.6
                draw_3d_box(ax1, box, color='blue', alpha=alpha, linewidth=1)
        
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title(f'3D Detection\nRefer Score: {result["similarity"]:.3f}')
        ax1.legend()
    
    # 2. BEV视图
    ax2 = fig.add_subplot(132)
    
    # 绘制所有检测框的BEV
    for i, box in enumerate(result['all_boxes']):
        x, y, dx, dy = box[0], box[1], box[3], box[4]
        similarity = result['all_similarities'][i]
        
        # 根据相似度设置颜色
        color = plt.cm.coolwarm(similarity)
        
        # 绘制矩形框
        rect = plt.Rectangle((x-dx/2, y-dy/2), dx, dy, 
                           fill=False, edgecolor=color, linewidth=2, alpha=0.8)
        ax2.add_patch(rect)
        
        # 标注相似度分数
        ax2.text(x, y, f'{similarity:.2f}', fontsize=8, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
    
    # 高亮refer目标
    if result['refer_box'] is not None:
        refer_box = result['refer_box']
        x, y, dx, dy = refer_box[0], refer_box[1], refer_box[3], refer_box[4]
        rect = plt.Rectangle((x-dx/2, y-dy/2), dx, dy, 
                           fill=False, edgecolor='red', linewidth=4, alpha=1.0)
        ax2.add_patch(rect)
        ax2.text(x, y-dy/2-1, 'REFER TARGET', fontsize=10, ha='center', va='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='red', alpha=0.8, color='white'),
                weight='bold', color='white')
    
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_title('Bird\'s Eye View')
    ax2.grid(True, alpha=0.3)
    ax2.axis('equal')
    
    # 3. 相似度分布
    ax3 = fig.add_subplot(133)
    
    similarities = result['all_similarities']
    scores = result['all_scores']
    
    # 创建散点图
    scatter = ax3.scatter(scores, similarities, c=similarities, cmap='coolwarm', 
                         s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
    
    # 高亮最佳匹配
    best_idx = np.argmax(similarities)
    ax3.scatter(scores[best_idx], similarities[best_idx], 
               c='red', s=200, marker='*', edgecolors='black', linewidth=2,
               label=f'Best Match (sim={similarities[best_idx]:.3f})')
    
    ax3.set_xlabel('Detection Score')
    ax3.set_ylabel('Text Similarity')
    ax3.set_title('Score vs Similarity')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # 添加colorbar
    plt.colorbar(scatter, ax=ax3, label='Similarity')
    
    # 添加总标题
    fig.suptitle(f'Refer Detection Result\nText: "{result["text_description"]}"', 
                fontsize=14, y=0.98)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"可视化结果已保存到: {save_path}")
    
    plt.show()


def draw_3d_box(ax, box, color='blue', alpha=0.6, linewidth=2, label=None):
    """在3D坐标系中绘制3D框"""
    x, y, z, dx, dy, dz, heading = box
    
    # 计算8个顶点
    corners = np.array([
        [-dx/2, -dy/2, -dz/2],
        [dx/2, -dy/2, -dz/2],
        [dx/2, dy/2, -dz/2],
        [-dx/2, dy/2, -dz/2],
        [-dx/2, -dy/2, dz/2],
        [dx/2, -dy/2, dz/2],
        [dx/2, dy/2, dz/2],
        [-dx/2, dy/2, dz/2]
    ])
    
    # 旋转
    rotation_matrix = np.array([
        [np.cos(heading), -np.sin(heading), 0],
        [np.sin(heading), np.cos(heading), 0],
        [0, 0, 1]
    ])
    
    corners = corners @ rotation_matrix.T
    corners += np.array([x, y, z])
    
    # 定义12条边
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 竖直边
    ]
    
    for edge in edges:
        points = corners[edge]
        ax.plot3D(*points.T, color=color, alpha=alpha, linewidth=linewidth)
    
    if label:
        ax.text(x, y, z + dz/2, label, fontsize=10)


def main():
    """主函数示例"""
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载预训练模型（使用您现有的代码）
    # pointpainting_model = ...  # 您的PointPainting模型
    # clip_model, _ = clip.load("ViT-B/32", device=device)
    # cfg = ...  # 配置
    
    # 2. 加载训练好的融合模型
    fusion_model = Fusion(
        dim_local=384,  # 根据实际特征维度调整
        dim_global=384,
        dim_out=512
    )
    
    # 加载检查点
    checkpoint = torch.load('fusion_checkpoints/best_fusion_model.pth', map_location=device)
    fusion_model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"加载融合模型，验证准确率: {checkpoint.get('val_acc', 'Unknown')}")
    
    # 3. 创建推理器
    inference_engine = ReferInference(
        pointpainting_model=pointpainting_model,
        fusion_model=fusion_model,
        clip_model=clip_model,
        cfg=cfg,
        device=device
    )
    
    # 4. 单个样本推理示例
    result = inference_engine.detect_refer_objects(
        point_cloud_path="data/kitti/training/painted_lidar/000019.npy",
        text_description="the white car on the left"
    )
    
    print("检测结果:")
    print(f"Refer目标框: {result['refer_box']}")
    print(f"检测置信度: {result['refer_score']:.4f}")
    print(f"文本相似度: {result['similarity']:.4f}")
    
    # 5. 可视化结果
    visualize_detection_result(
        result, 
        point_cloud_path="data/kitti/training/painted_lidar/000019.npy",
        save_path="detection_result.png"
    )
    
    # 6. 批量推理
    results = inference_engine.batch_inference(
        test_data_file="test_data.json",
        output_file="inference_results.json"
    )
    
    logger.info("推理完成！")


if __name__ == "__main__":
    main()