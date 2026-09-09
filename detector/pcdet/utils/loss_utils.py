import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import box_utils


class SigmoidFocalClassificationLoss(nn.Module):
    """
    Sigmoid focal cross entropy loss.
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        """
        Args:
            gamma: Weighting parameter to balance loss for hard and easy examples.
            alpha: Weighting parameter to balance loss for positive and negative examples.
        """
        super(SigmoidFocalClassificationLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    @staticmethod
    def sigmoid_cross_entropy_with_logits(input: torch.Tensor, target: torch.Tensor):
        """ PyTorch Implementation for tf.nn.sigmoid_cross_entropy_with_logits:
            max(x, 0) - x * z + log(1 + exp(-abs(x))) in
            https://www.tensorflow.org/api_docs/python/tf/nn/sigmoid_cross_entropy_with_logits

        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets

        Returns:
            loss: (B, #anchors, #classes) float tensor.
                Sigmoid cross entropy loss without reduction
        """
        loss = torch.clamp(input, min=0) - input * target + \
               torch.log1p(torch.exp(-torch.abs(input)))
        return loss

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor):
        """
        Args:
            input: (B, #anchors, #classes) float tensor.
                Predicted logits for each class
            target: (B, #anchors, #classes) float tensor.
                One-hot encoded classification targets
            weights: (B, #anchors) float tensor.
                Anchor-wise weights.

        Returns:
            weighted_loss: (B, #anchors, #classes) float tensor after weighting.
        """
        pred_sigmoid = torch.sigmoid(input)
        alpha_weight = target * self.alpha + (1 - target) * (1 - self.alpha)
        pt = target * (1.0 - pred_sigmoid) + (1.0 - target) * pred_sigmoid
        focal_weight = alpha_weight * torch.pow(pt, self.gamma)

        bce_loss = self.sigmoid_cross_entropy_with_logits(input, target)

        loss = focal_weight * bce_loss

        if weights.shape.__len__() == 2 or \
                (weights.shape.__len__() == 1 and target.shape.__len__() == 2):
            weights = weights.unsqueeze(-1)

        assert weights.shape.__len__() == loss.shape.__len__()

        return loss * weights


class ClassAdaptiveSigmoidFocalLoss(nn.Module):
    """
    v7 方向 (Class-adaptive Focal Loss):
        与 SigmoidFocalClassificationLoss 相同, 但 alpha 支持 per-class,
        gamma 也可 per-class (可选)。

        直觉:
            - Car 样本多, 使用较低 alpha (如 0.25) 避免正样本过度激活
            - Ped/Cyc 样本少, 使用较高 alpha (如 0.5) 让正样本相对负样本更被强调
            - gamma 越大, "已经分类正确的样本"loss 越接近 0, 剩下的梯度都集中在难例
              (Ped/Cyc 可用较大 gamma=2.5 或 3, 强化对难例的挖掘)
    """
    def __init__(self, alpha_list, gamma_list=None, gamma_default: float = 2.0):
        """
        Args:
            alpha_list: List[float] 长度 = num_class, per-class alpha
            gamma_list: Optional[List[float]] 长度 = num_class, per-class gamma
                        None 时所有类共享 gamma_default
            gamma_default: 当 gamma_list=None 时的统一 gamma
        """
        super(ClassAdaptiveSigmoidFocalLoss, self).__init__()
        assert isinstance(alpha_list, (list, tuple)), \
            f"alpha_list must be list, got {type(alpha_list)}"
        # 存为 buffer, 保证 .to(device) 时同步
        alpha_tensor = torch.tensor(alpha_list, dtype=torch.float32)
        self.register_buffer('alpha_per_class', alpha_tensor)  # (C,)
        if gamma_list is not None:
            assert len(gamma_list) == len(alpha_list), \
                "gamma_list length must match alpha_list"
            gamma_tensor = torch.tensor(gamma_list, dtype=torch.float32)
        else:
            gamma_tensor = torch.full((len(alpha_list),), float(gamma_default),
                                      dtype=torch.float32)
        self.register_buffer('gamma_per_class', gamma_tensor)  # (C,)

    @staticmethod
    def sigmoid_cross_entropy_with_logits(input: torch.Tensor, target: torch.Tensor):
        loss = torch.clamp(input, min=0) - input * target + \
               torch.log1p(torch.exp(-torch.abs(input)))
        return loss

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor):
        """
        Args:
            input: (B, N, C) float tensor, 预测 logits
            target: (B, N, C) float tensor, one-hot 标签
            weights: (B, N) float tensor, per-anchor 权重
        Returns:
            weighted_loss: (B, N, C)
        """
        # alpha, gamma broadcast 到 (1, 1, C)
        C = input.shape[-1]
        assert C == self.alpha_per_class.shape[0], \
            f"num_class mismatch: input C={C}, alpha_per_class C={self.alpha_per_class.shape[0]}"
        alpha_c = self.alpha_per_class.to(input.device).view(1, 1, C)  # (1, 1, C)
        gamma_c = self.gamma_per_class.to(input.device).view(1, 1, C)  # (1, 1, C)

        pred_sigmoid = torch.sigmoid(input)
        # per-class alpha: 正样本 alpha_c[c], 负样本 1 - alpha_c[c]
        alpha_weight = target * alpha_c + (1 - target) * (1 - alpha_c)   # (B,N,C)
        pt = target * (1.0 - pred_sigmoid) + (1.0 - target) * pred_sigmoid
        # per-class gamma: pt^gamma_c[c]
        focal_weight = alpha_weight * torch.pow(pt, gamma_c)             # (B,N,C)

        bce_loss = self.sigmoid_cross_entropy_with_logits(input, target)
        loss = focal_weight * bce_loss

        if weights.shape.__len__() == 2 or \
                (weights.shape.__len__() == 1 and target.shape.__len__() == 2):
            weights = weights.unsqueeze(-1)
        assert weights.shape.__len__() == loss.shape.__len__()

        return loss * weights


class ScaleAwareSigmoidFocalLoss(nn.Module):
    """
    v10 方向 (尺度感知 Focal Loss):
        在 v7 Class-adaptive Focal Loss 基础上, 引入"目标尺度"这个物理先验,
        让 alpha 和 gamma 都按目标尺寸(anchor BEV 面积)自适应缩放。

        动机 (小目标增强):
            小目标 (Pedestrian/Cyclist) 的 anchor 面积远小于 Car, 导致:
            (1) 小目标的正样本 IoU 天然偏低, 匹配更困难;
            (2) 小目标点云稀疏, 分类更困难 (难例更多)。
            因此, 面积小的类别应该获得更大的 alpha (正样本权重) 和更大的 gamma
            (难例挖掘强度), 而不是像 v7 那样仅靠人工设定 per-class alpha。

        论文依据:
            - "Improving Small Object Detection with Area-Scaled and Dynamic Focal Loss" (IEEE 2025)
              提出 Inverse Quadratic Scaling (面积倒数平方缩放) 处理尺度不平衡。
            - "Tiny Focal Loss" (2025), "Scale-Adaptive Loss" (arXiv 2025) 同类思想。

        公式:
            area_c = anchor_w_c * anchor_l_c                    # 每类 anchor 的 BEV 面积
            scale_c = sqrt(min_area / area_c)                   # 尺度因子 (小目标 > 1)
            alpha_c = alpha_base_c * scale_c                    # 面积缩放 alpha
            gamma_c = gamma_base_c * scale_c                    # 尺度自适应 gamma
            FL = -alpha_c * (1-p_t)^gamma_c * log(p_t)

        config (LOSS_CONFIG 下):
            SCALE_AWARE_FOCAL:
                ENABLED: True
                ALPHA_BASE: [0.25, 0.5, 0.5]      # 基础 alpha (沿用 v7)
                GAMMA_BASE: 2.0                     # 基础 gamma
                ANCHOR_SIZES: [[3.9, 1.6], [0.8, 0.6], [1.76, 0.6]]   # 每类 anchor 的 BEV 尺寸 (w, l)
                SCALE_POWER: 0.5                    # 面积缩放的幂 (0.5=平方根, 1.0=线性)
                GAMMA_CLIP: [1.0, 4.0]              # gamma 缩放后的裁剪范围
    """
    def __init__(self, alpha_base, gamma_base=2.0, anchor_sizes=None,
                 scale_power=0.5, gamma_clip=(1.0, 4.0)):
        super(ScaleAwareSigmoidFocalLoss, self).__init__()
        assert isinstance(alpha_base, (list, tuple)), "alpha_base must be list"
        self.num_class = len(alpha_base)

        # 每类 anchor 的 BEV 面积 (w * l)
        if anchor_sizes is None:
            # 默认 KITTI PointPillars anchor 尺寸
            anchor_sizes = [[3.9, 1.6], [0.8, 0.6], [1.76, 0.6]]
        areas = np.array([w * l for w, l in anchor_sizes], dtype=np.float32)  # (C,)
        min_area = areas.min()

        # 尺度因子: 小目标 (面积小) -> scale 大
        scale = np.power(min_area / np.maximum(areas, 1e-6), scale_power)     # (C,)
        self.register_buffer('scale_per_class', torch.tensor(scale, dtype=torch.float32))

        # 面积缩放 alpha: alpha_c = alpha_base_c * scale_c
        alpha_tensor = torch.tensor(alpha_base, dtype=torch.float32) * self.scale_per_class
        self.register_buffer('alpha_per_class', alpha_tensor)

        # 尺度自适应 gamma: gamma_c = gamma_base * scale_c, 并裁剪
        gamma_tensor = torch.tensor(float(gamma_base), dtype=torch.float32) * self.scale_per_class
        gamma_tensor = torch.clamp(gamma_tensor, min=gamma_clip[0], max=gamma_clip[1])
        self.register_buffer('gamma_per_class', gamma_tensor)

    @staticmethod
    def sigmoid_cross_entropy_with_logits(input: torch.Tensor, target: torch.Tensor):
        loss = torch.clamp(input, min=0) - input * target + \
               torch.log1p(torch.exp(-torch.abs(input)))
        return loss

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor):
        C = input.shape[-1]
        assert C == self.num_class, f"num_class mismatch: input C={C}, loss C={self.num_class}"
        alpha_c = self.alpha_per_class.to(input.device).view(1, 1, C)
        gamma_c = self.gamma_per_class.to(input.device).view(1, 1, C)

        pred_sigmoid = torch.sigmoid(input)
        alpha_weight = target * alpha_c + (1 - target) * (1 - alpha_c)
        pt = target * (1.0 - pred_sigmoid) + (1.0 - target) * pred_sigmoid
        focal_weight = alpha_weight * torch.pow(pt, gamma_c)

        bce_loss = self.sigmoid_cross_entropy_with_logits(input, target)
        loss = focal_weight * bce_loss

        if weights.shape.__len__() == 2 or \
                (weights.shape.__len__() == 1 and target.shape.__len__() == 2):
            weights = weights.unsqueeze(-1)
        assert weights.shape.__len__() == loss.shape.__len__()
        return loss * weights


class WeightedSmoothL1Loss(nn.Module):
    """
    Code-wise Weighted Smooth L1 Loss modified based on fvcore.nn.smooth_l1_loss
    https://github.com/facebookresearch/fvcore/blob/master/fvcore/nn/smooth_l1_loss.py
                  | 0.5 * x ** 2 / beta   if abs(x) < beta
    smoothl1(x) = |
                  | abs(x) - 0.5 * beta   otherwise,
    where x = input - target.
    """
    def __init__(self, beta: float = 1.0 / 9.0, code_weights: list = None):
        """
        Args:
            beta: Scalar float.
                L1 to L2 change point.
                For beta values < 1e-5, L1 loss is computed.
            code_weights: (#codes) float list if not None.
                Code-wise weights.
        """
        super(WeightedSmoothL1Loss, self).__init__()
        self.beta = beta
        if code_weights is not None:
            self.code_weights = np.array(code_weights, dtype=np.float32)
            self.code_weights = torch.from_numpy(self.code_weights).cuda()

    @staticmethod
    def smooth_l1_loss(diff, beta):
        if beta < 1e-5:
            loss = torch.abs(diff)
        else:
            n = torch.abs(diff)
            loss = torch.where(n < beta, 0.5 * n ** 2 / beta, n - 0.5 * beta)

        return loss

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None):
        """
        Args:
            input: (B, #anchors, #codes) float tensor.
                Ecoded predicted locations of objects.
            target: (B, #anchors, #codes) float tensor.
                Regression targets.
            weights: (B, #anchors) float tensor if not None.

        Returns:
            loss: (B, #anchors) float tensor.
                Weighted smooth l1 loss without reduction.
        """
        target = torch.where(torch.isnan(target), input, target)  # ignore nan targets

        diff = input - target
        # code-wise weighting
        if self.code_weights is not None:
            diff = diff * self.code_weights.view(1, 1, -1)

        loss = self.smooth_l1_loss(diff, self.beta)

        # anchor-wise weighting
        if weights is not None:
            assert weights.shape[0] == loss.shape[0] and weights.shape[1] == loss.shape[1]
            loss = loss * weights.unsqueeze(-1)

        return loss


class WeightedL1Loss(nn.Module):
    def __init__(self, code_weights: list = None):
        """
        Args:
            code_weights: (#codes) float list if not None.
                Code-wise weights.
        """
        super(WeightedL1Loss, self).__init__()
        if code_weights is not None:
            self.code_weights = np.array(code_weights, dtype=np.float32)
            self.code_weights = torch.from_numpy(self.code_weights).cuda()

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor = None):
        """
        Args:
            input: (B, #anchors, #codes) float tensor.
                Ecoded predicted locations of objects.
            target: (B, #anchors, #codes) float tensor.
                Regression targets.
            weights: (B, #anchors) float tensor if not None.

        Returns:
            loss: (B, #anchors) float tensor.
                Weighted smooth l1 loss without reduction.
        """
        target = torch.where(torch.isnan(target), input, target)  # ignore nan targets

        diff = input - target
        # code-wise weighting
        if self.code_weights is not None:
            diff = diff * self.code_weights.view(1, 1, -1)

        loss = torch.abs(diff)

        # anchor-wise weighting
        if weights is not None:
            assert weights.shape[0] == loss.shape[0] and weights.shape[1] == loss.shape[1]
            loss = loss * weights.unsqueeze(-1)

        return loss


class WeightedCrossEntropyLoss(nn.Module):
    """
    Transform input to fit the fomation of PyTorch offical cross entropy loss
    with anchor-wise weighting.
    """
    def __init__(self):
        super(WeightedCrossEntropyLoss, self).__init__()

    def forward(self, input: torch.Tensor, target: torch.Tensor, weights: torch.Tensor):
        """
        Args:
            input: (B, #anchors, #classes) float tensor.
                Predited logits for each class.
            target: (B, #anchors, #classes) float tensor.
                One-hot classification targets.
            weights: (B, #anchors) float tensor.
                Anchor-wise weights.

        Returns:
            loss: (B, #anchors) float tensor.
                Weighted cross entropy loss without reduction
        """
        input = input.permute(0, 2, 1)
        target = target.argmax(dim=-1)
        loss = F.cross_entropy(input, target, reduction='none') * weights
        return loss


def get_corner_loss_lidar(pred_bbox3d: torch.Tensor, gt_bbox3d: torch.Tensor):
    """
    Args:
        pred_bbox3d: (N, 7) float Tensor.
        gt_bbox3d: (N, 7) float Tensor.

    Returns:
        corner_loss: (N) float Tensor.
    """
    assert pred_bbox3d.shape[0] == gt_bbox3d.shape[0]

    pred_box_corners = box_utils.boxes_to_corners_3d(pred_bbox3d)
    gt_box_corners = box_utils.boxes_to_corners_3d(gt_bbox3d)

    gt_bbox3d_flip = gt_bbox3d.clone()
    gt_bbox3d_flip[:, 6] += np.pi
    gt_box_corners_flip = box_utils.boxes_to_corners_3d(gt_bbox3d_flip)
    # (N, 8)
    corner_dist = torch.min(torch.norm(pred_box_corners - gt_box_corners, dim=2),
                            torch.norm(pred_box_corners - gt_box_corners_flip, dim=2))
    # (N, 8)
    corner_loss = WeightedSmoothL1Loss.smooth_l1_loss(corner_dist, beta=1.0)

    return corner_loss.mean(dim=1)
