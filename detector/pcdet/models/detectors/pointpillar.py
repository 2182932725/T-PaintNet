from .detector3d_template import Detector3DTemplate
import torch
import torch.nn as nn
import torch.nn.functional as F

class PointPillar(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        # 这里的module_list是从父类Detector3DTemplate继承来的
        # 它包含了网络的各个模块，比如reader, backbone, dense_head等
#        顺序为 self.module_topology = [
#     'vfe', 'backbone_3d', 'map_to_bev_module', 'pfe',
#     'backbone_2d', 'dense_head',  'point_head', 'roi_head'
#       ]

        self.module_list = self.build_networks()

    def forward(self, batch_dict):

        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self):
        disp_dict = {}

        loss_rpn, tb_dict = self.dense_head.get_loss()
        tb_dict = {
            'loss_rpn': loss_rpn.item(),
            **tb_dict
        }

        loss = loss_rpn
        
        # 2️⃣ 文本对齐损失（从 dense_head 拿特征）
        if hasattr(self.dense_head, 'forward_ret_dict') and \
        'anchor_feats' in self.dense_head.forward_ret_dict:

            text_loss = self.compute_text_alignment_loss(
                self.dense_head.forward_ret_dict
            )
            loss = loss + self.model_cfg.TEXT_LOSS_WEIGHT * text_loss
            tb_dict['loss_text'] = text_loss.item()

        tb_dict['loss_total'] = loss.item()
        return loss, tb_dict, disp_dict
    
    def compute_text_alignment_loss(self):
        data_dict = self.forward_ret_dict

        anchor_feats = data_dict['anchor_feats']     # [B, H, W, C]
        labels = data_dict['box_cls_labels']          # [B, N]
        text_feats = data_dict['text_sentence_features']  # [B, max_gt, D]

        B, H, W, C = anchor_feats.shape
        anchor_feats = anchor_feats.view(B, -1, C)

        pos_mask = labels > 0  # 正样本 anchor

        anchor_pos = anchor_feats[pos_mask]   # [N_pos, C]
        text_pos = text_feats.mean(dim=1)      # [B, D]
        text_pos = text_pos.repeat_interleave(pos_mask.sum(dim=1), dim=0)

        anchor_pos = F.normalize(anchor_pos, dim=-1)
        text_pos = F.normalize(text_pos, dim=-1)

        loss = 1 - (anchor_pos * text_pos).sum(dim=-1).mean()
        return loss

