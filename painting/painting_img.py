import torch
from torchvision import transforms
import numpy as np
import os
from PIL import Image
from mmseg.apis import inference_segmentor, init_segmentor

TRAINING_PATH = "../detector/data/refer-kitti/KITTI/training/"
SEG_NET_OPTIONS = ["deeplabv3", "deeplabv3plus", "hma"]
SEG_NET = 1  # 使用deeplabv3plus

class Painter:
    def __init__(self, seg_net_index):
        self.root_split_path = TRAINING_PATH
        self.save_path = TRAINING_PATH + "segmented_images/"
        if not os.path.exists(self.save_path):
            os.mkdir(self.save_path)

        self.seg_net_index = seg_net_index
        self.model = None
        if seg_net_index == 0:
            print(f'Using Segmentation Network -- {SEG_NET_OPTIONS[seg_net_index]}')
            self.model = torch.hub.load('pytorch/vision:v0.6.0', 'deeplabv3_resnet101', pretrained=True)
            self.model.eval()
            if torch.cuda.is_available():
                self.model.to('cuda')
        elif seg_net_index == 1:
            print(f'Using Segmentation Network -- {SEG_NET_OPTIONS[seg_net_index]}')
            config_file = './mmseg/configs/deeplabv3plus/deeplabv3plus_r101-d8_512x1024_80k_cityscapes.py'
            checkpoint_file = './mmseg/checkpoints/deeplabv3plus_r101-d8_512x1024_80k_cityscapes_20200606_114143-068fcfe9.pth'
            self.model = init_segmentor(config_file, checkpoint_file, device='cuda:0')

    # 读取并计算图像分割分数
    def get_score(self, seq_id, frame_id, cam):
        ''' idx : index string
            left : string indicates left/right camera 
        return:
            a tensor H  * W * 4(deeplab)/5(deeplabv3plus), for each pixel we have 4/5 scorer that sums to 1
        '''
        output_reassign_softmax = None
        if self.seg_net_index == 0:
            filename = os.path.join(self.root_split_path, cam, seq_id, f"{frame_id}.png")
            input_image = Image.open(filename)
            preprocess = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

            input_tensor = preprocess(input_image)
            input_batch = input_tensor.unsqueeze(0)  # create a mini-batch as expected by the model

            if torch.cuda.is_available():
                input_batch = input_batch.to('cuda')

            with torch.no_grad():
                output = self.model(input_batch)['out'][0]

            output_permute = output.permute(1, 2, 0)
            output_probability, output_predictions = output_permute.max(2)

            # 后续使用 mask 选择所需的类别
            output_reassign_softmax = output_permute.softmax(dim=2).cpu().numpy()

        elif self.seg_net_index == 1:
            filename = os.path.join(self.root_split_path, cam, seq_id, f"{frame_id}.png")
            result = inference_segmentor(self.model, filename)
            output_permute = torch.tensor(result[0]).permute(1, 2, 0)  # H, W, 19
            sf = torch.nn.Softmax(dim=2)

            output_reassign = torch.zeros(output_permute.size(0), output_permute.size(1), 5)
            output_reassign[:, :, 0], _ = torch.max(output_permute[:, :, :11], dim=2)  # background
            output_reassign[:, :, 1], _ = torch.max(output_permute[:, :, [17, 18]], dim=2)  # bicycle
            output_reassign[:, :, 2], _ = torch.max(output_permute[:, :, [13, 14, 15, 16]], dim=2)  # car
            output_reassign[:, :, 3] = output_permute[:, :, 11]  # person
            output_reassign[:, :, 4] = output_permute[:, :, 12]  # rider
            output_reassign_softmax = sf(output_reassign).cpu().numpy()

        return output_reassign_softmax

    def run(self):
        # 只进行图像分割
        seq_root = os.path.join(self.root_split_path, "image_02")  # 只处理左侧摄像头图像
        for seq_id in sorted(os.listdir(seq_root))[0:10]:
            seq_path = os.path.join(seq_root, seq_id)
            for img_file in sorted(os.listdir(seq_path)):
                frame_id = img_file.replace(".png", "")
                scores_from_cam = self.get_score(seq_id, frame_id, "image_02")

                save_dir = os.path.join(self.save_path, seq_id)
                os.makedirs(save_dir, exist_ok=True)
                np.save(os.path.join(save_dir, f"{frame_id}_segmentation_scores.npy"), scores_from_cam)


if __name__ == '__main__':
    painter = Painter(SEG_NET)
    painter.run()
