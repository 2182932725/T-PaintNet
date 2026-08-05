# import pickle
# import numpy as np


# with open("output/kitti_models/pointpillar_painted/default/eval/eval_all_default/default/epoch_80/val/result.pkl", "rb") as f:
#     det_results = pickle.load(f)

# print(type(det_results))          # 看看是 list 还是 dict
# print(len(det_results))           # 看有多少帧
# print(det_results[0].keys())      # 看每帧包含哪些字段

# res = det_results[1]

# boxes_lidar = res["boxes_lidar"]   # LiDAR坐标系的3D框
# scores = res["score"]              # 置信度
# labels = res["name"]               # 类别名
# frame_id = res["frame_id"]         # 帧号

# print("Frame:", frame_id)
# print("Boxes:", boxes_lidar.shape)
# print("Scores:", scores[:5])
# print("Labels:", labels[:5])

# import cv2

# img = cv2.imread(f"data/kitti/training/image_2/{frame_id}.png")

# for box in res["bbox"]:
#     x1, y1, x2, y2 = map(int, box)
#     roi = img[y1:y2, x1:x2]
#     cv2.imwrite(f"roi_{frame_id}_{x1}_{y1}.jpg", roi)

import torch
import clip
import pickle
import numpy as np
import cv2
from PIL import Image

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# 1. 读取 PointPainting 检测结果
with open("output/kitti_models/pointpillar_painted/default/eval/eval_all_default/default/epoch_80/val/result.pkl", "rb") as f:
    det_results = pickle.load(f)

# 选一帧
res = det_results[4]
frame_id = res["frame_id"]
bboxes = res["bbox"]   # 2D proposals
print("Frame:", frame_id, "Num proposals:", len(bboxes))
print(det_results[0].keys()) # 看看每帧包含哪些字段
boxes_lidar = res["boxes_lidar"]   # LiDAR坐标系的3D框
scores = res["score"]              # 置信度
labels = res["name"]               # 类别名
frame_id = res["frame_id"]         # 帧号

print("Frame:", frame_id)
print("Boxes:", boxes_lidar.shape)
print("Scores:", scores[:5])
print("Labels:", labels[:5])

# 2. 读取对应图像
img = cv2.imread(f"data/kitti/training/image_2/{frame_id}.png")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 3. 提取 refer 文本特征
text = ["the car on the left"]
text_tokens = clip.tokenize(text).to(device)
with torch.no_grad():
    text_feat = model.encode_text(text_tokens)
text_feat /= text_feat.norm(dim=-1, keepdim=True)


# 4. 提取全局图像特征
full_input = preprocess(Image.fromarray(img_rgb)).unsqueeze(0).to(device)
with torch.no_grad():
    global_feat = model.encode_image(full_input)
global_feat /= global_feat.norm(dim=-1, keepdim=True)

# 5. 遍历候选框，提取 ROI 特征 + 全局特征 融合
scores = []
alpha = 0.5   # 融合权重，可调节：0.5表示局部和全局平衡
for box in bboxes:
    x1, y1, x2, y2 = map(int, box)
    roi = img_rgb[y1:y2, x1:x2]
    if roi.size == 0:
        scores.append(-1e9)  # 空框，忽略
        continue

    roi_pil = Image.fromarray(roi)
    roi_input = preprocess(roi_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        roi_feat = model.encode_image(roi_input)
    roi_feat /= roi_feat.norm(dim=-1, keepdim=True)

    # 融合 ROI 特征和全局特征
    fused_feat = alpha * roi_feat + (1 - alpha) * global_feat
    fused_feat /= fused_feat.norm(dim=-1, keepdim=True)

    # 计算相似度
    score = (fused_feat @ text_feat.T).item()
    scores.append(score)

# 6. 选出最相似的候选框
best_idx = int(np.argmax(scores))
best_box = bboxes[best_idx]
print("Best refer box:", best_box, "Score:", scores[best_idx])

# 7. 可视化结果
# 7. 可视化结果：绿色=最佳框，红色=其他候选框
for i, box in enumerate(bboxes[:5]):
    x1, y1, x2, y2 = map(int, box)
    if i == best_idx:
        color = (0, 255, 0)  # 绿色
        label = f"Best:{scores[i]:.2f}"
    else:
        color = (0, 0, 255)  # 红色
        label = f"{scores[i]:.2f}"
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)


cv2.imwrite("refer_demo_all.jpg", img)
print("Saved visualization -> refer_demo_all.jpg")
