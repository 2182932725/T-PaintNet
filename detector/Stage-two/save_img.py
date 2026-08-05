import pickle


# import pickle

# with open("data/kitti/kitti_dbinfos_train.pkl", "rb") as f:
#     data = pickle.load(f)

# print("样本数量:", len(data))
# # 打印第一个样本的 key
# print(data.keys())
# car_samples = data['Car']
# print("Car 类样本数量:", len(car_samples))

# # 打印一个样本内容
# print(car_samples[0].keys())

with open("data/kitti/kitti_infos_val_with_text_feat_bert.pkl", "rb") as f:
    data = pickle.load(f)

print("样本数量:", len(data))
sample = data[1]
# 打印第一个样本的 key
print(sample.keys())
for k, v in sample.items():
    print(f"{k}: {v}")
print(sample['annos'].keys())
# import cv2
# import matplotlib.pyplot as plt

# img = cv2.imread(sample["image_path"])
# for box in sample["pred_bboxes_2d"]:
#     x1, y1, x2, y2 = box.astype(int)
#     print(x1, y1, x2, y2)
#     cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

# # 保存成文件
# save_path = "pred_bboxes_result.png"
# cv2.imwrite(save_path, img)
# print(f"保存图像到 {save_path}")

