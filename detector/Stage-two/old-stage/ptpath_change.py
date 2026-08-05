#修改pt文件内容
import torch
import os

# 读入原始 pt
samples = torch.load("data/refer-kitti/referkitti_train_samples_relpath.pt")

# print(f"样本数量: {len(samples)}")

# new_samples = []
# for s in samples:
#     s_new = s.copy()
#     # 修改路径为相对路径
#     s_new["img_path"] = s_new["img_path"].replace(
#         r"..", r"data"
#     )
#     s_new["pc_path"] = s_new["pc_path"].replace(
#         r"..", r"data"
#     )

#     new_samples.append(s_new)

# # 保存为新的 pt 文件
# torch.save(new_samples, "referkitti_train_samples_relpath.pt")

# print("修改完成并保存为 referkitti_train_samples_relpath.pt")

print("第一个样本内容:")
sampler=samples[0]
for k, v in sampler.items():
    print(f"{k}: {v}")