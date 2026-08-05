
# 将文本描述添加到 KITTI infos 文件中


import pickle

from pathlib import Path

# === 路径设置 ===
info_path = Path("data/kitti/kitti_infos_val.pkl")
text_dir = Path("data/text/")  # 存放每帧txt描述的文件夹
save_path = Path("data/kitti/kitti_infos_train_with_text.pkl")

# === 读取 KITTI infos ===
with open(info_path, "rb") as f:
    infos = pickle.load(f)

print(f"✅ 匹配完成，共 {len(infos)} 帧")