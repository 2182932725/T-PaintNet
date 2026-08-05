
# 将文本描述添加到 KITTI infos 文件中


import pickle
from pathlib import Path

# === 路径设置 ===
info_path = Path("data/kitti/kitti_infos_train.pkl")
text_dir = Path("data/text/")  # 存放每帧txt描述的文件夹
save_path = Path("data/kitti/kitti_infos_train_with_text.pkl")

# === 读取 KITTI infos ===
with open(info_path, "rb") as f:
    infos = pickle.load(f)

missing_text_files = 0
mismatch_counts = 0

# === 遍历每帧样本 ===
for info in infos:
    frame_id = info["point_cloud"]["lidar_idx"]  # e.g. '000001'
    annos = info["annos"]
    num_objs = len(annos["name"])      # 当前帧目标数量

    text_file = text_dir / f"{frame_id}.txt"
    if not text_file.exists():
        missing_text_files += 1
        annos["texts"] = [""] * num_objs
        continue

    # 读取文本文件的每一行
    with open(text_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    # 检查数量是否一致
    if len(lines) != num_objs:
        print(f"[Warning] {frame_id}: {len(lines)} texts, {num_objs} objects.")
        mismatch_counts += 1
        # 若数量不同，可选择截断或填充
        if len(lines) < num_objs:
            lines += [""] * (num_objs - len(lines))
        else:
            lines = lines[:num_objs]

    annos["texts"] = lines  # 加入文本列表

print(f"✅ 匹配完成，共 {len(infos)} 帧")
print(f"   缺失文本文件: {missing_text_files}")
print(f"   文本与目标数量不符帧: {mismatch_counts}")

# === 保存新文件 ===
with open(save_path, "wb") as f:
    pickle.dump(infos, f)
print(f"✅ 已保存带文本的infos到 {save_path}")
