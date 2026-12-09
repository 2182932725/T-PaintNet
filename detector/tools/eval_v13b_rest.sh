#!/bin/bash
# 补评估 v13b 的 epoch 72~80 (自动评估阶段中断)
set -u
cd "$(dirname "$0")"
PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"
GPU=${1:-0}
START=${2:-72}
END=${3:-80}

echo "===== 补评估 v13b ep${START}~${END} (GPU ${GPU}) ====="
for e in $(seq "$START" "$END"); do
    ckpt="../output/kitti_models/pointpillar_painted_v13b/default/ckpt/checkpoint_epoch_${e}.pth"
    if [ ! -f "$ckpt" ]; then
        echo "[skip] ep$e 无 ckpt"; continue
    fi
    # 已有结果目录则跳过 (但 ep72 可能不完整, 强制重跑)
    d="../output/kitti_models/pointpillar_painted_v13b/default/eval/eval_with_train/epoch_${e}"
    if [ -d "$d" ] && [ "$e" -ne 72 ]; then
        echo "[skip] ep$e 已有评估结果"; continue
    fi
    echo "===== 评估 ep${e} @ $(date '+%T') ====="
    CUDA_VISIBLE_DEVICES=$GPU $PY test.py \
        --cfg_file cfgs/kitti_models/pointpillar_painted_v13b.yaml \
        --batch_size 2 --ckpt "$ckpt" --extra_tag default \
        > "eval_v13b_epoch${e}.log" 2>&1
    if [ $? -ne 0 ]; then
        echo "  [warn] ep$e 评估返回非零, 检查 log"
    fi
    echo "  done ep$e @ $(date '+%T')"
done
echo "===== ALL DONE ====="
