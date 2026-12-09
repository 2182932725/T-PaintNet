#!/bin/bash
# 补评估 v13 的 epoch 75~80
set -u
cd "$(dirname "$0")"
PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"
GPU=${1:-0}
for e in $(seq ${2:-75} ${3:-80}); do
    ckpt="../output/kitti_models/pointpillar_painted_v13/default/ckpt/checkpoint_epoch_${e}.pth"
    [ -f "$ckpt" ] || { echo "[skip] ep$e 无ckpt"; continue; }
    if [ -d "../output/kitti_models/pointpillar_painted_v13/default/eval/eval_with_train/epoch_${e}" ]; then
        echo "[skip] ep$e 已有评估"; continue
    fi
    echo "===== 评估 ep$e ====="
    CUDA_VISIBLE_DEVICES=$GPU $PY test.py \
        --cfg_file cfgs/kitti_models/pointpillar_painted_v13.yaml \
        --batch_size 2 --ckpt "$ckpt" --extra_tag default \
        > "eval_v13_epoch${e}.log" 2>&1
    echo "  done ep$e"
done
echo "===== ALL DONE ====="
