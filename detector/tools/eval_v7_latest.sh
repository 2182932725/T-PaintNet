#!/bin/bash
# v7 早停判断助手: 找到最新的 checkpoint 单独 evaluate 一次
# 用法: bash eval_v7_latest.sh [gpu_id]  (默认GPU=0)
set -u
cd "$(dirname "$0")"

GPU=${1:-0}
CFG="cfgs/kitti_models/pointpillar_painted_v7.yaml"
CKPT_DIR="../output/kitti_models/pointpillar_painted_v7/default/ckpt"
PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"

latest_ckpt=""
latest_epoch=0
if [ -d "$CKPT_DIR" ]; then
    for f in "$CKPT_DIR"/checkpoint_epoch_*.pth; do
        [ -e "$f" ] || continue
        e=$(basename "$f" | sed -E 's/checkpoint_epoch_([0-9]+)\.pth/\1/')
        if [ "$e" -gt "$latest_epoch" ]; then
            latest_epoch=$e
            latest_ckpt=$f
        fi
    done
fi

if [ -z "$latest_ckpt" ]; then
    echo "[ERROR] no checkpoint found in $CKPT_DIR"
    exit 1
fi

echo "===== Evaluating epoch $latest_epoch: $latest_ckpt (GPU $GPU) ====="

LOG="eval_v7_epoch${latest_epoch}.log"
CUDA_VISIBLE_DEVICES=$GPU $PY test.py \
    --cfg_file $CFG --batch_size 2 \
    --ckpt $latest_ckpt --extra_tag default \
    > $LOG 2>&1

echo ""
echo "===== Result (epoch $latest_epoch) ====="
grep -A3 "Car AP_R40@0.70, 0.70, 0.70" $LOG | tail -n 4
grep -A3 "Pedestrian AP_R40@0.50, 0.50, 0.50" $LOG | tail -n 4
grep -A3 "Cyclist AP_R40@0.50, 0.50, 0.50" $LOG | tail -n 4

echo ""
echo "===== Reference (pure sent fusion final epoch 80) ====="
echo "  Car_mod=78.26  Ped_mod=56.56  Cyc_mod=70.12"
echo ""
echo "Log: $LOG"
