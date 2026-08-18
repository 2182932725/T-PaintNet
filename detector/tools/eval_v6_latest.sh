#!/bin/bash
# v6 早停判断助手: 找到最新的 checkpoint 单独 evaluate 一次
# 用法: bash eval_v6_latest.sh [gpu_id]  (默认GPU=0)
# 输出: 完整 AP 指标 + Cyc/Ped moderate 3D 的判断结论
set -u
cd "$(dirname "$0")"

GPU=${1:-0}
CFG="cfgs/kitti_models/pointpillar_painted_v6.yaml"
CKPT_DIR="../output/kitti_models/pointpillar_painted_v6/default/ckpt"
PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"

# 找最新 checkpoint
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

echo "===== Evaluating epoch $latest_epoch: $latest_ckpt ====="
echo "===== Using GPU $GPU (single card, batch=2) ====="

LOG="eval_v6_epoch${latest_epoch}.log"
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
echo "===== Early-stopping decision (mod 3D IoU@0.5/0.5/0.5 for Ped/Cyc) ====="
car_mod=$(grep -A3 "Car AP_R40@0.70, 0.70, 0.70" $LOG | grep "^3d" | head -n1 | awk -F':' '{print $2}' | awk -F',' '{print $2}' | xargs)
ped_mod=$(grep -A3 "Pedestrian AP_R40@0.50, 0.50, 0.50" $LOG | grep "^3d" | head -n1 | awk -F':' '{print $2}' | awk -F',' '{print $2}' | xargs)
cyc_mod=$(grep -A3 "Cyclist AP_R40@0.50, 0.50, 0.50" $LOG | grep "^3d" | head -n1 | awk -F':' '{print $2}' | awk -F',' '{print $2}' | xargs)
echo "Car_mod = $car_mod  |  Ped_mod = $ped_mod  |  Cyc_mod = $cyc_mod"
echo ""
echo "Reference points (pure sent fusion at same epoch, approximate):"
echo "  epoch 30: Ped~52, Cyc~55"
echo "  epoch 40: Ped~54, Cyc~63"
echo "  epoch 80: Ped=56.56, Cyc=70.12"
echo ""
echo "Log saved to: $LOG"
