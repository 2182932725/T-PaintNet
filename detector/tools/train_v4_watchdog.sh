#!/bin/bash
# 自动续训守护脚本 v4
# - 每次训练前找出最新 checkpoint 自动 resume
# - OOM 崩溃后 60 秒内自动重启
# - 达到 40 epoch 或连续 20 次崩溃后停止
# 用法: nohup bash train_v4_watchdog.sh > watchdog.log 2>&1 &

set -u
cd "$(dirname "$0")"

CFG="cfgs/kitti_models/pointpillar_painted_topk_v4.yaml"
EXTRA_TAG="default"
CKPT_DIR="../output/kitti_models/pointpillar_painted_topk_v4/${EXTRA_TAG}/ckpt"
LOG_PREFIX="train_topk_v4"
PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"
TOTAL_EPOCHS=40
MAX_RESTARTS=20
GPU_LIST="2,3"
NUM_GPU=2
BATCH_SIZE=2         # 双卡 → per-gpu = 1
WORKERS=2
PORT=29517

restart_count=0

while true; do
    # 找出最新 checkpoint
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

    if [ "$latest_epoch" -ge "$TOTAL_EPOCHS" ]; then
        echo "[$(date)] Training COMPLETED (epoch $latest_epoch >= $TOTAL_EPOCHS). Exit."
        break
    fi

    if [ "$restart_count" -ge "$MAX_RESTARTS" ]; then
        echo "[$(date)] Reached MAX_RESTARTS=$MAX_RESTARTS. Give up."
        break
    fi

    # 组装命令
    CKPT_ARG=""
    if [ -n "$latest_ckpt" ]; then
        CKPT_ARG="--ckpt $latest_ckpt"
        echo "[$(date)] Resume from epoch $latest_epoch: $latest_ckpt"
    else
        echo "[$(date)] Fresh start (no checkpoint found)"
    fi

    LOG_FILE="${LOG_PREFIX}.log"
    STAMP=$(date +%Y%m%d_%H%M%S)
    ARCHIVE_LOG="${LOG_PREFIX}_run${restart_count}_${STAMP}.log"

    echo "[$(date)] Starting training (restart_count=$restart_count) → $LOG_FILE"
    CUDA_VISIBLE_DEVICES=$GPU_LIST $PY -m torch.distributed.launch \
        --nproc_per_node=$NUM_GPU --master_port=$PORT \
        train.py --launcher pytorch \
        --cfg_file $CFG --batch_size $BATCH_SIZE --workers $WORKERS \
        --extra_tag $EXTRA_TAG --max_ckpt_save_num 45 \
        $CKPT_ARG > "$LOG_FILE" 2>&1
    exit_code=$?

    # 归档本次 run 的 log
    cp "$LOG_FILE" "$ARCHIVE_LOG" 2>/dev/null

    if [ "$exit_code" -eq 0 ]; then
        echo "[$(date)] Training exited normally (exit 0). Check if reached $TOTAL_EPOCHS."
    else
        echo "[$(date)] Training crashed (exit $exit_code). Sleeping 60s before restart."
        sleep 60
        # 清残留进程 & 显存
        pkill -9 -f "train.py.*pointpillar_painted_topk_v4" 2>/dev/null
        sleep 10
    fi

    restart_count=$((restart_count + 1))
done

echo "[$(date)] Watchdog END. restarts=$restart_count"
