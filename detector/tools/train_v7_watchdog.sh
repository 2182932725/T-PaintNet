#!/bin/bash
# 自动续训守护脚本 v7 (Class-adaptive Focal Loss)
set -u
cd "$(dirname "$0")"

CFG="cfgs/kitti_models/pointpillar_painted_v7.yaml"
EXTRA_TAG="default"
CKPT_DIR="../output/kitti_models/pointpillar_painted_v7/${EXTRA_TAG}/ckpt"
LOG_PREFIX="train_v7"
PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"
TOTAL_EPOCHS=80
MAX_RESTARTS=20
GPU_LIST="2,3"
NUM_GPU=2
BATCH_SIZE=4         # 双卡 → per-gpu = 2 (与目标基线一致, Focal Loss 不吃额外显存)
WORKERS=4
PORT=29520
STALL_TIMEOUT=1200   # 20 分钟无 log 更新 = 僵尸, 触发 restart

restart_count=0

zombie_watcher() {
    local log_file=$1
    local watched_pid=$2
    while kill -0 $watched_pid 2>/dev/null; do
        sleep 60
        [ -f "$log_file" ] || continue
        local mtime=$(stat -c %Y "$log_file")
        local now=$(date +%s)
        local idle=$((now - mtime))
        if [ "$idle" -gt "$STALL_TIMEOUT" ]; then
            echo "[$(date)] ZOMBIE DETECTED: log idle for ${idle}s (>${STALL_TIMEOUT}s), killing pid $watched_pid"
            kill -9 $watched_pid 2>/dev/null
            pkill -9 -f "train.py.*pointpillar_painted_v7" 2>/dev/null
            return
        fi
    done
}

while true; do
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
        --extra_tag $EXTRA_TAG --max_ckpt_save_num 90 \
        $CKPT_ARG > "$LOG_FILE" 2>&1 &
    train_pid=$!

    zombie_watcher "$LOG_FILE" "$train_pid" &
    zombie_pid=$!

    wait $train_pid
    exit_code=$?
    kill $zombie_pid 2>/dev/null

    cp "$LOG_FILE" "$ARCHIVE_LOG" 2>/dev/null

    if [ "$exit_code" -eq 0 ]; then
        echo "[$(date)] Training exited normally (exit 0)."
    else
        echo "[$(date)] Training crashed/killed (exit $exit_code). Sleeping 60s before restart."
        sleep 60
        pkill -9 -f "train.py.*pointpillar_painted_v7" 2>/dev/null
        sleep 10
    fi

    restart_count=$((restart_count + 1))
done

echo "[$(date)] Watchdog END. restarts=$restart_count"
