#!/usr/bin/env bash
# =============================================================================
# v10 自动断点续训 + 动态空闲 GPU 选择 + 损坏ckpt检测的 watchdog 脚本
#
# 功能:
#   1. 固定工作目录到脚本所在 tools/ 目录 (避免相对路径失效)
#   2. 自动断点续训: 每次重启找到最新完好 ckpt, 用 --ckpt ../output/... 续训
#   3. 动态空闲 GPU 选择: 启动前检测全部 GPU, 自动选两张空闲卡, 被占用则换卡
#   4. 损坏 ckpt 检测: 跳过 <1MB 的不完整文件, 避免反复加载损坏 ckpt 崩溃
#   5. 僵尸检测: log 超时无更新则 kill 重启
#   6. 单实例锁 + 启动前清理, 防止多 watchdog 冲突
#   7. 达到 TOTAL_EPOCHS 自动停止
#
# 用法:  nohup bash train_v10_watchdog.sh > watchdog_v10_console.log 2>&1 &
# =============================================================================
set -u

# === 固定工作目录到脚本所在目录 (tools/) ===
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
echo "[watchdog] 工作目录: $(pwd)"

PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"   # 绝对路径, 不用 conda run (v7 成功经验)
CFG="cfgs/kitti_models/pointpillar_painted_v10.yaml"
EXTRA_TAG="default"
CKPT_DIR="../output/kitti_models/pointpillar_painted_v10/${EXTRA_TAG}/ckpt"

# 训练/重启参数
NUM_GPUS=2
TOTAL_EPOCHS=80
MAX_RESTARTS=30
RESTART_INTERVAL=10
STALL_TIMEOUT=1800

BATCH_SIZE=2   # per-gpu=1, TITAN X 12GB 下稳定
WORKERS=4
LOG_FILE="train_v10.log"
PORT=29524

MIN_CKPT_SIZE=1048576   # 1MB, 小于此视为损坏
restart_count=0

# ----------------------------------------------------------------------------
# 检测空闲 GPU
# ----------------------------------------------------------------------------
get_free_gpus() {
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
        | awk -F', ' '{ used=$2+0; u=$3+0; if (used < 300 && u < 5) print $1; }' | tr '\n' ' '
}

# ----------------------------------------------------------------------------
# 找最新完好 ckpt (跳过损坏)
# ----------------------------------------------------------------------------
find_latest_ckpt() {
    [ -d "$CKPT_DIR" ] || { echo ""; return; }
    local f fpath fsize
    for f in $(ls "$CKPT_DIR" | grep -oE 'checkpoint_epoch_[0-9]+\.pth' | sort -t_ -k3 -n -r); do
        fpath="$CKPT_DIR/$f"
        fsize=$(stat -c %s "$fpath" 2>/dev/null || echo 0)
        if [ "$fsize" -ge "$MIN_CKPT_SIZE" ]; then
            echo "$f"; return
        fi
    done
    echo ""
}

training_done() {
    local latest=$(find_latest_ckpt)
    [ -z "$latest" ] && return 1
    local ep=$(echo "$latest" | grep -oE '[0-9]+' | head -1)
    [ "$ep" -ge "$TOTAL_EPOCHS" ] && return 0 || return 1
}

# ----------------------------------------------------------------------------
# 单实例锁
# ----------------------------------------------------------------------------
LOCK_FILE="/tmp/train_v10_watchdog.lock"
if [ -e "$LOCK_FILE" ]; then
    old_pid=$(cat "$LOCK_FILE" 2>/dev/null)
    if kill -0 "$old_pid" 2>/dev/null; then
        echo "[watchdog] 已有 watchdog (PID=$old_pid) 运行, 退出。"; exit 0
    fi
    rm -f "$LOCK_FILE"
fi
echo $$ > "$LOCK_FILE"
trap 'rm -f "$LOCK_FILE"' EXIT

# ----------------------------------------------------------------------------
# 启动前清理
# ----------------------------------------------------------------------------
echo "[watchdog] 启动前清理残留 v10 进程..."
pkill -9 -f "pointpillar_painted_v10" 2>/dev/null
sleep 5

echo "=============================================="
echo "[watchdog] v10 训练守护启动 @ $(date '+%F %T')"
echo "[watchdog] CFG=$CFG  TOTAL_EPOCHS=$TOTAL_EPOCHS"
echo "=============================================="

while true; do
    training_done && { echo "[watchdog] 已到 $TOTAL_EPOCHS epoch, 完成退出。"; break; }
    [ "$restart_count" -ge "$MAX_RESTARTS" ] && { echo "[watchdog] 达最大重启次数, 退出。"; break; }

    FREE_GPUS=$(get_free_gpus)
    if [ -z "$FREE_GPUS" ]; then
        echo "[watchdog] $(date '+%F %T') 无空闲 GPU, 60s 后重试..."; sleep 60; continue
    fi
    GPU_LIST=$(echo "$FREE_GPUS" | awk -v n="$NUM_GPUS" '{for(i=1;i<=n&&i<=NF;i++) printf "%s%s",(i>1?",":""),$i}')
    [ -z "$GPU_LIST" ] && { echo "[watchdog] 空闲 GPU 不足, 60s 重试..."; sleep 60; continue; }
    echo "[watchdog] $(date '+%F %T') 空闲 GPU: [$GPU_LIST]"

    LATEST_CKPT=$(find_latest_ckpt)
    CKPT_ARG=""
    if [ -n "$LATEST_CKPT" ]; then
        CKPT_ARG="--ckpt $CKPT_DIR/$LATEST_CKPT"
        echo "[watchdog] 从 $LATEST_CKPT 断点续训"
    else
        echo "[watchdog] 无 ckpt, 从头训练"
    fi

    echo "[watchdog] $(date '+%F %T') 启动训练 (第 $restart_count 次重启)..."
    CUDA_VISIBLE_DEVICES="$GPU_LIST" "$PY" -m torch.distributed.launch \
        --nproc_per_node="$NUM_GPUS" --master_port="$PORT" \
        train.py \
        --launcher pytorch \
        --cfg_file "$CFG" \
        --batch_size "$BATCH_SIZE" \
        --workers "$WORKERS" \
        --extra_tag "$EXTRA_TAG" \
        --tcp_port "$PORT" \
        $CKPT_ARG \
        > "$LOG_FILE" 2>&1 &
    TRAIN_PID=$!
    echo "[watchdog] 训练 PID=$TRAIN_PID, GPU=[$GPU_LIST], per-gpu=$((BATCH_SIZE/NUM_GPUS))"

    # 僵尸检测
    last_mtime=$(date +%s)
    while kill -0 "$TRAIN_PID" 2>/dev/null; do
        sleep 60
        if [ -f "$LOG_FILE" ]; then
            cur_mtime=$(stat -c %Y "$LOG_FILE")
            if [ $((cur_mtime - last_mtime)) -gt "$STALL_TIMEOUT" ]; then
                echo "[watchdog] $(date '+%F %T') 训练卡死, kill PID=$TRAIN_PID"
                kill -9 "$TRAIN_PID" 2>/dev/null
                pkill -9 -f "pointpillar_painted_v10" 2>/dev/null
                sleep 5; break
            fi
            last_mtime=$cur_mtime
        fi
    done

    pkill -9 -f "pointpillar_painted_v10" 2>/dev/null
    sleep 3

    training_done && { echo "[watchdog] 训练完成, 退出。"; break; }

    restart_count=$((restart_count + 1))
    echo "[watchdog] $(date '+%F %T') 进程结束 (restart=$restart_count/$MAX_RESTARTS), ${RESTART_INTERVAL}s 后续训..."
    sleep "$RESTART_INTERVAL"
done

echo "[watchdog] 守护退出 @ $(date '+%F %T')"
