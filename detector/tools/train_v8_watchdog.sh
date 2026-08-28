#!/usr/bin/env bash
# =============================================================================
# v8 自动断点续训 + 动态空闲 GPU 选择的 watchdog 脚本
#
# 功能:
#   1. 自动断点续训: 每次重启都会找到最新 checkpoint, 用 --ckpt 续训
#   2. 动态空闲 GPU 选择: 训练启动前自动检测全部 GPU 的占用率,
#      优先选择"完全空闲"的两张卡; 若续训重启时原卡被别的任务占用, 会自动换到空闲卡
#   3. 僵尸检测: 若 log 文件超过 STALL_TIMEOUT 秒无更新, 判定训练卡死, kill 后自动重启
#   4. 达到 TOTAL_EPOCHS 后自动停止
#
# 用法:
#   bash train_v8_watchdog.sh
#   或后台:  nohup bash train_v8_watchdog.sh > watchdog_v8_console.log 2>&1 &
# =============================================================================
set -u

PY="pointpaint"
PYTHON="python"
CFG="cfgs/kitti_models/pointpillar_painted_v8.yaml"
EXTRA_TAG="default"

# 训练/重启参数
NUM_GPUS=2
TOTAL_EPOCHS=80
MAX_RESTARTS=30                 # 最大自动重启次数
RESTART_INTERVAL=10             # 每次重启前的等待秒数
STALL_TIMEOUT=1800              # 秒: log 超过此时间无更新则判定卡死 (30分钟)

BATCH_SIZE=2   # per-gpu=1: TITAN X 12GB 下 per-gpu=2 会 OOM (v8 验证过), 参考 v6 用 per-gpu=1 才稳定
WORKERS=4
LOG_FILE="train_v8.log"
PORT=29521

# 累计统计
declare -a USED_GPUS=()
restart_count=0

# ----------------------------------------------------------------------------
# 函数: 检测空闲 GPU (占用内存 < FREE_MEM_MB 且利用率 < FREE_UTIL_%)
# ----------------------------------------------------------------------------
FREE_MEM_MB=300
FREE_UTIL_PCT=5

get_free_gpus() {
    # 返回: 空闲的 GPU 索引列表 (一行, 空格分隔)
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
        | awk -F', ' -v mem="$FREE_MEM_MB" -v util="$FREE_UTIL_PCT" '
            {
                used=$2+0; u=$3+0;
                if (used < mem && u < util) print $1;
            }' | tr '\n' ' '
}

# ----------------------------------------------------------------------------
# 函数: 找到最新 checkpoint
# ----------------------------------------------------------------------------
find_latest_ckpt() {
    local ckpt_dir="output/kitti_models/pointpillar_painted_v8/${EXTRA_TAG}/ckpt"
    if [ ! -d "$ckpt_dir" ]; then
        echo ""
        return
    fi
    # 取数字最大的 epoch 作为最新 (注意 OpenPCDet 会保存 final/epoch 文件)
    ls "$ckpt_dir" | grep -oE 'epoch_[0-9]+\.pth' | sort -t_ -k2 -n | tail -1
}

# ----------------------------------------------------------------------------
# 函数: 训练完成判断 (最新 ckpt epoch >= TOTAL_EPOCHS)
# ----------------------------------------------------------------------------
training_done() {
    local latest=$(find_latest_ckpt)
    if [ -z "$latest" ]; then
        return 1
    fi
    local ep=$(echo "$latest" | grep -oE '[0-9]+' | head -1)
    if [ "$ep" -ge "$TOTAL_EPOCHS" ]; then
        return 0
    fi
    return 1
}

# ----------------------------------------------------------------------------
# 单实例锁: 防止多个 watchdog 实例互相干扰 (这是之前训练卡死的根因)
# ----------------------------------------------------------------------------
LOCK_FILE="/tmp/train_v8_watchdog.lock"
if [ -e "$LOCK_FILE" ]; then
    old_pid=$(cat "$LOCK_FILE" 2>/dev/null)
    if kill -0 "$old_pid" 2>/dev/null; then
        echo "[watchdog] 检测到另一个 watchdog 实例 (PID=$old_pid) 正在运行, 本实例退出, 避免冲突。"
        exit 0
    else
        echo "[watchdog] 清除失效的锁文件"
        rm -f "$LOCK_FILE"
    fi
fi
echo $$ > "$LOCK_FILE"
trap 'rm -f "$LOCK_FILE"' EXIT

# ----------------------------------------------------------------------------
# 启动前清理: 杀掉所有残留的 v8 训练/launch 进程, 释放 GPU (防止冲突)
# ----------------------------------------------------------------------------
echo "[watchdog] 启动前清理残留的 v8 训练进程..."
pkill -9 -f "train.py.*pointpillar_painted_v8" 2>/dev/null
pkill -9 -f "torch.distributed.launch.*pointpillar_painted_v8" 2>/dev/null
pkill -9 -f "distributed.launch.*pointpillar_painted_v8" 2>/dev/null
sleep 5

# ----------------------------------------------------------------------------
# 主循环
# ----------------------------------------------------------------------------
echo "=============================================="
echo "[watchdog] v8 训练守护启动 @ $(date '+%F %T')"
echo "[watchdog] CFG=$CFG  TOTAL_EPOCHS=$TOTAL_EPOCHS  MAX_RESTARTS=$MAX_RESTARTS"
echo "=============================================="

while true; do
    # 1. 若已训到目标 epoch, 停止
    if training_done; then
        echo "[watchdog] 已达到 $TOTAL_EPOCHS epoch, 训练完成, 退出。"
        break
    fi

    # 2. 达到最大重启次数, 放弃
    if [ "$restart_count" -ge "$MAX_RESTARTS" ]; then
        echo "[watchdog] 达到最大重启次数 $MAX_RESTARTS, 放弃并退出。"
        break
    fi

    # 3. 动态检测空闲 GPU
    FREE_GPUS=$(get_free_gpus)
    if [ -z "$FREE_GPUS" ]; then
        echo "[watchdog] $(date '+%F %T') 没有足够的空闲 GPU, 等待 60s 后重试..."
        sleep 60
        continue
    fi
    # 取前 NUM_GPUS 张空闲卡
    GPU_LIST=$(echo "$FREE_GPUS" | awk -v n="$NUM_GPUS" '{for(i=1;i<=n&&i<=NF;i++) printf "%s%s", (i>1?",":""), $i} ')
    if [ -z "$GPU_LIST" ]; then
        echo "[watchdog] 空闲 GPU 不足 $NUM_GPUS 张, 等待 60s..."
        sleep 60
        continue
    fi
    echo "[watchdog] $(date '+%F %T') 检测到空闲 GPU: [$GPU_LIST]"

    # 4. 找最新 ckpt 续训
    LATEST_CKPT=$(find_latest_ckpt)
    CKPT_ARG=""
    if [ -n "$LATEST_CKPT" ]; then
        CKPT_ARG="--ckpt output/kitti_models/pointpillar_painted_v8/${EXTRA_TAG}/ckpt/$LATEST_CKPT"
        echo "[watchdog] 从 checkpoint $LATEST_CKPT 断点续训"
    else
        echo "[watchdog] 无已有 checkpoint, 从头开始训练"
    fi

    # 5. 启动训练 (多卡 DDP, 用 torch.distributed.launch)
    echo "[watchdog] $(date '+%F %T') 启动训练 (第 $restart_count 次重启) ..."
    CUDA_VISIBLE_DEVICES="$GPU_LIST" conda run -n "$PY" --no-capture-output "$PYTHON" -m torch.distributed.launch \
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
    echo "[watchdog] 训练 PID=$TRAIN_PID, GPU=[$GPU_LIST], 分布式(per-gpu=$((BATCH_SIZE/NUM_GPUS)))"

    # 6. 僵尸检测: 等待训练结束或卡死
    last_mtime=$(date +%s)
    while kill -0 "$TRAIN_PID" 2>/dev/null; do
        sleep 60
        if [ -f "$LOG_FILE" ]; then
            cur_mtime=$(stat -c %Y "$LOG_FILE")
            if [ $((cur_mtime - last_mtime)) -gt "$STALL_TIMEOUT" ]; then
                echo "[watchdog] $(date '+%F %T') 检测到训练卡死 (log $STALL_TIMEOUT 秒无更新), 强制 kill PID=$TRAIN_PID"
                kill -9 "$TRAIN_PID" 2>/dev/null
                pkill -9 -f "pointpillar_painted_v8" 2>/dev/null
                sleep 5
                break
            fi
            last_mtime=$cur_mtime
        fi
    done

    # 7. 训练进程退出, 检查是完成还是异常
    #    确保 kill 掉所有残留的 torch.distributed.launch worker, 释放 GPU
    pkill -9 -f "pointpillar_painted_v8" 2>/dev/null
    sleep 3

    if training_done; then
        echo "[watchdog] 训练完成, 退出。"
        break
    fi

    restart_count=$((restart_count + 1))
    echo "[watchdog] $(date '+%F %T') 训练进程结束 (restart_count=$restart_count/$MAX_RESTARTS), 等待 ${RESTART_INTERVAL}s 后自动续训..."
    sleep "$RESTART_INTERVAL"
done

echo "[watchdog] 守护脚本退出 @ $(date '+%F %T')"
