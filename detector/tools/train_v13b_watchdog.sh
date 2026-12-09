#!/usr/bin/env bash
# =============================================================================
# v13b 自动断点续训 + 动态空闲 GPU 选择 + 损坏ckpt检测的 watchdog 脚本
#
# 功能:
#   1. 固定工作目录到脚本所在 tools/ 目录 (避免相对路径失效)
#   2. 自动断点续训: 每次重启找到最新完好 ckpt, 用 --ckpt ../output/... 续训
#   3. 动态空闲 GPU 选择: 启动前检测全部 GPU, 自动选两张空闲卡, 被占用则换卡
#   4. 损坏 ckpt 检测: 跳过不完整文件, 避免反复加载损坏 ckpt 崩溃
#   5. 僵尸检测: 同时监控 train_v13b.log 与 log_train_*.txt 的更新时间,
#      评估阶段日志只写 log_train_*.txt, 不会被误判为卡死
#   6. 单实例锁 + 启动前清理, 防止多 watchdog 冲突
#   7. 达到 TOTAL_EPOCHS 自动停止
#
# 修复记录 (解决"训练到最后一轮反复重启"):
#   [BUG-1] 僵尸检测只 stat train_v13b.log。训练完进入评估后训练日志不再更新,
#           30 分钟后误判卡死并 kill -9, 导致第80轮被打断, ckpt_80 存不下来。
#           修复: 卡死判定取 train_v13b.log 与最新 log_train_*.txt 的较大 mtime,
#           并额外判断训练子进程是否仍在。
#   [BUG-2] pkill -9 -f "pointpillar_painted_v13b" 会匹配到启动命令行自身,
#           launch 父进程退出但 train.py 子进程仍存活时会被误杀。
#           修复: 改为按 PID / 进程树精确 kill。
#   [BUG-3] training_done() 只认 >= TOTAL_EPOCHS 的 ckpt, 第80轮 ckpt 未落盘时
#           永远判定未完成, 无限重启。修复: 增加"连续 N 次重启 ckpt 未前进则
#           判定训练已结束"的兜底。
#   [BUG-4] 未传 --max_ckpt_save_num, 默认 30, 保存第80轮时会先删除 epoch_50,
#           此时若进程被杀则既丢 50 又没 80。修复: 显式传 40。
#
# 用法:  nohup bash train_v13b_watchdog.sh > watchdog_v13b_console.log 2>&1 &
# =============================================================================
set -u

# === 固定工作目录到脚本所在目录 (tools/) ===
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1
echo "[watchdog] 工作目录: $(pwd)"

PY="/home/study/anaconda/anaconda3/envs/pointpaint/bin/python"
CFG="cfgs/kitti_models/pointpillar_painted_v13b.yaml"
EXTRA_TAG="default"
CKPT_DIR="../output/kitti_models/pointpillar_painted_v13b/${EXTRA_TAG}/ckpt"
OUTPUT_DIR="../output/kitti_models/pointpillar_painted_v13b/${EXTRA_TAG}"

# 训练/重启参数
NUM_GPUS=2
TOTAL_EPOCHS=80
MAX_RESTARTS=30
RESTART_INTERVAL=10
STALL_TIMEOUT=3600
STALL_TOLERANCE=3

BATCH_SIZE=2
WORKERS=4
LOG_FILE="train_v13b.log"
PORT=29528

MIN_CKPT_SIZE=10485760
MAX_CKPT_SAVE_NUM=40
NO_PROGRESS_LIMIT=3
restart_count=0
no_progress_count=0
last_seen_ckpt=""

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
    # [BUG-5] 仅靠绝对大小阈值无法识别"写入中断"产生的残缺 ckpt
    #   (实测: epoch_48 写入时被杀, 大小为 46MB, 仍大于 MIN_CKPT_SIZE=10MB,
    #    导致 watchdog 反复加载它并崩溃, 训练无法继续)。
    #   修复: 以本目录内最大的 ckpt 大小为基准, 小于其 90% 视为残缺并跳过。
    local max_size=0
    for f in $(ls "$CKPT_DIR" | grep -oE 'checkpoint_epoch_[0-9]+\.pth'); do
        fsize=$(stat -c %s "$CKPT_DIR/$f" 2>/dev/null || echo 0)
        [ "$fsize" -gt "$max_size" ] && max_size=$fsize
    done
    local size_thresh=$MIN_CKPT_SIZE
    if [ "$max_size" -gt 0 ]; then
        local rel=$(( max_size * 90 / 100 ))
        [ "$rel" -gt "$size_thresh" ] && size_thresh=$rel
    fi

    for f in $(ls "$CKPT_DIR" | grep -oE 'checkpoint_epoch_[0-9]+\.pth' | sort -t_ -k3 -n -r); do
        fpath="$CKPT_DIR/$f"
        fsize=$(stat -c %s "$fpath" 2>/dev/null || echo 0)
        if [ "$fsize" -ge "$size_thresh" ]; then
            echo "$f"; return
        fi
    done
    echo ""
}

# ----------------------------------------------------------------------------
# 最新活动时间: train_v13b.log 与最新 log_train_*.txt 取较大 mtime
# ----------------------------------------------------------------------------
latest_activity_time() {
    local t1=0
    local t2=0
    local f
    local tf
    if [ -f "$LOG_FILE" ]; then
        t1=$(stat -c %Y "$LOG_FILE" 2>/dev/null || echo 0)
    fi
    for f in "$OUTPUT_DIR"/log_train_*.txt; do
        if [ -f "$f" ]; then
            tf=$(stat -c %Y "$f" 2>/dev/null || echo 0)
            if [ "$tf" -gt "$t2" ]; then
                t2="$tf"
            fi
        fi
    done
    if [ "$t2" -gt "$t1" ]; then
        echo "$t2"
    else
        echo "$t1"
    fi
}

# ----------------------------------------------------------------------------
# 精确 kill 训练进程树
# ----------------------------------------------------------------------------
kill_train_tree() {
    local pid="$1"
    if [ -z "$pid" ]; then
        return 0
    fi
    local children
    children=$(pgrep -P "$pid" 2>/dev/null || true)
    local c
    for c in $children; do
        pkill -9 -P "$c" 2>/dev/null
        kill -9 "$c" 2>/dev/null
    done
    kill -9 "$pid" 2>/dev/null
}

training_done() {
    local latest
    latest=$(find_latest_ckpt)
    if [ -z "$latest" ]; then
        return 1
    fi
    local ep
    ep=$(echo "$latest" | grep -oE '[0-9]+' | head -1)
    if [ "$ep" -ge "$TOTAL_EPOCHS" ]; then
        return 0
    fi
    return 1
}

# ----------------------------------------------------------------------------
# 单实例锁
# ----------------------------------------------------------------------------
LOCK_FILE="/tmp/train_v13b_watchdog.lock"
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
echo "[watchdog] 启动前清理残留 v13b 进程..."
pkill -9 -f "train.py.*pointpillar_painted_v13b" 2>/dev/null
pkill -9 -f "torch.distributed.launch.*pointpillar_painted_v13b" 2>/dev/null
sleep 5

echo "=============================================="
echo "[watchdog] v13b 训练守护启动 @ $(date '+%F %T')"
echo "[watchdog] CFG=$CFG  TOTAL_EPOCHS=$TOTAL_EPOCHS"
echo "[watchdog] STALL_TIMEOUT=${STALL_TIMEOUT}s  MAX_CKPT_SAVE_NUM=$MAX_CKPT_SAVE_NUM"
echo "=============================================="

while true; do
    if training_done; then
        echo "[watchdog] 已到 $TOTAL_EPOCHS epoch, 完成退出。"
        break
    fi
    if [ "$restart_count" -ge "$MAX_RESTARTS" ]; then
        echo "[watchdog] 达最大重启次数, 退出。"
        break
    fi

    FREE_GPUS=$(get_free_gpus)
    if [ -z "$FREE_GPUS" ]; then
        echo "[watchdog] $(date '+%F %T') 无空闲 GPU, 60s 后重试..."
        sleep 60
        continue
    fi
    GPU_LIST=$(echo "$FREE_GPUS" | awk -v n="$NUM_GPUS" '{for(i=1;i<=n&&i<=NF;i++) printf "%s%s",(i>1?",":""),$i}')
    if [ -z "$GPU_LIST" ]; then
        echo "[watchdog] 空闲 GPU 不足, 60s 重试..."
        sleep 60
        continue
    fi
    echo "[watchdog] $(date '+%F %T') 空闲 GPU: [$GPU_LIST]"

    LATEST_CKPT=$(find_latest_ckpt)
    CKPT_ARG=""
    if [ -n "$LATEST_CKPT" ]; then
        CKPT_ARG="--ckpt $CKPT_DIR/$LATEST_CKPT"
        echo "[watchdog] 从 $LATEST_CKPT 断点续训"

        if [ -n "$last_seen_ckpt" ] && [ "$LATEST_CKPT" = "$last_seen_ckpt" ]; then
            no_progress_count=$((no_progress_count + 1))
            echo "[watchdog] 警告: ckpt 未前进 ($no_progress_count/$NO_PROGRESS_LIMIT)"
        else
            no_progress_count=0
        fi
        last_seen_ckpt="$LATEST_CKPT"

        if [ "$no_progress_count" -ge "$NO_PROGRESS_LIMIT" ]; then
            echo "[watchdog] 连续 $NO_PROGRESS_LIMIT 次重启未产生新 ckpt, 判定训练已结束, 退出。"
            break
        fi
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
        --max_ckpt_save_num "$MAX_CKPT_SAVE_NUM" \
        $CKPT_ARG \
        > "$LOG_FILE" 2>&1 &
    TRAIN_PID=$!
    echo "[watchdog] 训练 PID=$TRAIN_PID, GPU=[$GPU_LIST], per-gpu=$((BATCH_SIZE/NUM_GPUS))"

    # 僵尸检测: 同时看日志活动时间与训练子进程
    last_mtime=$(latest_activity_time)
    stall_hits=0
    while kill -0 "$TRAIN_PID" 2>/dev/null; do
        sleep 60
        child_cnt=$(pgrep -P "$TRAIN_PID" 2>/dev/null | wc -l)
        cur_mtime=$(latest_activity_time)
        if [ "$cur_mtime" -gt "$last_mtime" ]; then
            stall_hits=0
            last_mtime="$cur_mtime"
        else
            idle=$(( $(date +%s) - last_mtime ))
            if [ "$idle" -gt "$STALL_TIMEOUT" ]; then
                stall_hits=$((stall_hits + 1))
                echo "[watchdog] $(date '+%F %T') 无日志更新 ${idle}s (累计 $stall_hits/$STALL_TOLERANCE, 子进程数=$child_cnt)"
                if [ "$stall_hits" -ge "$STALL_TOLERANCE" ]; then
                    echo "[watchdog] $(date '+%F %T') 判定卡死, kill 进程树 PID=$TRAIN_PID"
                    kill_train_tree "$TRAIN_PID"
                    sleep 5
                    break
                fi
                last_mtime=$(date +%s)
            else
                stall_hits=0
            fi
        fi
    done

    if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
        for p in $(pgrep -f "train.py --local_rank" 2>/dev/null || true); do
            ppid=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
            if [ "$ppid" = "1" ]; then
                echo "[watchdog] 清理孤儿 train.py PID=$p"
                kill -9 "$p" 2>/dev/null
            fi
        done
    fi
    sleep 3

    if training_done; then
        echo "[watchdog] 训练完成, 退出。"
        break
    fi

    restart_count=$((restart_count + 1))
    echo "[watchdog] $(date '+%F %T') 进程结束 (restart=$restart_count/$MAX_RESTARTS), ${RESTART_INTERVAL}s 后续训..."
    sleep "$RESTART_INTERVAL"
done

echo "[watchdog] 守护退出 @ $(date '+%F %T')"
