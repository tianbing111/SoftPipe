#!/bin/bash
###############################################################################
# run_gsm8k_sft_param_sweep.sh
#
# SPAWN_THRESHOLD × COMMIT_THRESHOLD 参数扫描脚本
# 专门测试 flowblock_sft_phase1 方法在不同阈值组合下的表现。
#
# 测试方法:
#   - flowblock_sft_fixed_w2   (Fixed Window, W=2)
#   - flowblock_sft_fixed_w4   (Fixed Window, W=4)
#   - flowblock_sft_gated_w2   (Gated Spawn, W=2)
#   - flowblock_sft_gated_w4   (Gated Spawn, W=4)
#
# 每组 (SPAWN, COMMIT) 参数组合生成独立的结果目录:
#   benchmark_outputs/SFT_Sweep_SpawnX_CommitY/
#
# Usage:
#   bash run_gsm8k_sft_param_sweep.sh
#
# Useful env overrides:
#   NUM_SAMPLES=300              # 每种方法的评估样本数
#   SPAWN_VALUES="0.3 0.4 0.5"  # 自定义 SPAWN_THRESHOLD 取值
#   COMMIT_VALUES="0.7 0.8 0.9" # 自定义 COMMIT_THRESHOLD 取值
###############################################################################

set -euo pipefail

# 杀掉已有的 GPU 占用程序，释放显存给评估使用
pkill -9 -f gpu_occupier 2>/dev/null && echo "[INFO] 已终止残留的 gpu_occupier 进程" || true
sleep 2

export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=1
export TRANSFORMERS_TRUST_REMOTE_CODE=1
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}/../python:${PYTHONPATH:-}"

# ─── 模型路径 ────────────────────────────────────────────────────────────────
DEFAULT_FlowBlockSFT_MATH_PATH="${FlowBlockSFT_MODEL_PATH:-/path/to/local_saved_model/FlowBlockSFT-Math-16B/}"

# ─── 设备配置 ────────────────────────────────────────────────────────────────
DEFAULT_GPUS="${GPUS:-0}"
DEFAULT_TP_SIZE="${TP_SIZE:-1}"

# ─── 评估参数 ────────────────────────────────────────────────────────────────
TASK="gsm8k_llada_mini"
LENGTH="${LENGTH:-2048}"
BLOCK_LENGTH="${BLOCK_LENGTH:-32}"
CACHE="prefix"
WARMUP_TIMES=0
PREFIX_LOOK=0
AFTER_LOOK=0
USE_COMPILE="${USE_COMPILE:-True}"
USE_CUDAGRAPH="${USE_CUDAGRAPH:-False}"
USE_BD=True
MODEL_TYPE="llada2"
MASTER_PORT_BASE="${MASTER_PORT:-23459}"
SAVE_SAMPLES=True
BATCH_SIZE=1
NUM_SAMPLES="${NUM_SAMPLES:-500}"

# ─── 参数扫描配置 ────────────────────────────────────────────────────────────
SPAWN_VALUES="${SPAWN_VALUES:-0.4 0.45 0.5 0.6}"
COMMIT_VALUES="${COMMIT_VALUES:-0.6 0.7 0.8}"
# 多 seed 重复以测量运行间方差。FlowBlock 的 gated spawn 在 bf16 数值抖动下
# 会放大成轨迹分叉，单次结果有 ±2-3pp 的噪声，需要多 seed 取均值/标准差。
SEEDS="${SEEDS:-42 43 44}"
FIXED_WINDOWS=""
GATED_WINDOWS="2 4"

PROFILE_ATTENTION="${PROFILE_ATTENTION:-False}"
ATTENTION_LAYERS="${ATTENTION_LAYERS:-0;24;55}"

if [[ "${PROFILE_ATTENTION}" =~ ^([Tt]rue|1|[Yy]es)$ ]]; then
    USE_CUDAGRAPH=False
fi

# ─── 目录结构 ────────────────────────────────────────────────────────────────
DINFER_PKG_DIR="${SCRIPT_DIR}/../python/dinfer"
DECODE_DIR="${DINFER_PKG_DIR}/decoding"
DECODE_ORIGIN_DIR="${DINFER_PKG_DIR}/decoding_llada_origin"
DECODE_BACKUP_DIR="${DINFER_PKG_DIR}/_decoding_dmax_backup"

RUN_INDEX=0

# ─── decoding 目录恢复（安全兜底，防止残留 backup） ──────────────────────────
restore_decoding() {
    if [ -d "${DECODE_BACKUP_DIR}" ]; then
        rm -rf "${DECODE_DIR}"
        mv "${DECODE_BACKUP_DIR}" "${DECODE_DIR}"
    fi
}

# ─── GPU 占用程序 EXIT 钩子 ──────────────────────────────────────────────────
GPU_OCCUPIER="/opt/redaccel/examples/gpu_occupier"

on_exit() {
    local code=$?
    restore_decoding
    if [[ -x "${GPU_OCCUPIER}" ]]; then
        if [[ "${code}" -eq 0 ]]; then
            echo "[INFO] 参数扫描完成 (exit_code=0)，启动 GPU 占用程序..."
        else
            echo "[WARN] 参数扫描异常退出 (exit_code=${code})，仍然启动 GPU 占用程序..."
        fi
        export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
        echo "[INFO] GPU 占用程序已启动 (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}): ${GPU_OCCUPIER}"
        echo "[INFO] 如需停止请执行: pkill -f gpu_occupier"
        exec "${GPU_OCCUPIER}"
    else
        echo "[WARN] GPU 占用程序不存在或无执行权限: ${GPU_OCCUPIER}"
        echo "[INFO] 参数扫描已结束 (exit_code=${code})，请手动处理 GPU 资源"
    fi
}

trap on_exit EXIT

next_port() {
    RUN_INDEX=$((RUN_INDEX + 1))
    echo $((MASTER_PORT_BASE + RUN_INDEX))
}

# ─── 核心评估函数 ────────────────────────────────────────────────────────────
run_eval() {
    local METHOD_NAME="$1"
    local MODEL_PATH="$2"
    local GPUS="$3"
    local TP_SIZE="$4"
    local PARALLEL_DECODING="$5"
    local THRESHOLD="$6"
    local LOW_THRESHOLD="$7"
    local CONT_WEIGHT="$8"
    local USE_CREDIT="$9"
    local PHASE1_ENABLE="${10}"
    local PHASE1_W="${11}"
    local PHASE1_GATED="${12}"
    local PHASE1_REFERENCE="${13}"
    local SPAWN_TH="${14}"
    local COMMIT_TH="${15}"
    local PHASE1_REFERENCE_ARG="${PHASE1_REFERENCE:-none}"
    local EVAL_SCRIPT="eval_dinfer_sglang.py"

    local OUTPUT_DIR="${BASE_OUTPUT_DIR}/${METHOD_NAME}"
    local OUTPUT_PATH="${OUTPUT_DIR}/${TASK}"
    local CUDA_DEVS
    CUDA_DEVS=$(echo "${GPUS}" | tr ';' ',')
    export CUDA_VISIBLE_DEVICES="${CUDA_DEVS}"
    mkdir -p "${OUTPUT_PATH}"

    local LIMIT_ARGS=""
    if [ -n "${NUM_SAMPLES}" ]; then
        LIMIT_ARGS="--limit ${NUM_SAMPLES}"
    fi

    local PORT
    PORT=$(next_port)

    echo "=================================================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${METHOD_NAME}"
    echo "  model:              ${MODEL_PATH}"
    echo "  output:             ${OUTPUT_PATH}"
    echo "  samples:            ${NUM_SAMPLES:-full}"
    echo "  phase1_enable:      ${PHASE1_ENABLE}"
    echo "  phase1_window_size: ${PHASE1_W}"
    echo "  gated_spawn:        ${PHASE1_GATED}"
    echo "  spawn_threshold:    ${SPAWN_TH}"
    echo "  commit_threshold:   ${COMMIT_TH}"
    echo "  reference:          ${PHASE1_REFERENCE_ARG}"
    echo "=================================================================="

    python "${SCRIPT_DIR}/${EVAL_SCRIPT}" \
        --tasks "${TASK}" \
        --confirm_run_unsafe_code \
        --model dInfer_eval \
        --model_args model_path="${MODEL_PATH}",gen_length="${LENGTH}",block_length="${BLOCK_LENGTH}",threshold="${THRESHOLD}",low_threshold="${LOW_THRESHOLD}",show_speed=True,save_dir="${OUTPUT_PATH}",parallel_decoding="${PARALLEL_DECODING}",cache="${CACHE}",warmup_times="${WARMUP_TIMES}",use_compile="${USE_COMPILE}",use_cudagraph="${USE_CUDAGRAPH}",tp_size="${TP_SIZE}",parallel=tp,cont_weight="${CONT_WEIGHT}",use_credit="${USE_CREDIT}",prefix_look="${PREFIX_LOOK}",after_look="${AFTER_LOOK}",gpus="${GPUS}",model_type="${MODEL_TYPE}",use_bd="${USE_BD}",master_port="${PORT}",save_samples="${SAVE_SAMPLES}",phase1_enable="${PHASE1_ENABLE}",phase1_window_size="${PHASE1_W}",phase1_confidence_gated_spawn="${PHASE1_GATED}",phase1_spawn_threshold="${SPAWN_TH}",phase1_commit_threshold="${COMMIT_TH}",phase1_profile_attention="${PROFILE_ATTENTION}",phase1_attention_layers="${ATTENTION_LAYERS}",phase1_reference_blocks_path="${PHASE1_REFERENCE_ARG}" \
        --output_path "${OUTPUT_PATH}" \
        --include_path "${SCRIPT_DIR}/tasks" \
        --apply_chat_template \
        --seed "${SEED:-42}" \
        ${LIMIT_ARGS} \
        2>&1 | tee "${OUTPUT_PATH}/inference.log"

    local PRED_FILE="${OUTPUT_PATH}/rank_0.jsonl"
    local ACCURACY_LOG="${OUTPUT_PATH}/accuracy.log"
    local VAL_LIMIT_ARGS=""
    if [ -n "${NUM_SAMPLES}" ]; then
        VAL_LIMIT_ARGS="--limit ${NUM_SAMPLES}"
    fi

    if [ -f "${PRED_FILE}" ]; then
        HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 \
        python "${SCRIPT_DIR}/val_gsm8k.py" \
            --pred-path "${PRED_FILE}" \
            --dataset-name "gsm8k" \
            --gt-jsonl-path "/root/datasets/gsm8k_hf/main/test.jsonl" \
            --details-path "${OUTPUT_PATH}/eval_details.jsonl" \
            ${VAL_LIMIT_ARGS} \
            2>&1 | tee "${ACCURACY_LOG}"
    else
        echo "[WARNING] missing prediction file: ${PRED_FILE}" | tee "${ACCURACY_LOG}"
    fi
}

# ─── 单组参数配置的 FlowBlock SFT 评测 ──────────────────────────────────────
run_sft_sweep_one_config() {
    local SFT_PATH="${DEFAULT_FlowBlockSFT_MATH_PATH}"
    local GPUS_ARG="$1"
    local TP_SIZE="$2"
    local SPAWN_TH="$3"
    local COMMIT_TH="$4"
    local REF_PATH=""

    # Fixed Window: W=2, W=4
    for W in ${FIXED_WINDOWS}; do
        local NAME="flowblock_sft_fixed_w${W}"
        run_eval "${NAME}" "${SFT_PATH}" "${GPUS_ARG}" "${TP_SIZE}" \
            "threshold" 0.5 0.0 0.3 False True "${W}" False "${REF_PATH}" \
            "${SPAWN_TH}" "${COMMIT_TH}"
        # W=2 的 blocks 输出可作为 drift reference（如果需要）
        if [ -z "${REF_PATH}" ]; then
            REF_PATH="${BASE_OUTPUT_DIR}/${NAME}/${TASK}/flowblock_blocks_rank_0.jsonl"
        fi
    done

    # Gated Spawn: W=2, W=4
    for W in ${GATED_WINDOWS}; do
        run_eval "flowblock_sft_gated_w${W}" "${SFT_PATH}" "${GPUS_ARG}" "${TP_SIZE}" \
            "threshold" 0.5 0.0 0.3 False True "${W}" True "${REF_PATH}" \
            "${SPAWN_TH}" "${COMMIT_TH}"
    done
}

# ══════════════════════════════════════════════════════════════════════════════
#  主流程：遍历所有 SPAWN × COMMIT 组合
# ══════════════════════════════════════════════════════════════════════════════

CUSTOM_GPUS="${1:-${DEFAULT_GPUS}}"
CUSTOM_TP="${2:-${DEFAULT_TP_SIZE}}"

TOTAL_SPAWN=$(echo ${SPAWN_VALUES} | wc -w)
TOTAL_COMMIT=$(echo ${COMMIT_VALUES} | wc -w)
TOTAL_SEEDS=$(echo ${SEEDS} | wc -w)
TOTAL_COMBOS=$((TOTAL_SPAWN * TOTAL_COMMIT))
METHODS_PER_COMBO=$(( $(echo ${FIXED_WINDOWS} | wc -w) + $(echo ${GATED_WINDOWS} | wc -w) ))
TOTAL_RUNS=$((TOTAL_COMBOS * METHODS_PER_COMBO * TOTAL_SEEDS))

echo "╔══════════════════════════════════════════════════════════════════╗"
echo "║  FlowBlock SFT Phase1 参数扫描                                 ║"
echo "╠══════════════════════════════════════════════════════════════════╣"
echo "║  SPAWN_THRESHOLD:  ${SPAWN_VALUES}"
echo "║  COMMIT_THRESHOLD: ${COMMIT_VALUES}"
echo "║  SEEDS:            ${SEEDS}"
echo "║  Fixed Windows:    ${FIXED_WINDOWS}"
echo "║  Gated Windows:    ${GATED_WINDOWS}"
echo "║  参数组合数:        ${TOTAL_COMBOS}"
echo "║  Seed 数:          ${TOTAL_SEEDS}"
echo "║  每组方法数:        ${METHODS_PER_COMBO}"
echo "║  总运行次数:        ${TOTAL_RUNS}"
echo "║  每方法样本数:      ${NUM_SAMPLES}"
echo "║  模型:             ${DEFAULT_FlowBlockSFT_MATH_PATH}"
echo "╚══════════════════════════════════════════════════════════════════╝"
echo ""

COMBO_INDEX=0
TOTAL_OUTER=$((TOTAL_COMBOS * TOTAL_SEEDS))

# 外层 SEED 循环（让每个 seed 跑完整 sweep，便于中途中断也能保留至少一组完整结果）
for SEED in ${SEEDS}; do
    export SEED
    for SPAWN_TH in ${SPAWN_VALUES}; do
        for COMMIT_TH in ${COMMIT_VALUES}; do
            COMBO_INDEX=$((COMBO_INDEX + 1))

            # 每 (spawn, commit, seed) 组合一个独立目录
            BASE_OUTPUT_DIR="${SCRIPT_DIR}/benchmark_outputs/SFT_Sweep_Spawn${SPAWN_TH}_Commit${COMMIT_TH}_seed${SEED}"
            LOG_FILE="${BASE_OUTPUT_DIR}/benchmark_summary.log"
            mkdir -p "${BASE_OUTPUT_DIR}"

            # 重置 RUN_INDEX 避免端口溢出
            RUN_INDEX=0

            echo ""
            echo "┌──────────────────────────────────────────────────────────────┐"
            echo "│  [${COMBO_INDEX}/${TOTAL_OUTER}] seed=${SEED}, Spawn=${SPAWN_TH}, Commit=${COMMIT_TH}"
            echo "│  Output: ${BASE_OUTPUT_DIR}"
            echo "└──────────────────────────────────────────────────────────────┘"
            echo ""

            run_sft_sweep_one_config "${CUSTOM_GPUS}" "${CUSTOM_TP}" "${SPAWN_TH}" "${COMMIT_TH}"

            # 每组配置完成后立即生成汇总
            python "${SCRIPT_DIR}/summarize_results.py" \
                --benchmark-dir "${BASE_OUTPUT_DIR}" \
                --log-file "${LOG_FILE}" \
                --task "${TASK}" || true

            echo ""
            echo "  ✓ [${COMBO_INDEX}/${TOTAL_OUTER}] seed=${SEED}, Spawn=${SPAWN_TH}, Commit=${COMMIT_TH} 完成"
            echo "    Summary: ${LOG_FILE}"
            echo ""
        done
    done
done

# ─── 全局汇总 ────────────────────────────────────────────────────────────────
GLOBAL_SUMMARY="${SCRIPT_DIR}/benchmark_outputs/SFT_Sweep_global_summary.log"

echo "" | tee "${GLOBAL_SUMMARY}"
echo "══════════════════════════════════════════════════════════════════" | tee -a "${GLOBAL_SUMMARY}"
echo "  FlowBlock SFT Phase1 参数扫描 - 全局汇总" | tee -a "${GLOBAL_SUMMARY}"
echo "  完成时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "${GLOBAL_SUMMARY}"
echo "  参数组合: ${TOTAL_COMBOS}  总运行: ${TOTAL_RUNS}" | tee -a "${GLOBAL_SUMMARY}"
echo "══════════════════════════════════════════════════════════════════" | tee -a "${GLOBAL_SUMMARY}"
echo "" | tee -a "${GLOBAL_SUMMARY}"

printf "%-6s %-8s %-8s | %-28s | %8s | %8s | %8s | %8s | %8s\n" \
    "Seed" "Spawn" "Commit" "Method" "Avg Lat" "Avg TPF" "Avg TPS" "Avg FPS" "Accuracy" \
    | tee -a "${GLOBAL_SUMMARY}"
printf "%s\n" "------ -------- -------- | ---------------------------- | -------- | -------- | -------- | -------- | --------" \
    | tee -a "${GLOBAL_SUMMARY}"

for SEED in ${SEEDS}; do
    for SPAWN_TH in ${SPAWN_VALUES}; do
        for COMMIT_TH in ${COMMIT_VALUES}; do
            SWEEP_DIR="${SCRIPT_DIR}/benchmark_outputs/SFT_Sweep_Spawn${SPAWN_TH}_Commit${COMMIT_TH}_seed${SEED}"
            SWEEP_LOG="${SWEEP_DIR}/benchmark_summary.log"
            if [ -f "${SWEEP_LOG}" ]; then
                while IFS= read -r line; do
                    if echo "${line}" | grep -qE "flowblock_sft"; then
                        METHOD=$(echo "${line}" | awk -F'│' '{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')
                        AVG_LAT=$(echo "${line}" | awk -F'│' '{gsub(/^[ \t]+|[ \t]+$/, "", $3); print $3}')
                        AVG_TPF=$(echo "${line}" | awk -F'│' '{gsub(/^[ \t]+|[ \t]+$/, "", $4); print $4}')
                        AVG_TPS=$(echo "${line}" | awk -F'│' '{gsub(/^[ \t]+|[ \t]+$/, "", $5); print $5}')
                        AVG_FPS=$(echo "${line}" | awk -F'│' '{gsub(/^[ \t]+|[ \t]+$/, "", $6); print $6}')
                        ACCURACY=$(echo "${line}" | awk -F'│' '{gsub(/^[ \t]+|[ \t]+$/, "", $7); print $7}')
                        printf "%-6s %-8s %-8s | %-28s | %8s | %8s | %8s | %8s | %8s\n" \
                            "${SEED}" "${SPAWN_TH}" "${COMMIT_TH}" "${METHOD}" "${AVG_LAT}" "${AVG_TPF}" "${AVG_TPS}" "${AVG_FPS}" "${ACCURACY}" \
                            | tee -a "${GLOBAL_SUMMARY}"
                    fi
                done < "${SWEEP_LOG}"
            else
                echo "  [WARN] Missing: ${SWEEP_LOG}" | tee -a "${GLOBAL_SUMMARY}"
            fi
        done
    done
done

# ─── 跨 seed 聚合：mean ± std per (spawn, commit, method) ─────────────────────
echo "" | tee -a "${GLOBAL_SUMMARY}"
echo "══════════════════════════════════════════════════════════════════" | tee -a "${GLOBAL_SUMMARY}"
echo "  跨 Seed 聚合 (mean ± std)" | tee -a "${GLOBAL_SUMMARY}"
echo "══════════════════════════════════════════════════════════════════" | tee -a "${GLOBAL_SUMMARY}"

SEEDS_LIST="${SEEDS}" \
SPAWN_LIST="${SPAWN_VALUES}" \
COMMIT_LIST="${COMMIT_VALUES}" \
ROOT_DIR="${SCRIPT_DIR}/benchmark_outputs" \
GLOBAL_SUMMARY_PATH="${GLOBAL_SUMMARY}" \
python3 - <<'PY' | tee -a "${GLOBAL_SUMMARY}"
import json, os, statistics
seeds   = os.environ['SEEDS_LIST'].split()
spawns  = os.environ['SPAWN_LIST'].split()
commits = os.environ['COMMIT_LIST'].split()
root    = os.environ['ROOT_DIR']

# {(spawn, commit, method): {seed: {lat, tpf, tps, acc}}}
agg = {}
for seed in seeds:
    for sp in spawns:
        for co in commits:
            p = os.path.join(root, f"SFT_Sweep_Spawn{sp}_Commit{co}_seed{seed}",
                             "benchmark_summary.json")
            if not os.path.exists(p):
                continue
            try:
                d = json.load(open(p))
            except Exception:
                continue
            for m in d.get('methods', []):
                if not m.get('method_key', '').startswith('flowblock_sft'):
                    continue
                key = (sp, co, m['method_key'])
                agg.setdefault(key, {})[seed] = {
                    'lat': m['avg_request_latency_s'],
                    'tpf': m['avg_tpf'],
                    'tps': m['avg_tps'],
                    'acc': m['accuracy'],
                }

if not agg:
    print("  [WARN] 没找到任何可聚合的 benchmark_summary.json")
else:
    fmt = "{:<8} {:<8} {:<26} {:>4} {:>14} {:>14} {:>14}"
    print()
    print(fmt.format("Spawn", "Commit", "Method", "n", "Acc(%) m±std", "TPS m±std", "Lat(s) m±std"))
    print("-" * 100)
    for (sp, co, method), runs in sorted(agg.items()):
        n = len(runs)
        accs = [r['acc'] for r in runs.values()]
        tpss = [r['tps'] for r in runs.values()]
        lats = [r['lat'] for r in runs.values()]
        def ms(xs):
            m = statistics.mean(xs)
            s = statistics.stdev(xs) if len(xs) > 1 else 0.0
            return f"{m:6.2f}±{s:4.2f}"
        print(fmt.format(sp, co, method, n, ms(accs), ms(tpss), ms(lats)))
PY

echo "" | tee -a "${GLOBAL_SUMMARY}"
echo "══════════════════════════════════════════════════════════════════" | tee -a "${GLOBAL_SUMMARY}"
echo "  全局汇总已保存: ${GLOBAL_SUMMARY}" | tee -a "${GLOBAL_SUMMARY}"
echo "══════════════════════════════════════════════════════════════════" | tee -a "${GLOBAL_SUMMARY}"

echo ""
echo "=================================================================="
echo "FlowBlock SFT Phase1 参数扫描完成"
echo "  参数组合数: ${TOTAL_COMBOS}"
echo "  总运行次数: ${TOTAL_RUNS}"
echo "  全局汇总:   ${GLOBAL_SUMMARY}"
echo "=================================================================="
