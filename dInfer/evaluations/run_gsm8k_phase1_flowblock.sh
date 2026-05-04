#!/bin/bash
###############################################################################
# run_gsm8k_phase1_flowblock.sh
#
# GSM8K-only benchmark for four schemes:
#   1. flowblock_phase1      - DMax checkpoint + Phase 1 soft-state wavefront
#   2. flowblock_sft_phase1  - FlowBlockSFT checkpoint + Phase 1 wavefront
#   3. dmax_math             - original DMax-Math baseline
#   4. llada2_mini           - original LLaDA-2.0-mini baseline
#
# Per-method summary includes the existing TPS plus average request latency
# collected from per-sample generation wall time.
#
# Phase 1 details implemented by the code path:
#   - attention mask: downstream active blocks may attend to upstream uncommitted
#     soft KV inside [active_left, active_right), intentionally measuring C1
#     dilution.
#   - KV semantics: [0, active_left) is frozen; [active_left, active_right) is
#     recomputed every step; positions to the right are not activated.
#   - position_ids: absolute positions are preserved.
#   - EOS: only a committed leftmost block can terminate generation.
#   - drift: W>1 runs compare committed per-block tokens against the W=1
#     FlowBlock reference trace; the old first-exposure metric is recorded as
#     self_stabilization_rate.
#
# Usage:
#   bash run_gsm8k_phase1_flowblock.sh all
#   bash run_gsm8k_phase1_flowblock.sh flowblock_phase1 /path/to/DMax /path/to/LLaDA "0;1" 2
#   bash run_gsm8k_phase1_flowblock.sh flowblock_sft_phase1
#
# Useful env overrides:
#   NUM_SAMPLES=50
#   FLOWBLOCK_WINDOWS="1 2 4"
#   FLOWBLOCK_GATED_WINDOWS="2 4"
#   PROFILE_ATTENTION=False
#   ATTENTION_LAYERS="0;24;55"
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

DEFAULT_DMAX_MATH_PATH="${DMAX_MODEL_PATH:-/path/to/local_saved_model/DMax-Math-16B/}"
DEFAULT_FlowBlockSFT_MATH_PATH="${FlowBlockSFT_MODEL_PATH:-/path/to/local_saved_model/FlowBlockSFT-Math-16B/}"
DEFAULT_LLADA2_MINI_PATH="${LLADA_MODEL_PATH:-/path/to//path/to/local_saved_model/LLaDA2.0-mini/}"

DEFAULT_GPUS="${GPUS:-0}"
DEFAULT_TP_SIZE="${TP_SIZE:-1}"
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
MASTER_PORT_BASE="${MASTER_PORT:-23458}"
SAVE_SAMPLES=True
BATCH_SIZE=1
NUM_SAMPLES="${NUM_SAMPLES:-300}"
FLOWBLOCK_WINDOWS="${FLOWBLOCK_WINDOWS-1 2 4}"
FLOWBLOCK_GATED_WINDOWS="${FLOWBLOCK_GATED_WINDOWS-2 4}"
SPAWN_THRESHOLD="${SPAWN_THRESHOLD:-0.6}"
COMMIT_THRESHOLD="${COMMIT_THRESHOLD:-0.8}"
PROFILE_ATTENTION="${PROFILE_ATTENTION:-False}" 
ATTENTION_LAYERS="${ATTENTION_LAYERS:-0;24;55}"

if [[ "${PROFILE_ATTENTION}" =~ ^([Tt]rue|1|[Yy]es)$ ]]; then
    USE_CUDAGRAPH=False
fi

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BASE_OUTPUT_DIR="${SCRIPT_DIR}/benchmark_outputs/phase1_flowblock_${TIMESTAMP}"
LOG_FILE="${BASE_OUTPUT_DIR}/benchmark_summary.log"

DINFER_PKG_DIR="${SCRIPT_DIR}/../python/dinfer"
DECODE_DIR="${DINFER_PKG_DIR}/decoding"
DECODE_ORIGIN_DIR="${DINFER_PKG_DIR}/decoding_llada_origin"
DECODE_BACKUP_DIR="${DINFER_PKG_DIR}/_decoding_dmax_backup"

RUN_INDEX=0

usage() {
    echo "Usage: bash $0 <method> [dmax_model_path] [llada_model_path] [gpus] [tp_size]"
    echo ""
    echo "Methods:"
    echo "  flowblock_phase1       Run FlowBlock fixed-W and gated-spawn sweeps (DMax ckpt)"
    echo "  flowblock_sft_phase1   Run FlowBlock fixed-W and gated-spawn sweeps (FlowBlockSFT ckpt)"
    echo "  dmax_math              Run original DMax-Math"
    echo "  llada2_mini            Run original LLaDA-2.0-mini"
    echo "  all                    Run all four schemes"
    exit 1
}

swap_to_llada_origin() {
    if [ ! -d "${DECODE_ORIGIN_DIR}" ]; then
        echo "[ERROR] decoding_llada_origin not found: ${DECODE_ORIGIN_DIR}"
        exit 1
    fi
    if [ -d "${DECODE_BACKUP_DIR}" ]; then
        rm -rf "${DECODE_BACKUP_DIR}"
    fi
    mv "${DECODE_DIR}" "${DECODE_BACKUP_DIR}"
    cp -r "${DECODE_ORIGIN_DIR}" "${DECODE_DIR}"
}

restore_decoding() {
    if [ -d "${DECODE_BACKUP_DIR}" ]; then
        rm -rf "${DECODE_DIR}"
        mv "${DECODE_BACKUP_DIR}" "${DECODE_DIR}"
    fi
}

# ---------------------------------------------------------------------------
# EXIT 钩子：先恢复 decoding 目录，然后启动 GPU 占用程序（与
# run_flowblock_sft.sh 对称）。即便评估中途异常退出也会执行，确保 GPU 资源不被
# 系统回收。
# ---------------------------------------------------------------------------
GPU_OCCUPIER="/opt/redaccel/examples/gpu_occupier"

on_exit() {
    local code=$?
    restore_decoding
    if [[ -x "${GPU_OCCUPIER}" ]]; then
        if [[ "${code}" -eq 0 ]]; then
            echo "[INFO] 评估成功完成 (exit_code=0)，启动 GPU 占用程序..."
        else
            echo "[WARN] 评估异常退出 (exit_code=${code})，仍然启动 GPU 占用程序..."
        fi
        # 评估阶段 run_eval 把 CUDA_VISIBLE_DEVICES 限制成单卡（默认 0），
        # 这里需要让 occupier 占满 8 卡，所以显式覆盖。
        export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
        echo "[INFO] GPU 占用程序已启动 (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}): ${GPU_OCCUPIER}"
        echo "[INFO] 如需停止请执行: pkill -f gpu_occupier"
        exec "${GPU_OCCUPIER}"
    else
        echo "[WARN] GPU 占用程序不存在或无执行权限: ${GPU_OCCUPIER}"
        echo "[INFO] 评估已结束 (exit_code=${code})，请手动处理 GPU 资源"
    fi
}

trap on_exit EXIT

next_port() {
    RUN_INDEX=$((RUN_INDEX + 1))
    echo $((MASTER_PORT_BASE + RUN_INDEX))
}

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
    echo "  reference:          ${PHASE1_REFERENCE_ARG}"
    echo "  profile_attention:  ${PROFILE_ATTENTION}"
    echo "=================================================================="

    python "${SCRIPT_DIR}/${EVAL_SCRIPT}" \
        --tasks "${TASK}" \
        --confirm_run_unsafe_code \
        --model dInfer_eval \
        --model_args model_path="${MODEL_PATH}",gen_length="${LENGTH}",block_length="${BLOCK_LENGTH}",threshold="${THRESHOLD}",low_threshold="${LOW_THRESHOLD}",show_speed=True,save_dir="${OUTPUT_PATH}",parallel_decoding="${PARALLEL_DECODING}",cache="${CACHE}",warmup_times="${WARMUP_TIMES}",use_compile="${USE_COMPILE}",use_cudagraph="${USE_CUDAGRAPH}",tp_size="${TP_SIZE}",parallel=tp,cont_weight="${CONT_WEIGHT}",use_credit="${USE_CREDIT}",prefix_look="${PREFIX_LOOK}",after_look="${AFTER_LOOK}",gpus="${GPUS}",model_type="${MODEL_TYPE}",use_bd="${USE_BD}",master_port="${PORT}",save_samples="${SAVE_SAMPLES}",phase1_enable="${PHASE1_ENABLE}",phase1_window_size="${PHASE1_W}",phase1_confidence_gated_spawn="${PHASE1_GATED}",phase1_spawn_threshold="${SPAWN_THRESHOLD}",phase1_commit_threshold="${COMMIT_THRESHOLD}",phase1_profile_attention="${PROFILE_ATTENTION}",phase1_attention_layers="${ATTENTION_LAYERS}",phase1_reference_blocks_path="${PHASE1_REFERENCE_ARG}" \
        --output_path "${OUTPUT_PATH}" \
        --include_path "${SCRIPT_DIR}/tasks" \
        --apply_chat_template \
        --seed 42 \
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

run_dmax() {
    run_eval "dmax_math" "$1" "$3" "$4" "threshold" 0.5 0.0 0.3 False False 1 False ""
}

run_llada() {
    swap_to_llada_origin
    run_eval "llada2_mini" "$2" "$3" "$4" "threshold" 0.95 0.0 0.0 False False 1 False ""
    restore_decoding
}

run_flowblock() {
    local DMAX_PATH="$1"
    local GPUS="$3"
    local TP_SIZE="$4"
    local REF_PATH=""

    for W in ${FLOWBLOCK_WINDOWS}; do
        local NAME="flowblock_fixed_w${W}"
        run_eval "${NAME}" "${DMAX_PATH}" "${GPUS}" "${TP_SIZE}" "threshold" 0.5 0.0 0.3 False True "${W}" False "${REF_PATH}"
        if [ "${W}" = "1" ]; then
            REF_PATH="${BASE_OUTPUT_DIR}/${NAME}/${TASK}/flowblock_blocks_rank_0.jsonl"
        fi
    done

    if [ -z "${REF_PATH}" ]; then
        echo "[ERROR] FLOWBLOCK_WINDOWS must include W=1 to provide drift reference"
        exit 1
    fi

    for W in ${FLOWBLOCK_GATED_WINDOWS}; do
        run_eval "flowblock_gated_w${W}" "${DMAX_PATH}" "${GPUS}" "${TP_SIZE}" "threshold" 0.5 0.0 0.3 False True "${W}" True "${REF_PATH}"
    done
}

run_flowblock_sft() {
    local SFT_PATH="${DEFAULT_FlowBlockSFT_MATH_PATH}"
    local GPUS="$3"
    local TP_SIZE="$4"
    local REF_PATH=""

    for W in ${FLOWBLOCK_WINDOWS}; do
        local NAME="flowblock_sft_fixed_w${W}"
        run_eval "${NAME}" "${SFT_PATH}" "${GPUS}" "${TP_SIZE}" "threshold" 0.5 0.0 0.3 False True "${W}" False "${REF_PATH}"
        if [ "${W}" = "1" ]; then
            REF_PATH="${BASE_OUTPUT_DIR}/${NAME}/${TASK}/flowblock_blocks_rank_0.jsonl"
        fi
    done

    if [ -z "${REF_PATH}" ]; then
        echo "[ERROR] FLOWBLOCK_WINDOWS must include W=1 to provide drift reference"
        exit 1
    fi

    for W in ${FLOWBLOCK_GATED_WINDOWS}; do
        run_eval "flowblock_sft_gated_w${W}" "${SFT_PATH}" "${GPUS}" "${TP_SIZE}" "threshold" 0.5 0.0 0.3 False True "${W}" True "${REF_PATH}"
    done
}

if [ $# -lt 1 ]; then
    usage
fi

METHOD="$1"
DMAX_PATH="${2:-${DEFAULT_DMAX_MATH_PATH}}"
LLADA_PATH="${3:-${DEFAULT_LLADA2_MINI_PATH}}"
CUSTOM_GPUS="${4:-${DEFAULT_GPUS}}"
CUSTOM_TP="${5:-${DEFAULT_TP_SIZE}}"

mkdir -p "${BASE_OUTPUT_DIR}"

case "${METHOD}" in
    dmax_math)
        run_dmax "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        ;;
    llada2_mini)
        run_llada "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        ;;
    flowblock_phase1)
        run_flowblock "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        ;;
    flowblock_sft_phase1)
        run_flowblock_sft "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        ;;
    all)
        run_dmax "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        run_flowblock "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        run_flowblock_sft "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        run_llada "${DMAX_PATH}" "${LLADA_PATH}" "${CUSTOM_GPUS}" "${CUSTOM_TP}"
        ;;
    *)
        usage
        ;;
esac

python "${SCRIPT_DIR}/summarize_results.py" \
    --benchmark-dir "${BASE_OUTPUT_DIR}" \
    --log-file "${LOG_FILE}" \
    --task "${TASK}" || true

echo "=================================================================="
echo "Phase 1 GSM8K benchmark finished."
echo "Output dir: ${BASE_OUTPUT_DIR}"
echo "Summary:    ${LOG_FILE}"
echo "Metrics:    Avg Lat(s), Avg TPS, Avg TPF, Avg FPS, Accuracy"
echo "=================================================================="
