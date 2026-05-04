#!/bin/bash
###############################################################################
# run_flowblock_sft.sh
#
# Launch FlowBlock-SFT on a single 8x H800 (80GB) node.
#
# Hardware notes:
#   - 16B MoE-merged weights + Adam optimizer states fit on H800 80GB without
#     FSDP CPU offload (config sets enable_fsdp_offload=false). Do NOT re-enable
#     offload unless you intentionally want to trade throughput for headroom.
#   - Gradient checkpointing stays ON: FlowBlock branch peaks at ~2x activation
#     memory (no-grad rollout + grad-tracked main forward).
#   - Attention impl is sdpa (4D mask requires sdpa or eager; FlashAttention-2
#     does not accept arbitrary 4D bias).
#
# Required env vars:
#   DMAX_MODEL_PATH   -- local path to a DMax-Math-16B HF checkpoint
#   TRAIN_PATH        -- jsonl produced by scripts/build_flowblock_sft_dataset.py
#
# Optional env vars:
#   OUTPUT_DIR        -- training output dir (default ./llada2_mini_flowblock_sft_outputs)
#   NPROC_PER_NODE    -- GPUs (default = nvidia-smi count)
#   NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT  -- multi-node
#   GLOBAL_BATCH_SIZE -- override config (default 8)
#   NUM_EPOCHS        -- override config (default 2)
#   LR                -- override config (default 2.0e-6)
#   EXTRA_ARGS        -- raw extra args appended to torchrun command
#
# Example:
#   DMAX_MODEL_PATH=/root/models/DMax-Math-16B \
#   TRAIN_PATH=./my_data_flowblock/postprocess_train.jsonl \
#   bash run_flowblock_sft.sh
###############################################################################

set -uo pipefail

# 杀掉已有的 GPU 占用程序，释放显存给训练使用
pkill -9 -f gpu_occupier 2>/dev/null && echo "[INFO] 已终止残留的 gpu_occupier 进程" || true
sleep 2

if [[ -z "${DMAX_MODEL_PATH:-}" ]]; then
    echo "[ERROR] DMAX_MODEL_PATH not set" >&2
    exit 1
fi
if [[ -z "${TRAIN_PATH:-}" ]]; then
    echo "[ERROR] TRAIN_PATH not set" >&2
    exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-./llada2_mini_flowblock_sft_outputs}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
LR="${LR:-2.0e-6}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONFIG="configs/sft/llada2_mini_flowblock_sft.yaml"
TASK="tasks/train_llada2_flowblock_sft.py"

EXTRA_ARGS="${EXTRA_ARGS:-}"

bash train.sh "${TASK}" \
    "${CONFIG}" \
    --model.model_path "${DMAX_MODEL_PATH}" \
    --model.tokenizer_path "${DMAX_MODEL_PATH}" \
    --data.train_path "${TRAIN_PATH}" \
    --train.output_dir "${OUTPUT_DIR}" \
    --train.global_batch_size "${GLOBAL_BATCH_SIZE}" \
    --train.num_train_epochs "${NUM_EPOCHS}" \
    --train.lr "${LR}" \
    ${EXTRA_ARGS}

TRAIN_EXIT_CODE=$?

# ---------------------------------------------------------------------------
# 训练结束后启动 GPU 占用程序，防止 GPU 资源被回收
# ---------------------------------------------------------------------------
GPU_OCCUPIER="/opt/redaccel/examples/gpu_occupier"

if [[ -x "${GPU_OCCUPIER}" ]]; then
    if [[ ${TRAIN_EXIT_CODE} -eq 0 ]]; then
        echo "[INFO] 训练成功完成 (exit_code=0)，启动 GPU 占用程序..."
    else
        echo "[WARN] 训练异常退出 (exit_code=${TRAIN_EXIT_CODE})，仍然启动 GPU 占用程序..."
    fi
    echo "[INFO] GPU 占用程序已启动: ${GPU_OCCUPIER}"
    echo "[INFO] 如需停止请执行: pkill -f gpu_occupier"
    exec ${GPU_OCCUPIER}
else
    echo "[WARN] GPU 占用程序不存在或无执行权限: ${GPU_OCCUPIER}"
    echo "[INFO] 训练已结束 (exit_code=${TRAIN_EXIT_CODE})，请手动处理 GPU 资源"
fi
