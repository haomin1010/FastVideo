#!/usr/bin/env bash

# Single-node 8x80GB full-parameter DMD2 distillation for Wan2.2 TI2V 5B.
# Override paths or run length with environment variables, for example:
#   MAX_TRAIN_STEPS=20 OUTPUT_DIR=/mnt/data2/lhm/outputs/wan22_dmd2_smoke \
#     bash examples/distill/Wan2.2-TI2V-5B-Diffusers/Data-free/train_dmd2_5b_single_node_8gpu.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"

NUM_GPUS=8
MODEL_PATH="${MODEL_PATH:-/mnt/data2/lhm/models/Wan2.2-TI2V-5B-Diffusers}"
DATA_DIR="${DATA_DIR:-/mnt/data2/lhm/dataset}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/data2/lhm/outputs/wan2.2_ti2v_5b_dmd2_8gpu}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-4000}"
MASTER_PORT="${MASTER_PORT:-29617}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/.venv/bin/python}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python executable not found: ${PYTHON_BIN}" >&2
    exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "Model directory not found: ${MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -f "${MODEL_PATH}/model_index.json" ]]; then
    echo "Missing ${MODEL_PATH}/model_index.json; the Diffusers model download is incomplete." >&2
    exit 1
fi
if [[ ! -d "${MODEL_PATH}/transformer" || ! -d "${MODEL_PATH}/vae" ]]; then
    echo "Model directory must contain transformer/ and vae/: ${MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -d "${DATA_DIR}" ]]; then
    echo "Dataset directory not found: ${DATA_DIR}" >&2
    exit 1
fi
if ! find "${DATA_DIR}" -type f -name '*.parquet' -print -quit | grep -q .; then
    echo "No parquet files found recursively under: ${DATA_DIR}" >&2
    exit 1
fi

VISIBLE_GPUS="$(nvidia-smi -L 2>/dev/null | wc -l)"
if (( VISIBLE_GPUS < NUM_GPUS )); then
    echo "This recipe requires 8 visible GPUs, but nvidia-smi reports ${VISIBLE_GPUS}." >&2
    exit 1
fi

mkdir -p "${OUTPUT_DIR}"

# All three roles use the same local snapshot. Offline mode prevents an
# accidental Hub download during startup.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export FASTVIDEO_ATTENTION_BACKEND="${FASTVIDEO_ATTENTION_BACKEND:-FLASH_ATTN}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "Model:       ${MODEL_PATH}"
echo "Dataset:     ${DATA_DIR}"
echo "Output:      ${OUTPUT_DIR}"
echo "GPUs:        ${NUM_GPUS}"
echo "Train steps: ${MAX_TRAIN_STEPS}"
echo "Attention:   ${FASTVIDEO_ATTENTION_BACKEND}"

training_args=(
    --output_dir "${OUTPUT_DIR}"
    --max_train_steps "${MAX_TRAIN_STEPS}"
    --train_batch_size 1
    --train_sp_batch_size 1
    --gradient_accumulation_steps 1
    --num_latent_t 31
    --num_height 704
    --num_width 1280
    --num_frames 121
    --enable_gradient_checkpointing_type full
)

parallel_args=(
    --num_gpus "${NUM_GPUS}"
    --sp_size 8
    --tp_size 1
    --hsdp_replicate_dim 1
    --hsdp_shard_dim 8
)

model_args=(
    --model_path "${MODEL_PATH}"
    --pretrained_model_name_or_path "${MODEL_PATH}"
    --real_score_model_path "${MODEL_PATH}"
    --fake_score_model_path "${MODEL_PATH}"
)

dataset_args=(
    --data_path "${DATA_DIR}"
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
)

optimizer_args=(
    --learning_rate 4e-6
    --lr_scheduler cosine_with_min_lr
    --min_lr_ratio 0.5
    --lr_warmup_steps 100
    --fake_score_learning_rate 2e-6
    --fake_score_lr_scheduler cosine_with_min_lr
    --mixed_precision bf16
    --weight_decay 0.01
    --max_grad_norm 1.0
    --training_state_checkpointing_steps 500
    --weight_only_checkpointing_steps 200
)

runtime_args=(
    --inference_mode False
    --checkpoints_total_limit 3
    --training_cfg_rate 0.0
    --dit_precision fp32
    --flow_shift 5
    --seed 1000
    --ema_decay 0.0
)

dmd_args=(
    --dmd_denoising_steps '1000,757,522'
    --min_timestep_ratio 0.02
    --max_timestep_ratio 0.98
    --generator_update_interval 5
    --real_score_guidance_scale 3.0
    --simulate_generator_forward
)

"${PYTHON_BIN}" -m torch.distributed.run \
    --nnodes 1 \
    --nproc_per_node "${NUM_GPUS}" \
    --master_addr 127.0.0.1 \
    --master_port "${MASTER_PORT}" \
    fastvideo/training/wan_distillation_pipeline.py \
    "${parallel_args[@]}" \
    "${model_args[@]}" \
    "${dataset_args[@]}" \
    "${training_args[@]}" \
    "${optimizer_args[@]}" \
    "${runtime_args[@]}" \
    "${dmd_args[@]}"
