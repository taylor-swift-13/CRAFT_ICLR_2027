#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL}" "${DATASET_DIR:?Set DATASET_DIR}" "${OUTPUT_DIR:?Set OUTPUT_DIR}"
here=$(cd "$(dirname "$0")" && pwd)
template=${SFT_TEMPLATE:-}
if [[ -z "$template" ]]; then
  case "$(printf '%s' "$MODEL" | tr '[:upper:]' '[:lower:]')" in
    *llama*) template=llama3 ;;
    *) template=qwen3_nothink ;;
  esac
fi
export FORCE_TORCHRUN=1
exec llamafactory-cli train --stage sft --do_train true --finetuning_type full \
  --model_name_or_path "$MODEL" --template "$template" --deepspeed "$here/zero3.json" \
  --dataset_dir "$DATASET_DIR" --dataset "${DATASET:-craft}" --output_dir "$OUTPUT_DIR" \
  --cutoff_len 2048 --learning_rate 1e-5 --num_train_epochs 3 --lr_scheduler_type cosine \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 --seed 42 --bf16 true "$@"
