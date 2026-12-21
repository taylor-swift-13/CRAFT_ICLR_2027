#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?Set MODEL}" "${TRAIN_FILE:?Set TRAIN_FILE}" "${VAL_FILE:?Set VAL_FILE}" "${OUTPUT_DIR:?Set OUTPUT_DIR}"
here=$(cd "$(dirname "$0")" && pwd)
exec python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false \
  data.train_files="$TRAIN_FILE" data.val_files="$VAL_FILE" data.train_batch_size=64 \
  data.max_prompt_length=2048 data.max_response_length=2048 \
  ++data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path="$MODEL" actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=64 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=0.001 \
  ++actor_rollout_ref.actor.data_loader_seed=42 ++data.seed=42 actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  reward_model.reward_manager=batch custom_reward_function.path="$here/reward.py" \
  custom_reward_function.name=compute_score trainer.n_gpus_per_node=8 trainer.nnodes=1 \
  trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=141 \
  trainer.default_local_dir="$OUTPUT_DIR" trainer.total_epochs=2 trainer.logger='["console"]' "$@"
