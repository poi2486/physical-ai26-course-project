#!/usr/bin/env bash
# Merge the parts of one round, train ACT, and evaluate the last checkpoint.
#
#   bash scripts/experiments/train_and_eval.sh <round> [steps] [training_seed] [eval_rounds] [eval_seed]
#
# Run from the repository root. TRAIN_GPU picks the training GPU (default 1); rollout always runs on cuda:0.
set -eu
ROUND=$1; STEPS=${2:-100000}; TSEED=${3:-1000}; ROUNDS=${4:-50}; ESEED=${5:-42}
export HF_LEROBOT_HOME=$PWD/datasets CUDA_DEVICE_ORDER=PCI_BUS_ID
NAME=${ROUND}_act_s$TSEED; OUT=outputs/train/$NAME; mkdir -p outputs/logs
if [ ! -e "datasets/$ROUND/all" ]; then
  parts=$(ls -d datasets/"$ROUND"/part* | sed "s#datasets/\(.*\)#'\1'#" | paste -sd, -)
  .venv/bin/lerobot-edit-dataset --repo_id "$ROUND/all" --operation.type merge --operation.repo_ids "[$parts]"
fi
CUDA_VISIBLE_DEVICES=${TRAIN_GPU:-1} .venv/bin/lerobot-train --dataset.repo_id="$ROUND/all" --dataset.root="datasets/$ROUND/all" \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false --batch_size=8 --num_workers=8 \
  --steps="$STEPS" --save_freq=20000 --seed="$TSEED" --wandb.enable=false \
  --output_dir="$OUT" --job_name="$NAME" > "outputs/logs/${NAME}_train.log" 2>&1
set +u; source scripts/sim_env.sh; set -u
python scripts/rollout.py --task=eval/cutlery_arrangement_eval.py --policy_type=lerobot-act \
  --policy_checkpoint_path="$OUT/checkpoints/last/pretrained_model" --device=cuda:0 --enable_cameras --headless \
  --eval_rounds="$ROUNDS" --seed="$ESEED" > "outputs/logs/${NAME}_rollout.log" 2>&1
grep -i "final success rate" "outputs/logs/${NAME}_rollout.log"
