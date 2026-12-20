#!/usr/bin/env bash
# Record one dataset round with several state-machine processes on GPU 0.
#
#   bash scripts/experiments/record_parallel.sh <round> [attempts_per_process] [processes] [first_seed]
#
# Run from the repository root. The simulator only supports cuda:0 ("GPUs other than cuda:0 are
# not currently supported"), so the processes share that GPU. Each process has its own seed,
# dataset id and HDF5 file.
# Round 1 (course default configuration) corresponds to: record_parallel.sh r1 25 4 1001
set -u
ROUND=$1; N=${2:-25}; P=${3:-4}; SEED=${4:-1001}
source scripts/sim_env.sh
mkdir -p outputs/logs outputs/hdf5
[ -e "datasets/$ROUND" ] && { echo "datasets/$ROUND already exists" >&2; exit 1; }
pids=()
for ((i = 0; i < P; i++)); do
  python scripts/datagen/generate.py --task HCIS-CutleryArrangement-SingleArm-v0 --num_demos "$N" \
    --device cuda:0 --enable_cameras --headless --record --use_lerobot_recorder \
    --lerobot_dataset_repo_id "$ROUND/part$i" --dataset_file "outputs/hdf5/${ROUND}_part$i.hdf5" \
    --seed $((SEED + i)) > "outputs/logs/${ROUND}_part$i.log" 2>&1 &
  pids+=($!); sleep 8
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
for f in outputs/logs/"$ROUND"_part*.log; do echo "$f: $(grep -o 'Data Usage\][0-9/]* success' "$f" | tail -1)"; done
exit $rc
