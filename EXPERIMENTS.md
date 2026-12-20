# Cutlery Arrangement experiments

How to reproduce the results of the report. Setup is unchanged: see [Getting Started](docs/getting_started.md).
All simulator processes run on `cuda:0`; other GPUs are not supported by the simulator.

## Branches

| Branch | Content |
|---|---|
| `r1-baseline` | Unmodified task and state machine, coverage specs, experiment scripts |
| `r2-coverage` | Round 2: collection ranges of the evaluation, fixed lift target, evaluation-equal success rule, analysis tools |

`eval/` is unchanged in every branch.

## Results

Official evaluation file, 50 rollouts, seed 42, checkpoint at step 100,000:

| Policy | Episodes | Success |
|---|---|---|
| Round 1 | 100 | 1/50 |
| Round 2, size-matched control | 99 | 49/50 |
| Round 2, all episodes | 194 | 44/50 |

On the Round 1 collection ranges: Round 1 policy 49/50, Round 2 policy (all episodes) 0/50.

## Commands

```bash
# Round 1, on r1-baseline: 100 episodes, seeds 1001-1004
bash scripts/experiments/record_parallel.sh r1 25 4 1001
# Round 2, on r2-coverage: 204 attempts (194 saved), seeds 2101-2106
bash scripts/experiments/record_parallel.sh r2 34 6 2101
# Merge, train ACT for 100,000 steps (seed 1000), evaluate the last checkpoint: 50 rollouts, seed 42
bash scripts/experiments/train_and_eval.sh r1
bash scripts/experiments/train_and_eval.sh r2
```

Size-matched control: merge `r2/part0`, `r2/part1` and `r2/part2` only, then train with the same settings. These are episodes 0-98 of the Round 2 dataset. They miss the coverage requirement in one fork, one knife and one light cell.

```bash
# Coverage of the evaluation ranges
.venv/bin/python scripts/store.py ingest --dataset datasets/r1/all --name r1
.venv/bin/python scripts/store.py verify --store stores/r1 --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
# Control: the round-1 policy on its own collection ranges (simulator environment)
python scripts/rollout.py --task=scripts/experiments/cutlery_in_range_eval.py --eval_rounds=50 --seed=42 <policy arguments>
# The same rollout with a video and object tracks per episode
python scripts/experiments/rollout_video.py --video_dir outputs/videos/<name> <all rollout.py arguments>
# Success rates, paired tests and figures
.venv/bin/python scripts/experiments/analyze_rounds.py --help
```

Pass all specs in one `verify` call: each call replaces the figures of the previous one.

`rollout.py` names its per-episode log by the second. Do not start two rollouts in the same second, or both write to the same file.

## Changes to the state machine

Same 32 start positions from the evaluation range, scored with the evaluation's success squares:

| State machine | Both placed |
|---|---|
| Original: the lift target follows the live object position | 11/32 |
| Lift target fixed at the start of the phase | 25/32 |
