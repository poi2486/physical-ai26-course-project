# Cutlery Arrangement experiments

How to reproduce the results of the report. Setup is unchanged: see [Getting Started](docs/getting_started.md).
The simulator only accepts `--device=cuda:0`; `cuda:1` and higher stop with an error or hang. To use another card, make it the only visible one: `CUDA_VISIBLE_DEVICES=1 python scripts/rollout.py --device=cuda:0 ...`.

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

Further runs, successes in 50 rollouts (start conditions: seed 42, last column seed 43). The first run of each policy above is its official result.

| Training data | Training seed | Official range | Round 1 range | Official range, seed 43 |
|---|---|---|---|---|
| Round 1 | 1000 | 1 (repeat 0) | 49 | 1 |
| Round 1 | 2000 | 0 | 49 | not run |
| Control | 1000 | 49 (repeat 49) | 0 | 44 |
| Control | 2000 | 43 | 0 | not run |
| Round 2 | 1000 | 44 (repeat 46) | 0 | 47 |
| Round 2 | 2000 | 43 | 0 | not run |
| Round 1 + Round 2 | 1000 | 44 | 39 | 47 |

Round 2 policy (seed 1000), official range, seed 42: checkpoint 20,000 17/50, checkpoint 60,000 46/50, last checkpoint with 50 of 100 predicted actions executed 45/50.

Finished placements (stricter rule: official rule, gripper open, both utensils at most 1 cm above their resting height, held for 1 s), 50 rollouts, seed 42. Every rollout is listed in `scripts/experiments/finished_results.csv`:

| Policy | Start range | Official rule met | Finished |
|---|---|---|---|
| Round 1 | Round 1 | 48 | 47 |
| Control | official | 46 | 43 |
| Round 2 | official | 47 | 43 |
| Round 1 + Round 2 | official | 45 | 41 |

The plate position is not recorded. In the CSV, `official_by_start_plate` is also 1 for Round 2 episode 13 and control episodes 39 and 47, but the videos show that the plate had been pushed, so the table does not count them. Control episodes 36 and 48 are estimates for the same reason. In 8 finished rollouts the knife ends 2.2 cm below its resting height, which the rule does not exclude.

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
# Second training seed (steps, then training seed)
bash scripts/experiments/train_and_eval.sh r1 100000 2000
bash scripts/experiments/train_and_eval.sh r2 100000 2000
# Both rounds together: merge them into datasets/r12/all, then train with the same settings
HF_LEROBOT_HOME=$PWD/datasets .venv/bin/lerobot-edit-dataset --repo_id r12/all --operation.type merge --operation.repo_ids "['r1/all','r2/all']"
bash scripts/experiments/train_and_eval.sh r12
```

Other checkpoints: change `checkpoints/last` in `--policy_checkpoint_path`. Fewer executed actions: `--policy_action_horizon=50`.

```bash
# Coverage of the evaluation ranges
.venv/bin/python scripts/store.py ingest --dataset datasets/r1/all --name r1
.venv/bin/python scripts/store.py verify --store stores/r1 --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl
# Control: the round-1 policy on its own collection ranges (simulator environment)
python scripts/rollout.py --task=scripts/experiments/cutlery_in_range_eval.py --eval_rounds=50 --seed=42 <policy arguments>
# The same rollout with a video and object tracks per episode
python scripts/experiments/rollout_video.py --video_dir outputs/videos/<name> <all rollout.py arguments>
# Finished placements; for the Round 1 ranges use cutlery_finished_in_range_eval.py
python scripts/experiments/rollout_video.py --video_dir outputs/videos/<name> --task=scripts/experiments/cutlery_finished_eval.py --eval_rounds=50 --seed=42 <policy arguments>
python3 scripts/experiments/finished_summary.py outputs/videos/<name> > results.csv
# Figure 5 of the report, from the recorded tracks (needs matplotlib)
python3 scripts/experiments/reach_figure.py outputs/videos reach.png
# Frame-level check of the demonstrations (second argument: only the first N episodes)
.venv/bin/python scripts/experiments/demo_audit.py datasets/r2/all 99
# First error of every failed rollout, from the recorded tracks
.venv/bin/python scripts/experiments/fail_class.py outputs/videos/<name>
# Rollouts whose simulation state was broken (see below)
.venv/bin/python scripts/experiments/sim_health.py outputs/videos/<name>
# Success rates, paired tests and figures
.venv/bin/python scripts/experiments/analyze_rounds.py --help
```

Pass all specs in one `verify` call: each call replaces the figures of the previous one.

`rollout.py` names its per-episode log by the second. Do not start two rollouts in the same second, or both write to the same file.

The physics engine sometimes stops with `CUDA error, code 700`. Before that, the recorded positions become invalid or leave the scene, and `rollout.py` counts these episodes as ordinary failures. Run `sim_health.py` on the recorded tracks, discard such a run and repeat it. All runs in the tables above were complete, and `sim_health.py` found no broken state in those with recorded tracks.

## Changes to the state machine

Same 32 start positions from the evaluation range, scored with the evaluation's success squares:

| State machine | Both placed |
|---|---|
| Original: the lift target follows the live object position | 11/32 |
| Lift target fixed at the start of the phase | 25/32 |
