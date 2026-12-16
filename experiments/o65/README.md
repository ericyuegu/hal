# O65 self-play PPO

O65 collects MSL rollouts, fits a separate critic, then trains the actor with
joint PPO and a direct KL loss. Read [plan.md](plan.md) for the math and
[pilot-protocol.md](pilot-protocol.md) for the 17M proxy pilot.
[pfsp-league-protocol.md](pfsp-league-protocol.md) states the current
anti-collapse treatment.

Build MSL and the adapter with [the native instructions](../../hal/sim/NATIVE.md).
A local functional run can use smaller actor steps to fit the RTX 3060:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 \
PYTHONPATH="$HOME/src/melee-sim-light:$PWD" \
uv run python experiments/065_selfplay_ppo.py train \
  --checkpoint runs/proxy/final.pt --sampler experiments/o65/pilot-sampler.json \
  --data-dir "$HOME/src/melee-sim-light/data" --output runs/native-check \
  --cpus 0 1 --groups 1 --matches-per-shard 8 --updates 3 \
  --training.windows-per-step 32 --training.critic-warmup-updates 0 \
  --training.advantage-scale batch --training.checkpoint-interval 3 --verify-resume
```

This run bypasses critic warmup, so it scales advantages by each minibatch's
spread. The hardware pilot uses 512 windows per actor step and calibrates
lambda_max and the fixed advantage scale during warmup. A short local run checks execution;
use the fixed final evaluation to assess learning.

Training uses graphs for rollout, reference replay and actor backward. The
trunk and decoder compute in BF16, with FP32 probability arithmetic and critic
heads. Training uses stored behavior log-probabilities. [performance.md](performance.md)
records measured server times and the pilot projections.

Each update prints a compact, flushed progress line and appends metrics to
`metrics.jsonl`. Checkpoint lines report capture, worker and wait seconds;
snapshot lines report league rotation time. The fixed-lane pilot warms
preallocated slot policies before use and loads banked weights into them at
rotation.
The trainer records resolved
settings, environment and input hashes in `resolved.json`. It publishes
checkpoint manifests after writing their referenced files. `--resume` restores
complete training state; `--updates` sets the total update count. The optional
`--verify-resume` checks restored state and the next update against repeated
controls, then restores the starting checkpoint.

[pilot.py](pilot.py) builds MSL, trains with per-anchor progress metrics,
publishes every 32 updates, then evaluates the final checkpoint in MSL.
Inspect its Modal request locally:

```sh
uv run python -m scripts.launch_o65_modal --mode pilot --dry-run
```

The input files record simulator and checkpoint hashes, sampler counts and the
final evaluation grid. [The evaluation instructions](../../hal/eval/O65.md)
describe paired matches and outcome statistics.

## Synchronous PPO on one host

Use one process per GPU with the native `train` command. For example, replace
`uv run python` in the local example with
`uv run python -m torch.distributed.run --standalone --nproc-per-node=2`.
Use `--training.league-selection latest` and set
`--training.actor-microbatches 2` for that small example. Leave W&B and
publication flags unset. Each process writes under `OUTPUT/rank-N`.

The CPU list, windows per step and microbatch count are global. Each must
divide evenly across GPUs. Each process collects its own games and orders
its own windows. The learner combines decision counts and advantage moments
across all GPUs, then sums gradients before clipping. The optimizer runs on
every GPU. The order of windows can change with GPU count.

Use `--training.actor-only-kl` to keep the direct actor penalty and remove KL
from the critic targets and advantages. Set `--fixed-lambda` for its weight.
With `--training.lane-layout self_play_heavy` and a multiple of four shards,
`--grouped-opponents` places each frozen opponent in one quarter of the pool.
Logical match IDs still determine seeds and opponent roles.

Use `--profile-update N` for CUDA timings on one update. Buffer streams
overlap. Measure throughput with the sum of frames divided by the slowest
rank's elapsed time. Measure startup and checkpoint costs separately.

Resume with the same world size and layout. Pass the top-level
`OUTPUT/update-00000032.json` to `--resume` and use a new output directory.
This index binds each rank manifest by SHA-256. Retain all rank directories
and shards together. Each rank has its own simulator, action queues and RNG.

## Final U8192 checkpoint

The [training handoff](2026-12-16/handoff.md) identifies the final actor
without a ledge penalty and the two-rank checkpoint needed to resume.
Against Phillip GM-v1, executing one action per plan gained 8.42 percentage
points on the five most frequent matchups. The separate ranked sample was
inconclusive. See the [matched games and analysis](2026-12-16/README.md).

## Ledge penalty

The default penalty is zero. Set `--training.ledge-penalty 0.6` to transfer
0.6 reward units to the opponent on each qualifying catch. The fourth or
later catch in a span of 240 frames qualifies if neither player changed
stocks or percent and the opponent was vulnerable toward center one frame
before the catch. See [the U3584 results](2026-12-15/README.md) for the
matched games, checkpoint hashes and the separate U3712 replan comparison.

When branching from an unpenalized checkpoint, pass the parent's full Git
SHA with `--ledge-parent-sha` and the group index with `--resume`. The new
catch history starts empty. Incomplete games stay out of episode return
metrics. For subsequent exact resumes, omit `--ledge-parent-sha` and keep
the penalty unchanged. The checkpoint restores 240 frames of catch history
per player and simulator group.

## Module layout

Run `experiments/065_selfplay_ppo.py train --verify-resume` to check the next
update after restore. The training modules live under `experiments/o65/`.

- `math.py`: counter RNG, GAE, KL, critic loss, and advantage statistics.
- `sampling.py`: episode start, stage/character, cadence, and lambda/percentile samplers.
- `league.py`: PFSP probabilities, league entry eviction, and learner state.
- `policy.py`: frame store, action ring, dense rollout tables, and graphed `TransformerPolicy`.
- `rollout.py`: dual-buffer async `NativeSimulatorShard` and `RolloutEngine`.
- `tracing.py`: per-match `.npz` trace recorder with shaped rewards.
- `trainer.py`: `TrainConfig`, `Trainer`, critic/actor fitting, PFSP + exploiter rotation, metrics.
- `checkpoint.py` saves and restores `hal.o65.training.v13` and checks resume parity.
- `pilot.py`: bounded pilot and ablation orchestration.

## Fox mirror studies

Use `--mode ablation --sweep NAME --arms d8-high d18-high --dry-run` with
`scripts.launch_o65_modal` to inspect the resolved training commands. The
default ablation set still uses the original O63 proxy. Fox arms require the
corresponding file in `pilot.EXTRA_INPUTS` on the results volume. Each worker
checks the file hash before training. Ablation runs publish checkpoints every
32 updates and leave gameplay evaluation to the caller.

The dense O63 arms use replan 4 and delay 8 or 18. The high and center arms
sample episode percentiles from Beta(5, 1.3) and Beta(3, 3) respectively.
`long8` and `long8-pfsp` extend the high arm to 2,304 updates. The two
`fox1` arms start from the same historical actor. The fixed arm always plays
the frozen copy. The self-play arm also plays the current learner and recent
snapshots. Compare optimizer steps as well as rollout counts.

`plain8` and `plain18` start from O62 XY. To create the input, run
`uv run python -m experiments.o65.plain_bc --source PATH --output o62-start.pt`
with the pinned BC checkpoint and statistics. This preserves the action
weights and initializes the new conditioning layers to zero. The arms hold
the percentile at 0.5 and the KL coefficient at 10.

The [December 12 study](2026-12-12/README.md) compares the proxy rerun,
plain BC, KL penalties, reaction delays and opponent selection in gameplay.
