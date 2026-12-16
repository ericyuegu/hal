# Training handoff for O65 U8192

The [193M all-character run](https://wandb.ai/ericyuegu/hal-o65/runs/o65-sync15-resume8192-1)
finished update 8192 on two B200s. It continued from U3360 without a ledge
penalty. The Mac v1.5.2 release uses the separate U3584 penalty branch.

## Load or resume

Use the [training revision](https://github.com/ericyuegu/hal/tree/f3419adcd8e31adfc4c1c50c6c8799acd2229590/experiments/o65)
for reproduction. Start at `experiments/065_selfplay_ppo.py`. The modules
under `experiments/o65/` implement training, rollouts, policy evaluation,
sampling, PPO math, synchronization and checkpointing. See
[provenance.json](provenance.json) for the exact launch arguments, group
index and hashes. The launch sizes are global. The resolved training
settings are per rank.

The following paths are relative to the original HAL workspace. Weights,
launch scripts, sampler and raw game files live outside Git.

* The [O62 behavior cloning run](https://wandb.ai/ericyuegu/hal/runs/x0zqt5zv)
  supplied the initializer and frozen reference at step 24576,
  `runs/dec13/bc-results/u24576-rl.pt`.
* For evaluation pass the following path as a `pathlib.Path` to
  `hal.eval.self_play_checkpoint.load_evaluation_checkpoint` with
  `device=torch.device("cpu")`. The filename gives the file SHA-256.
  The separate policy digest is in `evaluation.actors.8192`.

  ```text
  runs/sync15/eval/actors/u8192/392b0b84c7c4c09e37d4fd02748a68bb212e7a37af59b1b5611b0a8b568bb2dd.actor.pt
  ```

* To resume, mount Modal volume `hal-o65-profile` at `/o65-results`.
  Keep both rank directories and their shards. Use the same layout and
  pass `/o65-results/sync15-resume8192-1/update-00008192.json` to
  `--resume`. The evaluation actor lacks the optimizer and simulator state.
  Choose a new output name. The local launchers `extend.py` and
  `continuation.py` under `runs/sync15/` cap the target at 8192.
* The sampler is `runs/sync15/ranked.json`. The evaluation receipts and
  replays are under `runs/sync15/bench/{u3584,u8192/r4,u8192/r1}/`.
  Look up a CSV game in `gm.json` for ranked or `focus/gm.json` for the
  top five. Verify the replay against `slp_sha256`. The standalone
  [Phillip benchmark](README.md) covers U8192. The automated Phillip
  watcher stopped at U4096 on a Git revision check.

## Training recipe

* Seed 165, fixed D18 R4, percentile 0.5, KL coefficient 0.1. Sample
  all 332 observed character pairs in proportion to raw ranked counts.
  Per 64 lanes, 54 play current self-play, four play frozen BC and six
  play recent snapshots. Save snapshots every 256 updates and checkpoints
  every 32.
* Each update collects 256 frames from 1,024 active matches across both
  ranks. After 32 critic-only updates, take eight actor optimizer steps
  per update for 65,280 total. Muon actor LR 3e-5, PPO clip 0.2 and batch
  advantage normalization. The depth-zero residual scalar critic uses
  LR 3e-4 and four epochs.
* Reward is 120 per net stock, 50 more for the deciding stock and 0.1 per
  net damage percent. Discount half-life is 30 seconds. GAE lambda is 1.
  Apply the BC KL term only to the actor objective. Returns contain
  gameplay rewards alone.

## Simulator checks

The [cast and Fox evaluations](https://wandb.ai/ericyuegu/hal-o65/runs/o65-sync15-eval-msl)
use frozen BC and the 50M D18 R4 Fox specialist at U3072. The separate
[Marth self-play panel](https://wandb.ai/ericyuegu/hal-o65/runs/o65-sync15-eval-marth)
counts loops by either player across 48 games per update.

| Update | Wins vs BC / 104 | Wins vs Fox / 48 | Games with loops | Loop time | Timeouts |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 101 | 5 | 46 | 57.58% | 20 |
| 5120 | 103 | 12 | 12 | 5.64% | 0 |
| 6144 | 103 | 10 | 12 | 7.02% | 0 |
| 7168 | 104 | 10 | 0 | 0.00% | 0 |
| 8192 | 101 | 14 | 1 | 0.40% | 0 |

Marth loops nearly disappeared in simulator self-play. They persisted
against Phillip Falco in Dolphin. Keep that matchup as a separate check
when testing changes to the policy or reward.

## Opponent identity

All games used a single GM-v1 checkpoint. Its stored configuration names
the all-character imitation model and the `multi_d21_rl` run at step 2301.
It lists Fox, Falco, Marth and Sheik for self-play. The saved settings
include an eight-second discount half-life, teacher KL weights of 0.005
toward the teacher and 0.003 in reverse, and penalties for repeated ledge
catches and offstage stalling. See the public
[learner](https://github.com/vladfi1/slippi-ai/blob/977b7a67d52d77f6183641ce7d86b462f29e18f2/slippi_ai/rl/learner.py#L268-L297)
and [reward code](https://github.com/vladfi1/slippi-ai/blob/977b7a67d52d77f6183641ce7d86b462f29e18f2/slippi_ai/reward.py#L142-L181).

The [published assignment code](https://github.com/vladfi1/slippi-ai/blob/8a6c1a288f91d37e2e2ad3994b5abcc9bdd96e06/slippi_ai/rl/run_lib.py#L438-L462)
writes both character choices to the opponent. With the saved settings
and the [Fox default](https://github.com/vladfi1/slippi-ai/blob/8a6c1a288f91d37e2e2ad3994b5abcc9bdd96e06/slippi_ai/dolphin.py#L45-L52),
that code assigns Fox 62.5% of player slots. The checkpoint lacks the
training revision and actual starts. Historical matchup exposure remains
unknown.
