# %% [markdown]
# # O65 checkpoints against the level 9 CPU
#
# Play an O65 snapshot, or the O63 proxy it started from, through the imitation
# learning CPU sweep: the prior matchup schedule, port 1, instant restart and
# 7,200 frames per boot. The reduction is `vs_cpu_metrics`, so net stocks per
# minute and win rate compare directly with the imitation learning runs.

# %%
import argparse
import dataclasses
import json
from pathlib import Path

import melee
import torch

from hal.eval.batched_self_play import BatchedSelfPlayModel
from hal.eval.batched_self_play import BatchedSelfPlayPolicy
from hal.eval.batched_self_play import EvaluationStream
from hal.eval.cross_stage import PRIOR_SWEEP_SEED_STAGE
from hal.eval.cross_stage import match_rows
from hal.eval.cross_stage import sweep_vs_cpu_prior_with_rows
from hal.eval.cross_stage import vs_cpu_metrics
from hal.eval.harness import default_session_cfg
from hal.eval.harness import run_matches_vec
from hal.eval.match_summary import summarize_trajectory
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint
from hal.eval.self_play_policy import PlayerCondition
from hal.sim.rollout import Slot
from hal.sim.rollout import VecMatch
from hal.sim.session import Matchup
from hal.sim.session import PlayerSetup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matchups", type=int, default=96)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=7200)
    parser.add_argument("--delay", type=int, default=8)
    parser.add_argument("--replan", type=int, default=4)
    parser.add_argument("--percentile", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=0)
    # A BC checkpoint ignores delay conditioning, so its range can be widened.
    parser.add_argument("--widen-delay", action="store_true")
    # Every boot plays this character against a CPU of the same character.
    parser.add_argument("--ditto", type=lambda name: melee.Character[name])
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = load_evaluation_checkpoint(args.checkpoint, device=torch.device("cuda"))
    if args.widen_delay:
        checkpoint.model.ranges = dataclasses.replace(checkpoint.model.ranges, delay=(0, 24))
    condition = PlayerCondition(1.0, args.delay, args.replan, 0, args.percentile)
    waves = 0

    def policy() -> BatchedSelfPlayPolicy:
        nonlocal waves
        streams = tuple(
            EvaluationStream(Slot(match, 1), condition, args.seed + waves * args.workers + match, 0)
            for match in range(args.workers)
        )
        waves += 1
        return BatchedSelfPlayPolicy(
            (BatchedSelfPlayModel(checkpoint.model, checkpoint.statistics, streams, compiled=True),)
        )

    args.output.mkdir(parents=True)
    session_cfg = default_session_cfg(args.output / "replays", instant_match_restart=True)
    if args.ditto is None:
        results, rows = sweep_vs_cpu_prior_with_rows(
            policy,
            session_cfg=session_cfg,
            n_matchups=args.matchups,
            max_parallel=args.workers,
            max_frames=args.max_frames,
            cpu_level=9,
            ego_port=1,
        )
    else:
        players = (
            PlayerSetup(port=1, character=args.ditto, cpu_level=0),
            PlayerSetup(port=2, character=args.ditto, cpu_level=9),
        )
        matches = [
            VecMatch(matchup=Matchup(stage=PRIOR_SWEEP_SEED_STAGE, players=players), model_ports=(1,))
            for _ in range(args.matchups)
        ]
        boots = run_matches_vec(session_cfg, matches, policy, max_frames=args.max_frames, max_parallel=args.workers)
        results = [
            (PRIOR_SWEEP_SEED_STAGE, index, summarize_trajectory(trajectory) if trajectory is not None else None)
            for index, boot in enumerate(boots)
            for trajectory in (boot or [None])
        ]
        rows = match_rows(boots, matches, ego_port=1)
    metrics = vs_cpu_metrics(results, seed=args.seed)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    (args.output / "match_rows.json").write_text(json.dumps([row.as_dict() for row in rows]) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
