"""Evaluate an immutable O65 snapshot or the pinned O63 proxy against anchors.

Example: uv run python scripts/eval_o65.py --checkpoint runs/o65-eval/proxy.pt
--anchors runs/o65-eval/proxy.pt --output runs/o65-eval/check-1
--simulators dolphin --max-frames 1200 --opponent-player-id 3
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro

from hal.eval.conditioned_matchups import evaluate
from hal.eval.conditioned_matchups import pilot_protocol
from hal.eval.conditioned_matchups import read_protocol
from hal.eval.self_play_policy import PercentileProcess
from hal.eval.self_play_policy import PlayerCondition
from hal.models.self_play import DecoderPrecision


@dataclass(frozen=True, slots=True)
class Args:
    checkpoint: Path
    anchors: tuple[Path, ...]
    output: Path
    data_dir: Path | None = None
    protocol: Path | None = None
    lambda_grid: tuple[float, ...] = ()
    cadence_grid: tuple[Literal["8/4", "10/2"], ...] = ()
    split: Literal["selection", "held_out"] = "selection"
    simulators: tuple[Literal["msl", "dolphin"], ...] = ("msl", "dolphin")
    lambda_value: float = 1.0
    opponent_lambda: float = 1.0
    delay: int = 8
    replan: int = 4
    opponent_delay: int = 8
    opponent_replan: int = 4
    player_id: int = 0
    opponent_player_id: int = 0
    percentile: float = 0.95
    opponent_percentile: float = 0.95
    # Beta alpha, Beta beta and time constant in frames; u then drifts during play.
    percentile_process: tuple[float, float, float] | None = None
    opponent_percentile_process: tuple[float, float, float] | None = None
    # The walk's Beta draw is rescaled onto this range of u.
    percentile_range: tuple[float, float] = (0.0, 1.0)
    opponent_percentile_range: tuple[float, float] = (0.0, 1.0)
    history_mode: Literal["block", "sliding"] = "block"
    compare_events: bool = False
    max_frames: int = 28924
    device: str = "cuda"
    execution: Literal["serial", "batched"] = "batched"
    dolphin_workers: int = 8
    decoder_precision: DecoderPrecision | None = None


def main(args: Args) -> None:
    torch.set_num_threads(2)
    process = (
        None
        if args.percentile_process is None
        else PercentileProcess(*args.percentile_process, *args.percentile_range)
    )
    opponent_process = (
        None
        if args.opponent_percentile_process is None
        else PercentileProcess(*args.opponent_percentile_process, *args.opponent_percentile_range)
    )
    grid = None
    if args.lambda_grid or args.cadence_grid:
        pairs = []
        cadences = (
            tuple((int(d), int(r), int(d), int(r)) for d, r in (cadence.split("/") for cadence in args.cadence_grid))
            if args.cadence_grid
            else ((args.delay, args.replan, args.opponent_delay, args.opponent_replan),)
        )
        for delay, replan, opponent_delay, opponent_replan in cadences:
            for value in args.lambda_grid or (args.lambda_value,):
                pairs.append(
                    (
                        PlayerCondition(value, delay, replan, args.player_id, args.percentile, process),
                        PlayerCondition(
                            args.opponent_lambda,
                            opponent_delay,
                            opponent_replan,
                            args.opponent_player_id,
                            args.opponent_percentile,
                            opponent_process,
                        ),
                    )
                )
        grid = tuple(pairs)
    evaluate(
        args.checkpoint,
        args.anchors,
        args.output,
        protocol=pilot_protocol(max_frames=args.max_frames) if args.protocol is None else read_protocol(args.protocol),
        split=args.split,
        conditions=(
            PlayerCondition(args.lambda_value, args.delay, args.replan, args.player_id, args.percentile, process),
            PlayerCondition(
                args.opponent_lambda,
                args.opponent_delay,
                args.opponent_replan,
                args.opponent_player_id,
                args.opponent_percentile,
                opponent_process,
            ),
        ),
        simulators=args.simulators,
        data_dir=args.data_dir,
        device=args.device,
        history_mode=args.history_mode,
        compare_events=args.compare_events,
        condition_grid=grid,
        execution=args.execution,
        dolphin_workers=args.dolphin_workers,
        decoder_precision=args.decoder_precision,
    )


if __name__ == "__main__":
    main(tyro.cli(Args))
