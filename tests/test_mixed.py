import os
from pathlib import Path
import tyro
from test_065_loop import exp
from experiments.o65.pilot import training_command, PLAIN_SHA256, FOX1_SHA256


def test_mixed_commands():
    for coefficient in (10, 0.1):
        for target in ("fox", "mirror"):
            name = ("bc10-" if coefficient == 10 else "bc01-") + target
            cmd = training_command(
                Path("delivery"),
                Path("train"),
                tuple(sorted(os.sched_getaffinity(0)))[:16],
                matches=64,
                groups=4,
                updates=672,
                checkpoint_every=32,
                warmup=32,
                arm=name,
            )
            cfg = tyro.cli(exp.NativeCli, args=cmd[3:])
            assert cfg.training.lane_layout == "half_fixed" and cfg.training.seed == 165
            assert cfg.fixed_lambda == coefficient and cfg.fixed_percentile == 0.5
            assert cfg.training.opponent_sha256 == (FOX1_SHA256 if target == "fox" else PLAIN_SHA256)
            assert (cfg.opponent_path == cfg.checkpoint) == (target == "mirror")
