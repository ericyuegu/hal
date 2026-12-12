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


def test_frozen_opponent_records_actions_but_not_learner_critic_features() -> None:
    import torch

    table = exp.DenseRollout(64, exp.FrameStore(130, 1, torch.device("cpu")))

    def output(width: int, value: int):
        return exp.PolicyEvaluation(
            torch.full((2, 4, 4), value),
            torch.full((2, 16), float(value)),
            (torch.full((2, 4, 3), float(value)),),
            exp.CriticFeatures(*(torch.full((2, width), float(value)) for _ in range(6))),
        )

    ids = torch.tensor([0, 1])
    table.record_evaluation(ids, output(512, 1), torch.ones(2))
    table.record_evaluation(ids, output(256, 2), torch.ones(2) * 2, torch.tensor([False, True]), store_features=False)
    assert table.actions[:2, 0, 0].tolist() == [1, 2]
    assert table.behavior[:2, 0].tolist() == [1, 2]
    assert table.values[:2].tolist() == [1, 2]
    assert table.evaluation.log_distributions[0][:2, 0, 0].tolist() == [1, 2]
    assert table.evaluation.features.trunk[:2].eq(1).all()
