import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from hal.sim.trajectory import Trajectory

spec = importlib.util.spec_from_file_location(
    "o66_eval", Path(__file__).resolve().parents[2] / "experiments/o66/evaluate.py"
)
assert spec and spec.loader
ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev
spec.loader.exec_module(ev)


def test_port_swaps_and_bootstrap() -> None:
    games = ev.schedule(16)
    assert len(games) == 384
    assert len({(g.seed, g.port) for g in games}) == 384
    assert len({(g.stage, g.seed, g.target) for g in games}) == 192
    rows = []
    for g in games:
        t = Trajectory(
            np.array([0, 1, 2]),
            {
                1: {"stock": np.array([4, 0, np.nan]), "percent": np.zeros(3)},
                2: {"stock": np.array([4, 1, np.nan]), "percent": np.zeros(3)},
            },
            np.zeros(3),
        )
        rows.append(ev.score(t, g, "terminal"))
    assert ev.summarize(rows)["pooled"]["ci95"] == [0.5, 0.5]
    assert ev.summarize(rows[:24])["pooled"]["ci95"] is None
    with pytest.raises(ValueError, match="incomplete pair"):
        ev.summarize(rows[:-1])


def test_timeout_and_early_end() -> None:
    game = ev.schedule(1)[0]
    t = Trajectory(
        np.array([0, 28800]),
        {p: {"stock": np.array([4, 2]), "percent": np.array([0, p * 10])} for p in [1, 2]},
        np.zeros(2),
    )
    assert ev.score(t, game, "timeout")["score"] == 1
    with pytest.raises(ValueError, match="premature"):
        ev.score(t, game, "terminal")


def test_followup_uses_disjoint_pairs() -> None:
    assert ev.schedule(1) + ev.schedule(3, 1) == ev.schedule(4)
    with pytest.raises(ValueError, match="pair indices"):
        ev.schedule(2, 15)
