"""League bank entries, PFSP weighting/eviction, and learner state containers."""

from __future__ import annotations

import dataclasses
import hashlib
import io
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from experiments.o65.math import DelayReplan

if TYPE_CHECKING:
    from experiments.o65.policy import LoopPolicy

LEAGUE_FORMAT = "hal.o65.league.v1"


@dataclasses.dataclass(frozen=True, slots=True)
class LeagueEntry:
    """Hold an immutable host copy of opponent weights; sha256 names its checkpoint shard."""

    entry_id: int
    update: int
    weights: dict[str, Tensor]
    sha256: str


def league_payload(entry_id: int, update: int, weights: dict[str, Tensor]) -> bytes:
    buffer = io.BytesIO()
    torch.save({"format": LEAGUE_FORMAT, "entry_id": entry_id, "update": update, "weights": weights}, buffer)
    return buffer.getvalue()


def league_entry(entry_id: int, update: int, state: dict[str, Tensor]) -> LeagueEntry:
    weights = {name: value.detach().to(device="cpu", copy=True) for name, value in state.items()}
    digest = hashlib.sha256(league_payload(entry_id, update, weights)).hexdigest()
    return LeagueEntry(entry_id, update, weights, digest)


def load_league_entry(path: Path, entry_id: int, update: int, digest: str, names: set[str]) -> LeagueEntry:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if (
        not isinstance(raw, dict)
        or set(raw) != {"format", "entry_id", "update", "weights"}
        or (raw["format"], raw["entry_id"], raw["update"]) != (LEAGUE_FORMAT, entry_id, update)
        or not isinstance(raw["weights"], dict)
        or set(raw["weights"]) != names
    ):
        raise ValueError("league shard identity or schema mismatch")
    return LeagueEntry(entry_id, update, raw["weights"], digest)


def pfsp_probabilities(
    entry_ids: Sequence[int], stock_shares: dict[int, float], *, power: float, uniform: float
) -> list[float]:
    """Mix prioritized (1 - stock_share)^power weights with a uniform exploration floor."""
    weights = [max(0.05, 1 - stock_shares[entry_id]) ** power for entry_id in entry_ids]
    total = sum(weights)
    return [(1 - uniform) * weight / total + uniform / len(weights) for weight in weights]


def evict_weakest_entry(
    league: list[LeagueEntry],
    stock_shares: dict[int, float],
    *,
    protected: set[int],
    protect_milestones: bool = True,
) -> list[LeagueEntry]:
    """Evict the entry the student beats most, sparing pi_ref, protected ids, and earliest milestones."""
    start = 4 if protect_milestones else 1
    candidates = [row.entry_id for row in league[start:-1] if row.entry_id not in protected]
    if not candidates:
        candidates = [row.entry_id for row in league[1:-1] if row.entry_id not in protected]
    evicted = max(candidates, key=lambda entry_id: (stock_shares[entry_id], -entry_id))
    del stock_shares[evicted]
    return [row for row in league if row.entry_id != evicted]


@dataclasses.dataclass(slots=True)
class Learner:
    policy: LoopPolicy
    actor_optimizer: torch.optim.Optimizer
    critic_optimizer: torch.optim.Optimizer
    scheduler: torch.optim.lr_scheduler.LambdaLR
    warming: bool
    warmup_moments: dict[DelayReplan, tuple[int, float, float]] = dataclasses.field(default_factory=dict)
    owner: int = -1
    actor_steps: int = 0
    started: bool = False
    age: int = 0
    training_updates: int = 0
    stock_share: float = 0.5
    retires: int = 0
    banks: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class ExploiterState:
    owner: int
    model: dict[str, Tensor]
    actor_optimizer: dict[str, object]
    critic_optimizer: dict[str, object]
    scheduler: dict[str, object]
    warming: bool
    warmup_moments: dict[DelayReplan, tuple[int, float, float]]
    actor_steps: int
    started: bool
    age: int
    training_updates: int
    stock_share: float
    retires: int
    banks: int
