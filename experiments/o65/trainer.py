"""PPO/KL Trainer, PFSP + exploiter leagues, metrics, and window placement."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import time
from collections import defaultdict
from collections.abc import Iterator
from collections.abc import Sequence
from pathlib import Path
from typing import Literal
from typing import cast

import numpy as np
import torch
from torch import Tensor

from experiments.o65 import ledge
from experiments.o65 import sync
from experiments.o65.league import LeagueEntry
from experiments.o65.league import Learner
from experiments.o65.league import evict_weakest_entry
from experiments.o65.league import league_entry
from experiments.o65.league import pfsp_probabilities
from experiments.o65.math import ACTION_STATE_COUNT
from experiments.o65.math import FACTOR_ORDER
from experiments.o65.math import SMASH_ACTION_STATES
from experiments.o65.math import CounterRng
from experiments.o65.math import DecisionBatch
from experiments.o65.math import DecisionReduction
from experiments.o65.math import DelayReplan
from experiments.o65.math import _check_discount
from experiments.o65.math import _check_finite
from experiments.o65.math import advantage_moments
from experiments.o65.math import advantage_statistics
from experiments.o65.math import critic_loss
from experiments.o65.math import dense_advantages
from experiments.o65.math import explained_variance
from experiments.o65.math import regularized_reward
from experiments.o65.policy import BLOCK
from experiments.o65.policy import CHARACTER
from experiments.o65.policy import CLOCK
from experiments.o65.policy import CRITIC_FEATURE_NAMES
from experiments.o65.policy import EPISODE
from experiments.o65.policy import IDENTITY
from experiments.o65.policy import LANE
from experiments.o65.policy import LENGTH
from experiments.o65.policy import MATCH
from experiments.o65.policy import NATIVE_COLUMN_LAYOUT
from experiments.o65.policy import SIDE
from experiments.o65.policy import STAGE
from experiments.o65.policy import START
from experiments.o65.policy import STREAM
from experiments.o65.policy import CriticFeatures
from experiments.o65.policy import DenseRollout
from experiments.o65.policy import FrameStore
from experiments.o65.policy import LoopPolicy
from experiments.o65.policy import PolicyEvaluation
from experiments.o65.policy import ReplayBatch
from experiments.o65.policy import TransformerPolicy
from experiments.o65.policy import _take_evaluation
from experiments.o65.policy import concatenate_replays
from experiments.o65.policy import decision_batch
from experiments.o65.policy import factor_kl
from experiments.o65.policy import replay_batch
from experiments.o65.policy import window_evaluation
from experiments.o65.policy import window_indices
from experiments.o65.rollout import NativeSimulatorShard
from experiments.o65.rollout import Rollout
from experiments.o65.rollout import RolloutEngine
from experiments.o65.sampling import percentile_bin
from hal.inference.cuda_graph import CapturePool
from hal.inference.cuda_graph import CompilationStartCounter
from hal.models.replay_actor import ActorLoss
from hal.models.replay_actor import ActorTargets
from hal.models.self_play import CriticKind
from hal.models.self_play import SelfPlayTransformer
from hal.models.self_play import validate_critic
from hal.models.window_replay import ReplayOutput
from hal.sim import native
from hal.training.muon import SingleDeviceMuonWithAuxAdam
from hal.wire import ACTION_DIM


@dataclasses.dataclass(frozen=True, slots=True)
class TrainConfig:
    seed: int = 65
    # A 30-second half-life covers about one stock exchange.
    gamma: float = 2 ** (-1 / 1800)
    damage_reward: float = 0.0
    ledge_penalty: float = 0.0
    lane_layout: Literal["anchor_heavy", "self_play_heavy", "reference_only"] = "anchor_heavy"
    league_selection: Literal["pfsp", "latest", "exploiters"] = "pfsp"
    exploiter_stagger: int = 64
    exploiter_retire_share: float = 0.7
    exploiter_min_updates: int = 16
    exploiter_max_updates: int = 192
    exploiter_bank_share: float = 0.55
    exploiter_critic_warmup: int = 8
    exploiter_warmup_steps: int = 8
    exploiter_actor_lr: float = 1e-5
    actor_optimizer: Literal["muon", "adam"] = "muon"
    actor_lr: float = 1e-5
    critic_lr: float = 3e-4
    critic: CriticKind = "hl_gauss"
    critic_hidden_dim: int = 128
    critic_depth: int = 0
    critic_epochs: int = 4
    windows_per_step: int = 512
    # Each actor step and the reference pass run in this many window chunks,
    # because every captured CUDA graph keeps a private pool at its peak size.
    actor_microbatches: int = 1
    decisions_per_window: int = 16
    clip_epsilon: float = 0.2
    gradient_clip: float = 1.0
    # Weight of the critic's HL-Gauss loss in the actor step, which trains the trunk;
    # the critic heads train only in critic fitting.
    value_loss_coefficient: float = 0.1
    warmup_steps: int = 32
    critic_warmup_updates: int = 32
    actor_only_kl: bool = False
    head_start_frames: int = 0
    lambda_spread_multiplier: float = 3.0
    # "warmup" divides PPO and direct KL by the pooled advantage spread measured
    # during critic warmup, where KL is zero. "batch" uses each step's spread of
    # KL-regularized advantages, which grows with KL and weakens the KL term.
    advantage_scale: Literal["warmup", "batch"] = "warmup"
    snapshot_interval: int = 64
    max_league_size: int = 32
    # Rotated slots sample league entries with weight max(0.05, 1 - stock share)^power,
    # mixed with this uniform fraction so entries with stale shares return to play.
    pfsp_power: float = 2.0
    pfsp_uniform: float = 0.2
    # Per-update EMA of stocks taken / (taken + lost) against each entry. Stocks count
    # within any rollout, so the share needs no completed match.
    stock_share_ema_alpha: float = 0.2
    # Anchor PPO + direct KL scale by clip((2 * (1 - stock share))^power, 0.25, 1.75); zero disables.
    opponent_weight_power: float = 1.0
    checkpoint_interval: int = 32
    deterministic: bool = False

    def __post_init__(self) -> None:
        if type(self.actor_only_kl) is not bool:
            raise ValueError("actor_only_kl must be boolean")
        _check_discount("gamma", self.gamma)
        if self.lane_layout not in ("anchor_heavy", "self_play_heavy", "reference_only"):
            raise ValueError("unsupported lane layout")
        if self.league_selection not in ("pfsp", "latest", "exploiters"):
            raise ValueError("unsupported league selection")
        if self.lane_layout == "reference_only" and self.league_selection != "latest":
            raise ValueError("reference-only play has no opponent selection")
        if self.league_selection == "exploiters" and self.lane_layout != "anchor_heavy":
            raise ValueError("exploiters require anchor_heavy lanes")
        if (
            self.league_selection == "exploiters"
            and self.advantage_scale == "warmup"
            and self.exploiter_critic_warmup == 0
        ):
            raise ValueError("exploiter warmup advantage scale requires critic warmup")
        for name in ("exploiter_stagger", "exploiter_critic_warmup", "exploiter_warmup_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not 1 <= self.exploiter_min_updates <= self.exploiter_max_updates or any(
            type(value) is not int for value in (self.exploiter_min_updates, self.exploiter_max_updates)
        ):
            raise ValueError("exploiter training ages must be positive and ordered")
        for name in ("exploiter_retire_share", "exploiter_bank_share"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.exploiter_bank_share > self.exploiter_retire_share:
            raise ValueError("exploiter_bank_share must not exceed exploiter_retire_share")
        validate_critic(self.critic, self.critic_hidden_dim, self.critic_depth)
        if self.critic == "residual_scalar" and self.value_loss_coefficient != 0:
            raise ValueError("residual scalar critic requires value_loss_coefficient 0")
        if self.advantage_scale not in ("warmup", "batch"):
            raise ValueError("unsupported advantage scale")
        if self.advantage_scale == "warmup" and self.critic_warmup_updates == 0:
            raise ValueError("warmup advantage scale requires critic warmup updates")
        if type(self.max_league_size) is not int or self.max_league_size < 5:
            # Eviction protects pi_ref and three milestones and must keep the new entry.
            raise ValueError("league must hold pi_ref, three milestones and one evictable entry")
        for name in (
            "pfsp_power",
            "opponent_weight_power",
            "value_loss_coefficient",
            "damage_reward",
            "ledge_penalty",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < self.stock_share_ema_alpha <= 1:
            raise ValueError("stock-share EMA alpha must be in (0, 1]")
        if not 0 <= self.pfsp_uniform <= 1:
            raise ValueError("PFSP uniform fraction must be in [0, 1]")
        for name in (
            "critic_epochs",
            "windows_per_step",
            "actor_microbatches",
            "decisions_per_window",
            "snapshot_interval",
            "checkpoint_interval",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 1 <= self.decisions_per_window <= 16:
            raise ValueError("at most 16 decisions can train per window")
        if self.windows_per_step % self.actor_microbatches:
            raise ValueError("actor microbatches must divide windows per step")
        for value in (self.warmup_steps, self.critic_warmup_updates, self.head_start_frames):
            if type(value) is not int or value < 0:
                raise ValueError("warmup lengths must be nonnegative integers")
        for name in (
            "actor_lr",
            "exploiter_actor_lr",
            "critic_lr",
            "gradient_clip",
            "lambda_spread_multiplier",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.clip_epsilon < 1:
            raise ValueError("invalid clip epsilon")
        if self.actor_optimizer not in ("muon", "adam"):
            raise ValueError("unsupported actor optimizer")


@dataclasses.dataclass(frozen=True, slots=True)
class HeadStart:
    offsets: tuple[int, ...]
    episode_ages: tuple[int, ...]
    match_frames: int
    seconds: float

    def metrics(self) -> dict[str, float]:
        return {
            "systems/head_start_seconds": self.seconds,
            "systems/head_start_match_fps": self.match_frames / self.seconds,
            **{
                f"coverage/head_start_age_{name}": float(value)
                for name, value in zip(
                    ("min", "p25", "median", "p75", "max"),
                    np.quantile(self.episode_ages, [0, 0.25, 0.5, 0.75, 1]),
                    strict=True,
                )
            },
        }


def make_actor_optimizer(policy: LoopPolicy, config: TrainConfig) -> torch.optim.Optimizer:
    parameters = policy.actor_parameters()
    if config.actor_optimizer == "adam":
        return torch.optim.AdamW(parameters, lr=config.actor_lr, weight_decay=0)
    allowed = {id(p) for p in parameters}
    buckets: dict[tuple[bool, int], list[torch.nn.Parameter]] = defaultdict(list)
    for name, parameter in policy.model.named_parameters():
        if id(parameter) not in allowed:
            continue
        muon = parameter.ndim == 2 and name.startswith(
            ("trunk.blocks.", "temporal.blocks.", "temporal.history_attention.", "temporal.token_projection.weight")
        )
        if name.startswith(("temporal.outputs.", "temporal.trunk_outputs.")) and name.endswith("up.weight"):
            muon = True
        splits = 3 if name.endswith(("attn.c_attn.weight", "qkv.weight")) else 1
        if name.endswith("key_value.weight"):
            splits = 2
        buckets[muon, splits if muon else 1].append(parameter)
    groups: list[dict[str, object]] = []
    for (muon, splits), values in buckets.items():
        group: dict[str, object] = {"params": values, "lr": config.actor_lr, "weight_decay": 0.0, "use_muon": muon}
        if muon:
            group.update(momentum=0.95, logical_splits=splits, muon_scale_clamp_min_one=False)
        else:
            group.update(betas=(0.9, 0.95), eps=1e-8)
        groups.append(group)
    return SingleDeviceMuonWithAuxAdam(groups)


@dataclasses.dataclass(frozen=True, slots=True)
class PreparedUpdate:
    rollout: Rollout
    decisions: DecisionBatch
    old: PolicyEvaluation
    reference: PolicyEvaluation | None
    values: Tensor
    kl: Tensor
    advantages: Tensor
    targets: Tensor
    selected: Tensor
    steps: tuple[Tensor, ...]
    metrics: dict[str, float]
    windows: ReplayBatch
    placement: WindowPlacement
    # Scales both PPO advantages and direct KL by opponent difficulty; self-play is one.
    opponent_weights: Tensor


@dataclasses.dataclass(frozen=True, slots=True)
class ActorStaging:
    advantage: Tensor
    weight: Tensor
    target: Tensor
    reference_rows: Tensor


@dataclasses.dataclass(frozen=True, slots=True)
class WindowPlacement:
    selected: Tensor  # [W,K]
    positions: Tensor  # [W,decisions_per_window]
    windows: Tensor  # [steps,windows_per_step], -1 padding


class PhaseMemory:
    """Measure the first update and first actor update, including nested phases."""

    def __init__(self, device: torch.device, windows_per_step: int) -> None:
        self.device = device
        self.windows_per_step = windows_per_step
        self.label = "first_update"
        self.active = False
        self.first_checked = False
        self.actor_checked = False
        self.peaks: dict[str, tuple[int, int]] = {}
        self.stack: list[str] = []
        self.output: Path | None = None

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        measure = self.active and self.device.type == "cuda"
        if measure:
            torch.cuda.synchronize(self.device)
            self.record()
            torch.cuda.reset_peak_memory_stats(self.device)
            self.stack.append(f"{self.label}_{name}")
        try:
            yield
        except torch.cuda.OutOfMemoryError as error:
            if measure:
                self.record()
                self.publish()
            raise torch.cuda.OutOfMemoryError(f"OOM in {name} at {self.windows_per_step} windows") from error
        finally:
            if measure:
                self.record()
                self.stack.pop()
                torch.cuda.reset_peak_memory_stats(self.device)
                self.publish()
        if measure and name == "actor":
            self.actor_checked = True

    def record(self) -> None:
        allocated = torch.cuda.max_memory_allocated(self.device)
        reserved = torch.cuda.max_memory_reserved(self.device)
        for name in self.stack:
            old = self.peaks.get(name, (0, 0))
            self.peaks[name] = (max(old[0], allocated), max(old[1], reserved))

    def publish(self) -> None:
        if self.output is not None:
            self.output.mkdir(parents=True, exist_ok=True)
            temporary = self.output / ".phase-memory.partial"
            temporary.write_text(json.dumps(self.metrics(), indent=2))
            temporary.replace(self.output / "phase-memory.json")

    def metrics(self) -> dict[str, float]:
        return {
            f"memory/{name}_peak_{kind}_bytes": float(value)
            for name, values in self.peaks.items()
            for kind, value in zip(("allocated", "reserved"), values, strict=True)
        }


def gradient_metrics(name: str, norms: Sequence[Tensor], cap: float) -> dict[str, float]:
    if not norms:
        return {}
    values = torch.stack(tuple(norms)).float()
    return {
        f"{name}/gradient_norm": float(values.mean()),
        f"{name}/gradient_norm_max": float(values.max()),
        f"{name}/gradient_cap_fraction": float((values > cap).float().mean()),
    }


class GradientNoise:
    """Estimate gradient noise from pre-clip gradients and trained counts.

    Weights change between samples, so this is a training diagnostic.
    """

    def __init__(self, parameters: tuple[torch.nn.Parameter, ...]) -> None:
        self.parameters = parameters
        self.total = tuple(torch.zeros_like(p) for p in parameters)
        self.squares = parameters[0].new_zeros(())
        self.windows = 0
        self.decisions = 0
        self.steps = 0

    @torch.no_grad()
    def add(self, windows: int, decisions: int) -> None:
        for parameter, total in zip(self.parameters, self.total, strict=True):
            if parameter.grad is not None:
                gradient = parameter.grad.detach()
                total.add_(gradient, alpha=decisions)
                self.squares.add_(gradient.float().square().sum(), alpha=decisions)
        self.windows += windows
        self.decisions += decisions
        self.steps += 1

    def metrics(self) -> dict[str, float]:
        result = {"actor/gradient_noise_valid": 0.0, "actor/gradient_noise_steps": float(self.steps)}
        if self.steps < 2:
            return result
        mean_square = torch.stack([t.float().square().sum() for t in self.total]).sum() / self.decisions**2
        noise = ((self.squares - self.decisions * mean_square) / (self.steps - 1)).clamp_min(0)
        signal = mean_square - noise / self.decisions
        result.update({"actor/gradient_noise_variance": float(noise), "actor/gradient_signal_squared": float(signal)})
        if float(signal) > 0:
            estimate = noise / signal * (self.windows / self.decisions)
            _check_finite("gradient noise scale", estimate)
            result.update({"actor/gradient_noise_scale_windows": float(estimate), "actor/gradient_noise_valid": 1.0})
        return result


@torch.no_grad()
def parameter_metrics(
    name: str, optimizer: torch.optim.Optimizer, before: tuple[Tensor, ...], policy: LoopPolicy, reference: LoopPolicy
) -> dict[str, float]:
    parameters = policy.actor_parameters() if name == "actor" else policy.critic_parameters()
    previous = dict(zip(map(id, parameters), before, strict=True))
    keys = {id(p): key for key, p in policy.model.named_parameters()}
    base = dict(reference.model.named_parameters())
    metrics = {}
    for index, group in enumerate(optimizer.param_groups):
        params = cast(list[torch.nn.Parameter], group["params"])
        weight = torch.stack([previous[id(p)].float().square().sum() for p in params]).sum().sqrt()
        delta = torch.stack([(p.float() - previous[id(p)]).square().sum() for p in params]).sum().sqrt()
        distance = torch.stack([(p.float() - base[keys[id(p)]]).square().sum() for p in params]).sum().sqrt()
        metrics[f"{name}/reference_distance_group{index}"] = float(distance)
        metrics[f"{name}/update_norm_group{index}"] = float(delta)
        if float(weight) > 0:
            metrics[f"{name}/update_to_weight_group{index}"] = float(delta / weight)
    return metrics


@torch.no_grad()
def action_statistics(
    model: SelfPlayTransformer, old: PolicyEvaluation, reference: PolicyEvaluation, executed: Tensor
) -> dict[str, float]:
    metrics = {}
    for factor, name in enumerate(FACTOR_ORDER):
        valid = executed[:, factor::4]
        if not bool(valid.any()):
            continue
        size = old.log_distributions[factor].shape[-1]
        semantics = model.codec.semantic_values(name, torch.arange(size, device=executed.device)).float()
        for label, evaluation in (("student", old), ("reference", reference)):
            log_p = evaluation.log_distributions[factor][valid]
            mean = torch.where(torch.isfinite(log_p), log_p.exp(), 0.0).mean(0)
            if name == "buttons":
                for index, value in enumerate(mean @ semantics):
                    metrics[f"action/{label}_button{index}_press_rate"] = float(value)
            elif name == "triggers":
                for index, value in enumerate(mean @ semantics):
                    metrics[f"action/{label}_trigger{index}_mean"] = float(value)
            else:
                magnitude = semantics.square().sum(-1).sqrt()
                bins = torch.bucketize(magnitude, magnitude.new_tensor((0.01, 0.25, 0.5, 0.75, 1.01)))
                histogram = mean.new_zeros(6).scatter_add_(0, bins, mean)
                for index, value in enumerate(histogram):
                    metrics[f"action/{label}_{name}_magnitude_bin{index}"] = float(value)
    return metrics


@torch.no_grad()
def frame_components(table: DenseRollout, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    meta = table.integers[ids]
    positions = meta[:, START] + meta[:, LENGTH] - 1
    lane = meta[:, LANE]
    at = (positions[:, None] + torch.arange(5, device=meta.device)).clamp_max(len(table.store.records) - 1)
    records = table.store.records[at, lane[:, None]]
    columns = records[:, :, : 4 * len(native.OBSERVATION_FIELDS)].contiguous().view(torch.int32)
    stock = torch.stack([columns[..., NATIVE_COLUMN_LAYOUT[f"p{s}_stock"][0]] for s in (1, 2)], -1)
    percent = torch.stack([columns[..., NATIVE_COLUMN_LAYOUT[f"p{s}_percent"][0]] for s in (1, 2)], -1).view(
        torch.float32
    )
    present = (stock[:, 1:] != torch.iinfo(torch.int32).max) & (stock[:, :-1] != torch.iinfo(torch.int32).max)
    losses = ((stock[:, 1:] < stock[:, :-1]) & present).float()
    increase = percent[:, 1:] - percent[:, :-1]
    damage = torch.where((increase > 0) & torch.isfinite(increase), increase, 0)
    wins = losses * (stock[:, 1:] == 0)
    return losses, damage, wins


@torch.no_grad()
def training_frame_rewards(table: DenseRollout, ids: Tensor, damage_weight: float) -> Tensor:
    """Check the adapter's stock-only reward before adding experiment shaping."""
    losses, damage, wins = frame_components(table, ids)
    side = table.integers[ids, SIDE, None, None].expand(-1, 4, 1)
    stock = 120 * losses + 50 * wins
    expected = stock.gather(-1, 1 - side).squeeze(-1) - stock.gather(-1, side).squeeze(-1)
    valid = torch.arange(4, device=ids.device)[None] < table.duration[ids, None]
    stored = table.rewards[ids]
    if bool((valid & (stored != expected)).any()):
        raise ValueError("stored stock reward disagrees with stock columns and student side")
    net_damage = damage.gather(-1, 1 - side).squeeze(-1) - damage.gather(-1, side).squeeze(-1)
    reward = stored + damage_weight * net_damage
    if table.ledge_cost is not None:
        meta = table.integers[ids]
        at = meta[:, START, None] + meta[:, LENGTH, None] + torch.arange(4, device=ids.device)
        costs = table.ledge_cost[at.clamp_max(len(table.ledge_cost) - 1), meta[:, LANE, None]]
        reward += (costs.gather(-1, 1 - side) - costs.gather(-1, side)).squeeze(-1)
    return torch.where(valid, reward, 0)


@torch.no_grad()
def action_state_histogram(table: DenseRollout, ids: Tensor, slot: int = 0) -> Tensor:
    """Count post-step states once per frame on the student's side of a slot."""
    ids = ids[(table.owner[ids] < 0) & (table.opponent_anchor[ids] == slot)]
    meta = table.integers[ids]
    frames = torch.arange(4, device=ids.device)[None]
    valid = frames < table.duration[ids, None]
    positions = meta[:, START, None] + meta[:, LENGTH, None] + frames
    positions = positions.clamp_max(len(table.store.records) - 1)
    records = table.store.records[positions, meta[:, LANE, None]]
    columns = records[..., : 4 * len(native.OBSERVATION_FIELDS)].contiguous().view(torch.int32)
    states = torch.stack([columns[..., NATIVE_COLUMN_LAYOUT[f"p{s}_action"][0]] for s in (1, 2)], -1)
    side = meta[:, SIDE, None, None].expand(-1, 4, 1)
    actions = states.gather(-1, side).squeeze(-1)[valid].long()
    if bool(((actions < 0) | (actions >= ACTION_STATE_COUNT)).any()):
        raise ValueError("unsupported native action state in collapse histogram")
    return torch.bincount(actions, minlength=ACTION_STATE_COUNT)


@torch.no_grad()
def collapse_statistics(histogram: Tensor, baseline: Tensor) -> dict[str, float]:
    total, baseline_total = int(histogram.sum()), int(baseline.sum())
    fraction = float(histogram[list(SMASH_ACTION_STATES)].sum()) / total if total else math.nan
    baseline_fraction = (
        float(baseline[list(SMASH_ACTION_STATES)].sum()) / baseline_total if baseline_total else math.nan
    )
    divergence = math.nan
    if total and baseline_total:
        p = histogram.double() / total
        q = baseline.double() / baseline_total
        middle = (p + q) / 2
        divergence = float(
            (p[p > 0] * (p[p > 0] / middle[p > 0]).log()).sum() / 2
            + (q[q > 0] * (q[q > 0] / middle[q > 0]).log()).sum() / 2
        )
    ratio = math.nan
    if total and baseline_total:
        ratio = fraction / baseline_fraction if baseline_fraction else (math.inf if fraction else math.nan)
    return {
        "collapse/smash_fraction": fraction,
        "collapse/smash_ratio": ratio,
        "collapse/action_js": divergence,
        "collapse/baseline_frames": float(baseline_total),
        "collapse/baseline_smash_fraction": baseline_fraction,
        "collapse/frames": float(total),
    }


@torch.no_grad()
def reward_component_metrics(rollout: Rollout, *, damage_weight: float = 1.0) -> dict[str, float]:
    table = rollout.table
    meta = table.integers[rollout.ids]
    side = meta[:, SIDE]
    valid = torch.arange(4, device=meta.device)[None] < table.duration[rollout.ids, None]
    losses, damage, wins = frame_components(table, rollout.ids)
    result = {}
    rows = torch.arange(len(meta), device=meta.device)[:, None]
    for name, value, scale in (("damage", damage, damage_weight), ("stock", losses, 120.0), ("win", wins, 50.0)):
        positive = value[rows, torch.arange(4, device=meta.device), 1 - side[:, None]] * scale
        negative = -value[rows, torch.arange(4, device=meta.device), side[:, None]] * scale
        net = positive + negative
        result[f"return/{name}_positive"] = float(torch.where(valid, positive, 0).sum() / len(meta))
        result[f"return/{name}_negative"] = float(torch.where(valid, negative, 0).sum() / len(meta))
        result[f"return/{name}_reward"] = float(torch.where(valid, net, 0).sum() / len(meta))
    return result


def place_windows(
    batch: ReplayBatch,
    rng: CounterRng,
    update: int,
    count: int,
    windows_per_step: int,
    *,
    separate_matches: bool = True,
) -> WindowPlacement:
    if not 1 <= count <= batch.rows.shape[1] or windows_per_step < 1:
        raise ValueError("invalid decision/window selection shape")
    eligible = batch.slots.valid_WK & batch.slots.executed_WKF.any(-1)
    meta = batch.metadata
    draws = rng.tensor_uniform(1, meta[..., STREAM], meta[..., EPISODE], meta[..., CLOCK])
    positions = torch.argsort(torch.where(eligible, draws, torch.inf), stable=True)[:, :count]
    selected = torch.zeros_like(eligible)
    selected.scatter_(1, positions, eligible.gather(1, positions))
    live = selected.any(-1)
    total = int(live.sum())
    if not total and sync.world_size() == 1:
        return WindowPlacement(
            selected, positions, torch.empty(0, windows_per_step, dtype=torch.long, device=meta.device)
        )
    matches, inverse = torch.unique(meta[:, 0, MATCH], return_inverse=True)
    sizes = torch.zeros(len(matches), dtype=torch.long, device=meta.device)
    sizes.scatter_add_(0, inverse, live.long())
    steps = math.ceil(total / windows_per_step)
    if separate_matches:
        steps = max(int(sizes.max()), steps)
    steps = sync.step_count(steps, meta.device)
    match_order = torch.argsort(
        rng.tensor_uniform(2, matches, torch.zeros_like(matches), torch.full_like(matches, update)), stable=True
    )
    rank = torch.empty_like(match_order)
    rank[match_order] = torch.arange(len(matches), device=meta.device)
    # Randomize window order within each match before grouping by match rank so
    # even step counts never stratify port or block across sequential optimizer steps.
    within_draws = rng.tensor_uniform(
        4, meta[:, 0, STREAM], meta[:, 0, BLOCK], torch.full_like(meta[:, 0, MATCH], update)
    )
    within_order = torch.argsort(within_draws, stable=True)
    ordered = within_order[torch.argsort(rank[inverse[within_order]], stable=True)]
    ordered = ordered[live[ordered]]
    index = torch.arange(total, device=meta.device)
    placed = torch.full((steps, windows_per_step), -1, dtype=torch.long, device=meta.device)
    placed[index % steps, index // steps] = ordered
    return WindowPlacement(selected, positions, placed)


def _factor_entropy(log_distribution: Tensor) -> Tensor:
    legal = torch.isfinite(log_distribution)
    safe = torch.where(legal, log_distribution, 0.0)
    probs = torch.where(legal, safe.exp(), 0.0)
    return -(probs * safe).sum(-1)


class Trainer:
    def __init__(self, engine: RolloutEngine, config: TrainConfig) -> None:
        if torch.are_deterministic_algorithms_enabled() != config.deterministic:
            raise ValueError("trainer determinism differs from the configured execution mode")
        if engine.lane_layout != config.lane_layout:
            raise ValueError("trainer and rollout lane layouts must agree")
        if engine.sampler.rng.seed != config.seed:
            raise ValueError("trainer and counter RNG seeds must agree")
        if sync.world_size() > 1 and config.league_selection != "latest":
            raise ValueError("distributed PPO supports the latest-snapshot league only")
        self.memory = PhaseMemory(engine.policy.device, config.windows_per_step)
        self.engine = engine
        self.policy = engine.policy
        self.reference = engine.anchors[0]
        self.config = config
        self.ledge_history = (
            [ledge.history(len(group), self.policy.device) for group in engine.group_matches]
            if config.ledge_penalty
            else []
        )
        actor_ids = {id(p) for p in self.policy.actor_parameters()}
        critic_ids = {id(p) for p in self.policy.critic_parameters()}
        if not actor_ids or not critic_ids or actor_ids & critic_ids:
            raise ValueError("actor and critic parameter sets must be nonempty and disjoint")
        self.actor_optimizer = make_actor_optimizer(self.policy, config)
        self.critic_optimizer = torch.optim.AdamW(self.policy.critic_parameters(), lr=config.critic_lr, weight_decay=0)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.actor_optimizer, lambda step: min(1.0, (step + 1) / max(1, config.warmup_steps))
        )
        self.student = Learner(
            self.policy,
            self.actor_optimizer,
            self.critic_optimizer,
            self.scheduler,
            config.critic_warmup_updates > 0,
        )
        self.update = 0
        self.warmup_action_histogram = torch.zeros(ACTION_STATE_COUNT, dtype=torch.int64, device=self.policy.device)
        self.warmup_slot_histograms = torch.zeros(4, ACTION_STATE_COUNT, dtype=torch.int64, device=self.policy.device)
        if set(engine.anchors) != {0}:
            raise ValueError("fresh trainer requires only pi_ref")
        self.snapshot_slots = tuple(self.reference.frozen_copy() for _ in range(3))
        engine.anchors.update(enumerate(self.snapshot_slots, start=1))
        self.exploiters: tuple[Learner, ...] = ()
        self.actor_staging: ActorStaging | None = None
        self.student_weight_backup: dict[str, Tensor] = {}
        if config.league_selection == "exploiters":
            if any(slot not in engine.lane_roles.values() for slot in (1, 2)):
                raise ValueError("exploiters require lanes for both learner slots")
            engine.learner_slots = (1, 2)
            learners = []
            trainable = {name for name, parameter in self.policy.model.named_parameters() if parameter.requires_grad}
            exploiter_config = dataclasses.replace(config, actor_lr=config.exploiter_actor_lr)
            for slot in engine.learner_slots:
                policy = engine.anchors[slot]
                for name, parameter in policy.model.named_parameters():
                    parameter.requires_grad_(name in trainable)
                actor = make_actor_optimizer(policy, exploiter_config)
                critic = torch.optim.AdamW(policy.critic_parameters(), lr=config.critic_lr, weight_decay=0)
                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    actor, lambda step: min(1.0, (step + 1) / max(1, config.exploiter_warmup_steps))
                )
                learners.append(
                    Learner(policy, actor, critic, scheduler, config.exploiter_critic_warmup > 0, owner=slot)
                )
            self.exploiters = tuple(learners)
        # Entry 0 is pi_ref. Slot 0 always holds it.
        self.league = [league_entry(0, 0, self.reference.model.state_dict())]
        self.league_stock_shares = {0: 0.5}
        self.slot_entries = {0: 0, 1: 0, 2: 0, 3: 0}
        self.compilation_counter: CompilationStartCounter | None = None
        self.startup_seconds = 0.0
        self.updating = False
        self.episode_metrics: dict[tuple[int, int], tuple[float, float, float, float]] = {}
        self.partial_episodes: set[tuple[int, int]] = set()
        self.anchor_win_history: list[dict[int, tuple[int, int]]] = []

    @property
    def warming(self) -> bool:
        return self.student.warming

    @warming.setter
    def warming(self, value: bool) -> None:
        self.student.warming = value

    @property
    def actor_steps(self) -> int:
        return self.student.actor_steps

    @actor_steps.setter
    def actor_steps(self, value: int) -> None:
        self.student.actor_steps = value

    @property
    def warmup_moments(self) -> dict[DelayReplan, tuple[int, float, float]]:
        return self.student.warmup_moments

    @warmup_moments.setter
    def warmup_moments(self, value: dict[DelayReplan, tuple[int, float, float]]) -> None:
        self.student.warmup_moments = value

    def _active_exploiter(self, slot: int) -> Learner | None:
        if slot in self.engine.learner_slots:
            learner = self.exploiters[slot - 1]
            if learner.started:
                return learner
        return None

    @property
    def slot_updates(self) -> dict[int, int]:
        updates = {entry.entry_id: entry.update for entry in self.league}
        return {
            slot: (self.update if self._active_exploiter(slot) is not None else updates[self.slot_entries[slot]])
            for slot in (1, 2, 3)
        }

    def warmup_advantage_sigma(self, learner: Learner | None = None) -> float:
        """Pool critic-warmup advantages, which carry no KL cost, over timing configurations."""
        learner = self.student if learner is None else learner
        count = sum(value[0] for value in learner.warmup_moments.values())
        if count < 2:
            raise ValueError("warmup advantage scale needs calibrated warmup moments")
        mean = sum(value[1] for value in learner.warmup_moments.values()) / count
        variance = sum(value[2] for value in learner.warmup_moments.values()) / count - mean**2
        sigma = math.sqrt(max(0.0, variance))
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("warmup advantage spread must be finite and positive")
        return sigma

    def slot_stock_share(self, slot: int) -> float:
        learner = self._active_exploiter(slot)
        if learner is not None:
            return 1 - learner.stock_share
        return self.league_stock_shares[self.slot_entries[slot]]

    def opponent_weights(self) -> Tensor:
        """Return advantage and KL weights for anchor slots 0..3 from the student's stock-share EMA."""
        shares = torch.tensor([self.slot_stock_share(slot) for slot in range(4)], dtype=torch.float64)
        return (2 * (1 - shares)).pow(self.config.opponent_weight_power).clamp(0.25, 1.75)

    @torch.no_grad()
    def record_league_results(self, rollout: Rollout) -> None:
        """Update stock-share EMAs, which set the next PFSP draws and opponent weights."""
        table, ids = rollout.table, rollout.ids
        ids = ids[table.opponent_anchor[ids] >= 0]
        side = table.integers[ids, SIDE]
        frames = torch.arange(4, device=ids.device)[None]
        valid = frames < table.duration[ids, None]
        losses, _, _ = frame_components(table, ids)
        rows = torch.arange(len(ids), device=ids.device)[:, None]
        stocks = torch.stack(
            [
                torch.where(valid, losses[rows, frames, player], 0).sum(1)
                for player in (1 - side[:, None], side[:, None])
            ],
            -1,
        )
        by_slot = torch.zeros(4, 2, dtype=torch.float64, device=ids.device)
        by_slot.index_add_(0, table.opponent_anchor[ids], stocks.double())
        sync.global_sum(by_slot)
        by_entry: dict[int, tuple[float, float]] = {}
        for slot, (taken, lost) in enumerate(by_slot.tolist()):
            learner = self._active_exploiter(slot)
            if learner is not None:
                if taken + lost:
                    learner.stock_share += self.config.stock_share_ema_alpha * (
                        lost / (taken + lost) - learner.stock_share
                    )
                continue
            previous = by_entry.get(self.slot_entries[slot], (0.0, 0.0))
            by_entry[self.slot_entries[slot]] = (previous[0] + taken, previous[1] + lost)
        for entry, (taken, lost) in by_entry.items():
            if taken + lost:
                share = self.league_stock_shares[entry]
                self.league_stock_shares[entry] = share + self.config.stock_share_ema_alpha * (
                    taken / (taken + lost) - share
                )

    def training_policy(self, learner: Learner) -> contextlib.AbstractContextManager[LoopPolicy]:
        """Reuse fixed-address student graphs without changing either learner's weights."""
        if learner is self.student or self.policy.device.type != "cuda":
            return contextlib.nullcontext(learner.policy)
        return self.student_training_weights(learner)

    @contextlib.contextmanager
    def student_training_weights(self, learner: Learner) -> Iterator[LoopPolicy]:
        state = self.policy.model.state_dict()
        if not self.student_weight_backup:
            self.student_weight_backup = {name: torch.empty_like(value) for name, value in state.items()}
        saved = self.student_weight_backup
        for name, value in state.items():
            saved[name].copy_(value)
        try:
            self.policy.model.load_state_dict(learner.policy.model.state_dict(), strict=True)
            yield self.policy
        finally:
            self.policy.model.load_state_dict(saved, strict=True)

    def learner_values(self, learner: Learner, batch: ReplayBatch) -> Tensor:
        with self.training_policy(learner) as policy:
            values = policy.evaluate_values(batch)
            return values if policy is learner.policy else values.clone()

    def learner_actor_step(
        self, learner: Learner, batch: ReplayBatch, targets: ActorTargets
    ) -> tuple[ActorLoss, ReplayOutput]:
        with self.training_policy(learner) as policy:
            result = policy.actor_step(batch, targets, clip_epsilon=self.config.clip_epsilon)
            if policy is not learner.policy:
                for target, source in zip(learner.policy.actor_parameters(), policy.actor_parameters(), strict=True):
                    if source.grad is None:
                        raise ValueError("captured actor parameter is missing its gradient")
                    target.grad = source.grad
            return result

    def bank_policy(self, policy: LoopPolicy, student_share: float) -> LeagueEntry:
        entry = league_entry(self.league[-1].entry_id + 1, self.update, policy.model.state_dict())
        self.league.append(entry)
        self.league_stock_shares[entry.entry_id] = student_share
        if len(self.league) > self.config.max_league_size:
            self.league = evict_weakest_entry(
                self.league,
                self.league_stock_shares,
                protected={self.slot_entries[3]},
            )
        return entry

    def reset_exploiter(self, learner: Learner) -> None:
        learner.policy.model.load_state_dict(self.league[0].weights, strict=True)
        learner.policy.model.zero_grad(set_to_none=True)
        learner.actor_optimizer.state.clear()
        learner.critic_optimizer.state.clear()
        for group in learner.actor_optimizer.param_groups:
            group["lr"] = group["initial_lr"] = self.config.exploiter_actor_lr
        learner.scheduler = torch.optim.lr_scheduler.LambdaLR(
            learner.actor_optimizer,
            lambda step: min(1.0, (step + 1) / max(1, self.config.exploiter_warmup_steps)),
        )
        learner.warming = self.config.exploiter_critic_warmup > 0
        learner.warmup_moments.clear()
        learner.actor_steps = 0
        learner.age = 0
        learner.training_updates = 0
        learner.stock_share = 0.5
        for row in self.anchor_win_history:
            row.pop(learner.owner, None)

    def finish_exploiters(self) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for learner in self.exploiters:
            prefix = f"exploiter/{learner.owner}"
            retire = (
                learner.started
                and learner.training_updates >= self.config.exploiter_min_updates
                and (
                    learner.stock_share >= self.config.exploiter_retire_share
                    or learner.training_updates >= self.config.exploiter_max_updates
                )
            )
            bank = retire and learner.stock_share >= self.config.exploiter_bank_share
            metrics.update(
                {
                    f"{prefix}/started": float(learner.started),
                    f"{prefix}/warming": float(learner.warming),
                    f"{prefix}/stock_share_ema": learner.stock_share,
                    f"{prefix}/age": float(learner.age),
                    f"{prefix}/training_updates": float(learner.training_updates),
                    f"{prefix}/actor_steps": float(learner.actor_steps),
                    f"{prefix}/retire": float(retire),
                    f"{prefix}/bank": float(bank),
                }
            )
            if retire:
                if bank:
                    self.bank_policy(learner.policy, 1 - learner.stock_share)
                    learner.banks += 1
                learner.retires += 1
                self.reset_exploiter(learner)
            metrics[f"{prefix}/retires"] = float(learner.retires)
            metrics[f"{prefix}/banks"] = float(learner.banks)
        return metrics

    def rotate_league(self) -> tuple[int, ...]:
        """Bank the student and replace slots by PFSP or oldest-slot promotion."""
        if self.exploiters:
            self.bank_policy(self.policy, 0.5)
            ids = [row.entry_id for row in self.league]
            mixed = pfsp_probabilities(
                ids, self.league_stock_shares, power=self.config.pfsp_power, uniform=self.config.pfsp_uniform
            )
            entry = self.league[self.engine.sampler.rng.choice(mixed, "league", self.update, 0, 0)]
            changed = self.slot_entries[3] != entry.entry_id
            self.engine.anchors[3].model.load_state_dict(entry.weights, strict=True)
            self.slot_entries[3] = entry.entry_id
            if changed:
                for row in self.anchor_win_history:
                    row.pop(3, None)
            return (3,) if changed else ()
        entry = league_entry(self.league[-1].entry_id + 1, self.update, self.policy.model.state_dict())
        self.league.append(entry)
        self.league_stock_shares[entry.entry_id] = 0.5
        promoted = min(self.slot_updates, key=lambda slot: (self.slot_updates[slot], slot))
        if len(self.league) > self.config.max_league_size:
            if self.config.league_selection == "latest":
                retained = {value for slot, value in self.slot_entries.items() if slot != promoted}
                candidates = [row.entry_id for row in self.league[1:-1] if row.entry_id not in retained]
                evicted = min(candidates)
                self.league = [row for row in self.league if row.entry_id != evicted]
                del self.league_stock_shares[evicted]
            else:
                self.league = evict_weakest_entry(self.league, self.league_stock_shares, protected=set())
        if self.config.league_selection == "latest":
            for match, number in self.engine.truncate_slot(promoted):
                for side in (0, 1):
                    self.episode_metrics.pop((2 * match + side, number), None)
                    self.partial_episodes.discard((2 * match + side, number))
            self.engine.anchors[promoted].model.load_state_dict(entry.weights, strict=True)
            self.slot_entries[promoted] = entry.entry_id
            for row in self.anchor_win_history:
                row.pop(promoted, None)
            return (promoted,)
        others = [row.entry_id for row in self.league if row is not entry]
        targets = [entry.entry_id]
        pool = list(others)
        for draw in range(2):
            if not pool:
                pool = list(others)
            mixed = pfsp_probabilities(
                pool, self.league_stock_shares, power=self.config.pfsp_power, uniform=self.config.pfsp_uniform
            )
            targets.append(pool.pop(self.engine.sampler.rng.choice(mixed, "league", self.update, draw, 0)))
        changed = []
        updates = {row.entry_id: row.update for row in self.league}
        for slot in sorted((1, 2, 3), key=lambda slot: (updates.get(self.slot_entries[slot], -1), slot), reverse=True):
            if self.slot_entries[slot] in targets:
                targets.remove(self.slot_entries[slot])
            else:
                changed.append(slot)
        changed.sort()
        weights_by_id = {row.entry_id: row.weights for row in self.league}
        for slot, entry_id in zip(changed, targets, strict=True):
            self.engine.anchors[slot].model.load_state_dict(weights_by_id[entry_id], strict=True)
            self.slot_entries[slot] = entry_id
            for row in self.anchor_win_history:
                row.pop(slot, None)
        return tuple(changed)

    def league_metrics(self) -> dict[str, float]:
        weights = self.opponent_weights().tolist()
        metrics = {"league/size": float(len(self.league)), "league/newest_entry": float(self.league[-1].entry_id)}
        for slot in range(4):
            entry = -1 if self._active_exploiter(slot) is not None else self.slot_entries[slot]
            metrics[f"league/slot{slot}_entry"] = float(entry)
            metrics[f"league/slot{slot}_stock_share_ema"] = self.slot_stock_share(slot)
            metrics[f"league/slot{slot}_advantage_weight"] = weights[slot]
        return metrics

    @torch.no_grad()
    def capture_startup(self) -> None:
        if not isinstance(self.policy, TransformerPolicy) or self.policy.device.type != "cuda":
            return
        policies = (self.policy, *self.engine.anchors.values())
        if any(not isinstance(policy, TransformerPolicy) or policy.startup_finished for policy in policies):
            raise ValueError("startup capture requires unsealed transformer policies")
        started = time.perf_counter()
        engine = self.engine
        pool = CapturePool(self.policy.device)
        self.policy.training_pool = pool
        assert isinstance(self.reference, TransformerPolicy)
        self.reference.training_pool = pool
        tick_pools: dict[int, CapturePool] = {}
        for buffers in engine.buffers:
            for buffer in buffers:
                if buffer.stream is None:
                    raise ValueError("CUDA rollout buffers require a stream")
                if buffer.index not in tick_pools:
                    with torch.cuda.stream(buffer.stream):
                        tick_pools[buffer.index] = CapturePool(self.policy.device)
                elif buffer.stream != tick_pools[buffer.index].replay_stream:
                    raise ValueError("rollout groups must share each buffer's stream")
        for policy in policies:
            assert isinstance(policy, TransformerPolicy)
            policy.model.trunk.resolve_attention(policy.device.type)
            policy.tick_pools = tick_pools.copy()
        default_stream = torch.cuda.current_stream(self.policy.device)
        cursor = engine.cursor
        frames = engine.sampler.schedule.rollout_frames
        print(
            f"startup_capture_started groups={len(engine.groups)} matches_per_group={[len(ids) for ids in engine.group_matches]}",
            flush=True,
        )
        for group, matches in enumerate(engine.group_matches):
            engine.cursor = group
            previous = engine.stores[group]
            if previous is None:
                raise ValueError("startup capture requires an initialized pool")
            store = FrameStore(129 + frames + frames // 128 + 1, len(matches), self.policy.device)
            for target, source in (
                (store.records, previous.records),
                (store.actions, previous.actions),
                (store.rewards, previous.rewards),
                (store.flags, previous.flags),
            ):
                target[: len(source)].copy_(source)
            engine.stores[group] = store
            table = DenseRollout(frames // 2, store)
            table.allocate_evaluation(self.policy.model)
            engine.tables[group] = table
            engine.tick_layouts = engine.group_layouts[group]
            pending = torch.full((2 * len(matches),), -1, dtype=torch.long, device=self.policy.device)
            for offset in (0, 2, 4):
                clock = engine.clocks[group] + offset
                ids = engine._stage_tick(clock, self.update, table, pending)
                table.active[ids] = False
                for buffer in engine.buffers[group]:
                    stream = tick_pools[buffer.index].replay_stream
                    stream.wait_stream(default_stream)
                    with torch.cuda.stream(stream):
                        engine._sample_buffer(buffer, clock, table, ids)
                    default_stream.wait_stream(stream)
            for count in {2 * len(matches), min(32, 2 * len(matches))}:
                rows = torch.zeros(count, 1, dtype=torch.long, device=self.policy.device)
                batch = replay_batch(self.policy, table, rows, torch.zeros_like(rows, dtype=torch.bool))
                self.policy.evaluate_values(batch)
            chunk = self.config.windows_per_step // self.config.actor_microbatches
            slots = 32 if self.policy.four_frame_only else 64
            rows = torch.zeros(chunk, slots, dtype=torch.long, device=self.policy.device)
            batch = replay_batch(self.policy, table, rows, torch.zeros_like(rows, dtype=torch.bool))
            positions = torch.arange(self.config.decisions_per_window, device=self.policy.device)[None].expand(
                chunk, -1
            )
            order = torch.arange(chunk, device=self.policy.device)[None]
            part = batch.take(
                order.flatten(), positions, torch.ones(chunk, dtype=torch.bool, device=self.policy.device)
            )
            assert isinstance(self.reference, TransformerPolicy)
            output = self.reference.window_forward(part.inputs(), grad=False)
            shape = part.slots.valid_WK.shape
            zero = torch.zeros(shape, device=self.policy.device)
            targets = ActorTargets(
                output.log_probs_WKF.float(),
                zero,
                torch.zeros_like(zero, dtype=torch.bool),
                zero,
                (),
                zero.new_zeros(()),
                zero.new_ones(()),
                zero.new_ones(()),
                zero,
                zero.new_zeros(()),
                opponent_weights_WK=torch.ones(shape, device=self.policy.device),
                reference_log_distributions=output.log_distributions,
            )
            self.policy.actor_step(part, targets, clip_epsilon=self.config.clip_epsilon)
            self.reference.evaluate_reference(batch, positions, order)
            table.reset()
        for tick_pool in tick_pools.values():
            with torch.cuda.stream(tick_pool.replay_stream):
                tick_pool.capture_all()
        pool.capture_all()
        engine.cursor = cursor
        engine.tick_layouts = engine.group_layouts[cursor]
        torch.cuda.synchronize(self.policy.device)
        for policy in policies:
            assert isinstance(policy, TransformerPolicy)
            policy.startup_finished = True
        self.startup_seconds = time.perf_counter() - started
        if self.compilation_counter is not None:
            self.compilation_counter.starts = 0
        print(
            f"startup_capture seconds={self.startup_seconds:.3f} graphs={sum(p.capture_count for p in policies if isinstance(p, TransformerPolicy))}",
            flush=True,
        )

    @torch.no_grad()
    def head_start(self) -> HeadStart:
        if self.update or self.actor_steps or self.critic_optimizer.state or self.actor_optimizer.state:
            raise ValueError("head start must precede training")
        for name, value in self.policy.model.state_dict().items():
            if not torch.equal(value, self.reference.model.state_dict()[name]):
                raise ValueError("head start requires pi_ref weights")
        started = time.perf_counter()
        offsets = self.engine.stagger_starts(self.config.head_start_frames)
        frames = self.engine.sampler.schedule.rollout_frames
        end = math.ceil(self.config.head_start_frames / frames) * frames
        stepped = sum(offset % 2 for offset in offsets)
        while min(self.engine.clocks) < end:
            rollout = self.engine.collect(-1)
            stepped += rollout.frames
            del rollout
        ages = []
        for group, matches in enumerate(self.engine.group_matches):
            for lane, match in enumerate(matches):
                state = self.engine.matches[match]
                age = int(self.engine.observed_clocks[group][lane]) - state.episode_start
                ages.append(age)
                if age:
                    self.partial_episodes.update(
                        (2 * match + side, state.episode.number)
                        for side, player in enumerate(state.episode.players)
                        if player.anchor is None
                    )
        self.engine.results.clear()
        self.engine.staggering = False
        if self.policy.device.type == "cuda":
            torch.cuda.synchronize(self.policy.device)
        return HeadStart(offsets, tuple(ages), stepped, time.perf_counter() - started)

    @torch.no_grad()
    def anchor_metrics(self, rollout: Rollout) -> dict[str, float]:
        """Measure training exposure and stockout wins from the student side."""
        table, ids = rollout.table, rollout.ids
        ids = ids[table.opponent_anchor[ids] >= 0]
        opponents = table.opponent_anchor[ids]
        side = table.integers[ids, SIDE]
        frames = torch.arange(4, device=ids.device)[None]
        valid = frames < table.duration[ids, None]
        losses, damage, _ = frame_components(table, ids)
        rows = torch.arange(len(ids), device=ids.device)[:, None]
        net = torch.stack(
            [
                value[rows, frames, 1 - side[:, None]] - value[rows, frames, side[:, None]]
                for value in (losses, damage)
            ],
            -1,
        )
        totals = torch.where(valid[..., None], net, 0).sum(1)
        completed: dict[int, tuple[int, int]] = {}
        for result in rollout.results:
            if result.timeout:
                continue
            for side_index, player in enumerate(result.episode.players):
                if player.anchor is None:
                    continue
                if result.stocks is None:
                    raise ValueError("completed anchor match is missing stocks")
                won = result.stocks[1 - side_index] > result.stocks[side_index]
                wins, count = completed.get(player.anchor, (0, 0))
                completed[player.anchor] = (wins + int(won), count + 1)
        if sync.world_size() > 1:
            results = sync.global_sum(
                torch.tensor([completed.get(i, (0, 0)) for i in range(4)], device=ids.device)
            ).tolist()
            completed = {slot: (won, n) for slot, (won, n) in enumerate(results) if n}
        self.anchor_win_history.append(completed)
        self.anchor_win_history = self.anchor_win_history[-32:]
        anchors = sorted(
            set(self.engine.anchors) | set(completed) | {key for row in self.anchor_win_history for key in row}
        )
        exposure = sync.global_sum(
            torch.stack(
                [
                    torch.cat(
                        (totals[opponents == anchor].sum(0), table.duration[ids][opponents == anchor].sum()[None])
                    )
                    for anchor in anchors
                ]
            )
        ).tolist()
        metrics: dict[str, float] = {
            f"gameplay/anchor{slot}_weights_update": float(update) for slot, update in self.slot_updates.items()
        }
        for anchor, (stocks, damage_total, duration) in zip(anchors, exposure, strict=True):
            prefix = "gameplay/pi_ref" if anchor == 0 else f"gameplay/anchor{anchor}"
            if duration:
                metrics[f"{prefix}_net_stocks_per_min"] = stocks * 3600 / duration
                metrics[f"{prefix}_net_damage_per_min"] = damage_total * 3600 / duration
            wins, count = completed.get(anchor, (0, 0))
            metrics[f"{prefix}_count"] = float(count)
            if count:
                metrics[f"{prefix}_win_rate"] = wins / count
            recent_wins = sum(row.get(anchor, (0, 0))[0] for row in self.anchor_win_history)
            recent_count = sum(row.get(anchor, (0, 0))[1] for row in self.anchor_win_history)
            metrics[f"{prefix}_count_32_updates"] = float(recent_count)
            if recent_count:
                metrics[f"{prefix}_win_rate_32_updates"] = recent_wins / recent_count
        return metrics

    @torch.no_grad()
    def completed_metrics(self, rollout: Rollout, decisions: DecisionBatch, kl: Tensor) -> dict[str, float]:
        """Compare the initial value with full-episode discounted task return."""
        table, ids = rollout.table, rollout.ids
        meta, age = table.integers[ids], table.age[ids]
        pairs, inverse = torch.unique(meta[:, [STREAM, EPISODE]], dim=0, return_inverse=True)
        count = len(pairs)
        first = torch.full((count,), len(ids), device=ids.device, dtype=torch.long)
        first.scatter_reduce_(0, inverse, torch.arange(len(ids), device=ids.device), reduce="amin")
        frames = torch.arange(4, device=ids.device)
        rewards = training_frame_rewards(table, ids, self.config.damage_reward)
        discounted = (rewards * self.config.gamma ** (age[:, None] + frames)).sum(-1)
        costs = torch.where(decisions.executed_factors_JF, kl, 0).sum(-1) * table.coefficients[ids]
        totals = torch.zeros(count, 3, device=ids.device)
        totals.scatter_add_(
            0, inverse[:, None].expand(-1, 3), torch.stack((discounted, costs, costs * self.config.gamma**age), -1)
        )
        packed = torch.cat((totals, table.values[ids[first], None], age[first, None]), -1).cpu().tolist()
        for key, row in zip(pairs.cpu().tolist(), packed, strict=True):
            identity = (int(key[0]), int(key[1]))
            if identity in self.partial_episodes:
                continue
            previous = self.episode_metrics.get(identity)
            if previous is None and row[4] != 0:
                raise ValueError("episode metrics lost the episode's initial state")
            self.episode_metrics[identity] = (
                row[0] + (previous[0] if previous else 0),
                row[1] + (previous[1] if previous else 0),
                previous[2] if previous else row[3],
                row[2] + (previous[3] if previous else 0),
            )
        metrics: dict[str, float] = {}
        costs_done, values, returns, task_returns = [], [], [], []
        bins: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for result in rollout.results:
            for side, player in enumerate(result.episode.players):
                if player.anchor is not None:
                    continue
                identity = (2 * result.match + side, result.episode.number)
                if identity in self.partial_episodes:
                    self.partial_episodes.remove(identity)
                    continue
                discounted_return, cost, value, discounted_cost = self.episode_metrics.pop(identity)
                # Record per-student-side KL cost so self-play (2 student sides) and
                # anchor matches (1 student side) remain on the same scale.
                costs_done.append(cost)
                if result.timeout:
                    continue
                values.append(value)
                returns.append(discounted_return if self.config.actor_only_kl else discounted_return - discounted_cost)
                task_returns.append(discounted_return)
                if result.stocks is not None:
                    bins[percentile_bin(player.percentile)].append(
                        (result.returns[side], float(result.stocks[side] > result.stocks[1 - side]))
                    )
        metrics["critic/monte_carlo_episode_count"] = float(len(values))
        if values:
            v, target = torch.tensor(values, dtype=torch.float64), torch.tensor(returns, dtype=torch.float64)
            metrics["critic/monte_carlo_initial_value"] = float(v.mean())
            metrics["critic/monte_carlo_task_return"] = sum(task_returns) / len(task_returns)
            metrics["critic/monte_carlo_return"] = float(target.mean())
            metrics["critic/monte_carlo_rmse"] = float((v - target).square().mean().sqrt())
        if costs_done:
            metrics["return/completed_match_kl_cost"] = sum(costs_done) / len(costs_done)
        for index, rows in bins.items():
            metrics[f"return/completed_episode_u{index}"] = sum(row[0] for row in rows) / len(rows)
            metrics[f"gameplay/win_rate_u{index}"] = sum(row[1] for row in rows) / len(rows)
        return metrics

    @torch.no_grad()
    def collapse_metrics(self, rollout: Rollout) -> dict[str, float]:
        histogram = sync.global_sum(action_state_histogram(rollout.table, rollout.ids))
        slot_metrics: dict[str, float] = {}
        if self.exploiters:
            histograms = (
                histogram,
                *(action_state_histogram(rollout.table, rollout.ids, slot) for slot in range(1, 4)),
            )
            for slot, counts in enumerate(histograms):
                if self.warming:
                    self.warmup_slot_histograms[slot].add_(counts)
                else:
                    statistics = collapse_statistics(counts, self.warmup_slot_histograms[slot])
                    slot_metrics[f"collapse/slot{slot}_smash_ratio"] = statistics["collapse/smash_ratio"]
                    slot_metrics[f"collapse/slot{slot}_smash_fraction"] = statistics["collapse/smash_fraction"]
        if self.warming:
            self.warmup_action_histogram.add_(histogram)
            return {}
        return {**collapse_statistics(histogram, self.warmup_action_histogram), **slot_metrics}

    @torch.no_grad()
    def prepare(self, rollout: Rollout, learner: Learner | None = None) -> PreparedUpdate:
        learner = self.student if learner is None else learner
        policy = learner.policy
        table = rollout.table
        ids = rollout.ids[table.owner[rollout.ids] == learner.owner]
        if bool((~table.valid[ids]).any()):
            raise ValueError("decision transition rows must be valid")
        rollout = dataclasses.replace(rollout, ids=ids)
        started = time.perf_counter()
        device = policy.device
        decisions = decision_batch(table, ids)
        if table.evaluation is None:
            raise ValueError("rollout is missing its behavior evaluation")
        players = 2 * len(self.engine.group_matches[rollout.group])
        ticks = self.engine.sampler.schedule.rollout_frames // 2
        size = ticks * players
        rows = torch.arange(size, device=device).reshape(-1, 64, players).transpose(1, 2).reshape(-1, 64)
        learner_valid = table.valid & (table.owner == learner.owner)
        compact = window_indices(ids, players)
        if learner.owner >= 0:
            owned_windows = torch.nonzero(learner_valid[rows].any(-1)).flatten()
            rows = rows[owned_windows]
            compact = torch.searchsorted(owned_windows, compact // 64) * 64 + compact % 64
        if isinstance(policy, TransformerPolicy) and policy.four_frame_only:
            # Rollouts start on a 128-frame boundary. Only even tick indices
            # can be decisions, so the frozen reference needs half as many slots.
            if bool((compact % 2).any()):
                raise ValueError("four-frame rollout contains an off-cadence decision")
            rows = rows[:, ::2]
            compact = compact // 2
        windows = replay_batch(policy, table, rows, learner_valid[rows])
        placement = place_windows(
            windows,
            self.engine.sampler.rng,
            rollout.update,
            self.config.decisions_per_window,
            self.config.windows_per_step,
            separate_matches=learner.owner < 0,
        )
        old = _take_evaluation(table.evaluation, ids)
        with self.memory.phase("reference"):
            reference = (
                None
                if learner.warming
                else window_evaluation(
                    self.reference.evaluate_reference(
                        windows,
                        placement.positions,
                        placement.windows.reshape(-1, self.config.windows_per_step // self.config.actor_microbatches),
                    ),
                    old.actions,
                    compact,
                )
            )
        kl = (
            torch.zeros_like(old.log_probs)
            if reference is None
            else factor_kl(old, reference, decisions.executed_factors_JF)
        )
        frame_rewards = training_frame_rewards(table, ids, self.config.damage_reward)
        return_kl = torch.zeros_like(kl) if self.config.actor_only_kl else kl
        rewards = regularized_reward(decisions, frame_rewards, return_kl, gamma=self.config.gamma)
        values = table.values[ids]
        following = table.following[ids]
        terminal = table.terminal[ids]
        boundary = table.boundary[ids]
        linked = following.clamp_min(0)
        meta = table.integers[ids]
        next_meta = table.integers[linked]
        exists = torch.where(boundary, table.bootstrap[linked], table.valid[linked])
        invalid = (
            (following < 0)
            | ~exists
            | (table.owner[linked] != learner.owner)
            | (next_meta[:, STREAM] != meta[:, STREAM])
            | (next_meta[:, EPISODE] != meta[:, EPISODE])
            | (next_meta[:, CLOCK] != meta[:, CLOCK] + table.duration[ids])
        )
        if bool((~terminal & invalid).any()):
            raise ValueError("decision transition is missing its next state or crosses a stream, episode or clock")
        boundary_mask = boundary & ~terminal
        boundary_at = torch.nonzero(boundary_mask).flatten()
        all_values = table.values.clone()
        bootstrap_valid = torch.zeros_like(table.valid)
        bootstrap_valid[following[boundary_at]] = True
        for role in range(ticks // 64 + 1):
            boot_rows = torch.arange(size + role * players, size + (role + 1) * players, device=device)[:, None]
            valid = bootstrap_valid[boot_rows]
            if not bool(valid.any()):
                continue
            bootstrap_batch = replay_batch(policy, table, boot_rows, valid)
            all_values[boot_rows[:, 0]] = self.learner_values(learner, bootstrap_batch).flatten()
        next_values = torch.where(terminal, 0, all_values[following.clamp_min(0)])
        dense_rewards = torch.zeros_like(table.values)
        dense_next = torch.zeros_like(table.values)
        dense_rewards[ids] = rewards
        dense_next[ids] = next_values
        result = dense_advantages(
            dense_rewards[:size].reshape(ticks, players),
            table.values[:size].reshape(ticks, players),
            dense_next[:size].reshape(ticks, players),
            table.duration[:size].reshape(ticks, players),
            ~table.terminal[:size].reshape(ticks, players),
            ~table.boundary[:size].reshape(ticks, players),
            learner_valid[:size].reshape(ticks, players),
            gamma=self.config.gamma,
        )
        advantages = result.advantages.flatten()[ids]
        targets = result.value_targets.flatten()[ids]
        selected = placement.selected.flatten()[compact]
        steps = tuple(placement.windows.unbind(0))
        executed = decisions.executed_factors_JF
        opponents = table.opponent_anchor[ids]
        slot_weights = self.opponent_weights().to(device=device, dtype=advantages.dtype)
        opponent_weights = (
            torch.where(opponents >= 0, slot_weights[opponents.clamp_min(0)], 1)
            if learner.owner < 0
            else torch.ones_like(advantages)
        )
        metrics = self._prepare_metrics(
            rollout,
            learner,
            decisions,
            old,
            reference,
            values,
            kl,
            frame_rewards,
            advantages,
            targets,
            selected,
            executed,
            opponents,
            opponent_weights,
            all_values,
            bootstrap_valid,
            size,
            ticks,
            players,
            started,
        )
        prepared = PreparedUpdate(
            rollout,
            decisions,
            old,
            reference,
            values,
            kl,
            advantages,
            targets,
            selected,
            steps,
            metrics,
            windows,
            placement,
            opponent_weights,
        )
        if learner.owner < 0 and self.engine.match_tracer is not None:
            self.engine.match_tracer.prepare(prepared, rewards, frame_rewards)
        return prepared

    def _prepare_metrics(
        self,
        rollout: Rollout,
        learner: Learner,
        decisions: DecisionBatch,
        old: PolicyEvaluation,
        reference: PolicyEvaluation | None,
        values: Tensor,
        kl: Tensor,
        frame_rewards: Tensor,
        advantages: Tensor,
        targets: Tensor,
        selected: Tensor,
        executed: Tensor,
        opponents: Tensor,
        opponent_weights: Tensor,
        all_values: Tensor,
        bootstrap_valid: Tensor,
        size: int,
        ticks: int,
        players: int,
        started: float,
    ) -> dict[str, float]:
        table, ids = rollout.table, rollout.ids
        meta = table.integers[ids]
        policy = learner.policy
        device = policy.device
        metrics = {
            "policy/opponent_weight_mean": float(opponent_weights.mean()),
            "critic/explained_variance": explained_variance(values, targets),
            "policy/kl_per_frame": float(torch.where(executed, kl, 0).sum() / executed[:, ::4].sum().clamp_min(1)),
            "return/interval_reward": float(frame_rewards.sum(-1).mean()),
            "data/anchor_share": sum(
                player.anchor is not None for state in self.engine.matches.values() for player in state.episode.players
            )
            / len(self.engine.matches)
            / 2,
            "data/resets": float(rollout.resets),
            "data/timeouts": float(rollout.timeouts),
            "systems/rollout_seconds": rollout.elapsed,
            "systems/preparation_seconds": time.perf_counter() - started,
            "systems/simulator_fps": rollout.frames / rollout.elapsed,
            "systems/rollout_frames": float(rollout.frames),
            "systems/reset_idle_frames": float(rollout.idle_frames),
            "systems/reset_idle_fraction": rollout.idle_frames / (rollout.frames + rollout.idle_frames),
            "data/decisions": float(len(ids)),
            "data/trained_decisions": float(selected.sum()),
        }
        for label, mask in (("self_play", opponents < 0), ("anchor", opponents >= 0)):
            if learner.owner >= 0 and not bool(mask.any()):
                continue
            metrics[f"critic/explained_variance_{label}"] = (
                explained_variance(values[mask], targets[mask]) if bool(mask.any()) else math.nan
            )
        if learner.owner < 0:
            metrics.update(self.collapse_metrics(rollout))
        log_min = math.log(self.engine.sampler.config.lambda_min)
        log_max = math.log(self.engine.sampler.lambda_max)
        log_values = decisions.kl_coefficient_J.log()
        bins = ((log_values - log_min) / max(log_max - log_min, 1e-12) * 4).long().clamp(0, 3)
        for index in range(4):
            mask = bins == index
            if bool(mask.any()):
                metrics[f"return/interval_reward_lambda{index}"] = float(frame_rewards[mask].sum(-1).mean())
                metrics[f"policy/kl_per_frame_lambda{index}"] = float(
                    torch.where(executed[mask], kl[mask], 0).sum() / executed[mask, ::4].sum().clamp_min(1)
                )
        for position in range(4):
            mask = (decisions.decision_frame_J % 128) // 32 == position
            if bool(mask.any()):
                metrics[f"critic/explained_variance_position{position}"] = explained_variance(
                    values[mask], targets[mask]
                )
        for name, column in (("identity", IDENTITY), ("character", CHARACTER), ("stage", STAGE)):
            keys, counts = torch.unique(meta[:, column], return_counts=True)
            for key, count in zip(keys.cpu().tolist(), counts.cpu().tolist(), strict=True):
                metrics[f"data/{name}_{key}"] = float(count)
        final_rows = torch.arange(size + ticks // 64 * players, size + (ticks // 64 + 1) * players, device=device)[
            : min(32, players)
        ]
        final_valid = bootstrap_valid[final_rows]
        metrics["critic/bootstrap_context_count"] = float(final_valid.sum())
        if bool(final_valid.any()):
            shorter = replay_batch(policy, table, final_rows[:, None], final_valid[:, None])
            length = shorter.lengths.clamp_max(129)
            shift = shorter.lengths - length
            frame = torch.arange(256, device=device)[None]
            source = (shift[:, None] + frame).clamp_max(255)
            records_short = shorter.records.gather(1, source[..., None].expand(-1, -1, shorter.records.shape[-1]))
            applied_short = shorter.applied_actions.gather(1, source[..., None, None].expand(-1, -1, 2, ACTION_DIM))
            shorter = dataclasses.replace(
                shorter,
                records=records_short,
                applied_actions=applied_short,
                lengths=length,
                slots=dataclasses.replace(shorter.slots, positions_WK=length[:, None] - 1),
            )
            difference = (self.learner_values(learner, shorter).flatten() - all_values[final_rows]).abs()
            metrics["critic/bootstrap_context_gap"] = float(
                torch.where(final_valid, difference, 0).sum() / final_valid.sum()
            )
        for timing in self.engine.sampler.schedule.configurations:
            mask = (decisions.delay_J == timing.delay) & (decisions.replan_J == timing.replan)
            if not bool(mask.any()):
                continue
            suffix = f"d{timing.delay}_r{timing.replan}"
            metrics[f"policy/kl_per_frame_{suffix}"] = float(
                torch.where(executed[mask], kl[mask], 0).sum() / executed[mask, ::4].sum().clamp_min(1)
            )
            metrics[f"critic/advantage_mean_{suffix}"] = float(advantages[mask].mean())
            metrics[f"critic/advantage_std_{suffix}"] = float(advantages[mask].std(unbiased=False))
            metrics[f"critic/explained_variance_{suffix}"] = explained_variance(values[mask], targets[mask])
        executed_frames = executed[:, ::4]
        for factor, log_distribution in zip(FACTOR_ORDER, old.log_distributions, strict=True):
            if bool(executed_frames.any()):
                metrics[f"policy/entropy_{factor}"] = float(_factor_entropy(log_distribution)[executed_frames].mean())
        for index, factor in enumerate(FACTOR_ORDER):
            frames = executed[:, index::4]
            if bool(frames.any()):
                metrics[f"policy/kl_{factor}_per_frame"] = float(kl[:, index::4][frames].mean())
        if reference is not None and isinstance(policy, TransformerPolicy):
            metrics.update(action_statistics(policy.model, old, reference, executed))
        metrics.update(reward_component_metrics(rollout, damage_weight=self.config.damage_reward))
        ages = table.age[ids]
        age_bins = torch.bucketize(ages, ages.new_tensor((128, 512, 2048, 8192)))
        for index, value in enumerate(torch.bincount(age_bins, minlength=5).float() / len(ids)):
            metrics[f"data/episode_age_bin{index}"] = float(value)
        metrics["data/episode_age_mean_frames"] = float(ages.float().mean())
        u_bins = torch.bucketize(table.conditions[ids, 2], table.conditions.new_tensor((0.5, 0.75, 0.9, 0.97)))
        entropy = torch.stack([_factor_entropy(log_p) for log_p in old.log_distributions]).sum(0)
        for index in range(5):
            mask = u_bins == index
            frames = executed_frames & mask[:, None]
            if bool(mask.any()):
                metrics[f"return/interval_reward_u{index}"] = float(frame_rewards[mask].sum(-1).mean())
            if bool(frames.any()):
                metrics[f"policy/kl_per_frame_u{index}"] = float(
                    torch.where(executed & mask[:, None], kl, 0).sum() / frames.sum()
                )
                metrics[f"policy/entropy_u{index}"] = float(entropy[frames].mean())
        return metrics

    def fit(
        self, batch: PreparedUpdate, learner: Learner | None = None, *, critic_chunk_size: int = 16384
    ) -> dict[str, float]:
        if critic_chunk_size < 1:
            raise ValueError("critic chunk size must be positive")
        learner = self.student if learner is None else learner
        policy = learner.policy
        if bool((batch.rollout.table.owner[batch.rollout.ids] != learner.owner).any()):
            raise ValueError("fit batch belongs to another learner")
        if not learner.warming and batch.reference is None:
            raise ValueError("actor update requires a reference evaluation")
        cfg = self.config
        metrics = dict(batch.metrics)
        actor_before = () if learner.warming else tuple(p.detach().clone() for p in policy.actor_parameters())
        critic_before = tuple(p.detach().clone() for p in policy.critic_parameters())
        critic_norms: list[Tensor] = []
        started = time.perf_counter()
        with self.memory.phase("critic"):
            features = batch.old.features.detached()
            count = len(batch.values)
            selected = torch.ones(count, dtype=torch.bool, device=policy.device)
            reduction = DecisionReduction(sync.global_sum(selected.sum()))
            for _ in range(cfg.critic_epochs):
                learner.critic_optimizer.zero_grad(set_to_none=True)
                loss = torch.zeros((), device=policy.device)
                for start in range(0, count, critic_chunk_size):
                    rows = slice(start, start + critic_chunk_size)
                    chunk = CriticFeatures(*(getattr(features, name)[rows] for name in CRITIC_FEATURE_NAMES))
                    predictions = (
                        policy.values(chunk) if cfg.critic == "residual_scalar" else policy.value_logits(chunk)
                    )
                    part = critic_loss(
                        predictions, batch.targets[rows], selected[rows], reduction=reduction, critic=cfg.critic
                    )
                    _check_finite("critic loss", part)
                    part.backward()
                    loss = loss + part.detach()
                sync.sum_gradients(policy.critic_parameters())
                norm = torch.nn.utils.clip_grad_norm_(
                    policy.critic_parameters(), cfg.gradient_clip, error_if_nonfinite=True
                )
                critic_norms.append(norm.detach())
                learner.critic_optimizer.step()
            metrics["critic/loss"] = float(sync.global_sum(loss.detach()))
            metrics["systems/critic_seconds"] = time.perf_counter() - started
        metrics.update(gradient_metrics("critic", critic_norms, cfg.gradient_clip))
        metrics.update(parameter_metrics("critic", learner.critic_optimizer, critic_before, policy, self.reference))
        if learner.warming:
            metrics.update(self._warmup(batch, learner))
            return metrics
        metrics["policy/empty_update"] = float(not batch.steps)
        if not batch.steps:
            return metrics
        assert batch.reference is not None
        started = time.perf_counter()
        policy_losses: list[Tensor] = []
        kl_losses: list[Tensor] = []
        value_losses: list[Tensor] = []
        ratios: list[Tensor] = []
        old_log_ratios: list[Tensor] = []
        actor_norms: list[Tensor] = []
        noise = GradientNoise(policy.actor_parameters())
        table = batch.rollout.table
        if self.exploiters:
            if self.actor_staging is None:
                self.actor_staging = ActorStaging(
                    torch.empty_like(table.values),
                    torch.empty_like(table.values),
                    torch.empty_like(table.values),
                    torch.empty_like(table.owner),
                )
            staging = self.actor_staging
            if staging.advantage.shape != table.values.shape:
                raise ValueError("actor staging requires equal rollout table shapes across groups")
            dense_advantage = staging.advantage.zero_()
            dense_weight = staging.weight.fill_(1)
            dense_target = staging.target.zero_()
            dense_advantage[batch.rollout.ids] = batch.advantages
            dense_weight[batch.rollout.ids] = batch.opponent_weights
            dense_target[batch.rollout.ids] = batch.targets
        else:
            dense_advantage = torch.zeros_like(table.values)
            dense_advantage[batch.rollout.ids] = batch.advantages
            dense_weight = torch.ones_like(table.values)
            dense_weight[batch.rollout.ids] = batch.opponent_weights
            dense_target = torch.zeros_like(table.values)
            dense_target[batch.rollout.ids] = batch.targets
        value_coefficient = torch.tensor(cfg.value_loss_coefficient, dtype=torch.float32, device=policy.device)
        fixed_sigma = (
            torch.tensor(self.warmup_advantage_sigma(learner), dtype=torch.float32, device=policy.device)
            if cfg.advantage_scale == "warmup"
            else None
        )
        batch_sigmas: list[Tensor] = []
        reference_dense: tuple[Tensor, ...] = ()
        if self.actor_staging is not None:
            reference_rows = self.actor_staging.reference_rows.fill_(-1)
            reference_rows[batch.rollout.ids] = torch.arange(len(batch.rollout.ids), device=policy.device)
        else:
            reference_dense = tuple(
                value.new_zeros(len(table.values), *value.shape[1:]) for value in batch.reference.log_distributions
            )
            for target, value in zip(reference_dense, batch.reference.log_distributions, strict=True):
                target[batch.rollout.ids] = value
        total = tuple(torch.zeros_like(p) for p in policy.actor_parameters()) if cfg.actor_microbatches > 1 else ()
        with self.memory.phase("actor"):
            for step, window_ids in enumerate(batch.steps):
                live = window_ids >= 0
                windows = batch.windows.take(window_ids, batch.placement.positions, live)
                selected = (
                    batch.placement.selected[window_ids.clamp_min(0)].gather(
                        1, batch.placement.positions[window_ids.clamp_min(0)]
                    )
                    & live[:, None]
                )
                advantages = dense_advantage[windows.rows]
                statistics = advantage_statistics(
                    sync.global_sum(advantage_moments(advantages.flatten(), selected.flatten()))
                )
                batch_sigmas.append(statistics.sigma)
                weight = dense_weight[windows.rows]
                sigma = statistics.sigma.float() if fixed_sigma is None else fixed_sigma
                chunk = cfg.windows_per_step // cfg.actor_microbatches
                parts: list[tuple[ActorLoss, ReplayOutput]] = []
                if cfg.actor_microbatches > 1:
                    for gradient in total:
                        gradient.zero_()
                for start in range(0, cfg.windows_per_step, chunk):
                    ids = window_ids[start : start + chunk]
                    part = batch.windows.take(ids, batch.placement.positions, ids >= 0)
                    reference_log_distributions: tuple[Tensor, ...] = ()
                    if self.actor_staging is not None:
                        reference_rows_WK = self.actor_staging.reference_rows[part.rows]
                        reference_log_distributions = tuple(
                            torch.where(
                                (reference_rows_WK >= 0)[..., None, None], value[reference_rows_WK.clamp_min(0)], 0.0
                            )
                            for value in batch.reference.log_distributions
                        )
                    targets = ActorTargets(
                        table.behavior[part.rows],
                        advantages[start : start + chunk],
                        selected[start : start + chunk],
                        table.coefficients[part.rows],
                        (),
                        statistics.mean.float(),
                        sigma,
                        statistics.count.float(),
                        dense_target[part.rows],
                        value_coefficient,
                        opponent_weights_WK=weight[start : start + chunk],
                        reference_log_distributions=(
                            tuple(value[part.rows] for value in reference_dense)
                            if self.actor_staging is None
                            else reference_log_distributions
                        ),
                    )
                    parts.append(self.learner_actor_step(learner, part, targets))
                    if cfg.actor_microbatches > 1:
                        for gradient, parameter in zip(total, policy.actor_parameters(), strict=True):
                            if parameter.grad is not None:
                                gradient.add_(parameter.grad)
                if cfg.actor_microbatches > 1:
                    for gradient, parameter in zip(total, policy.actor_parameters(), strict=True):
                        if parameter.grad is None:
                            parameter.grad = gradient.clone()
                        else:
                            parameter.grad.copy_(gradient)
                result = ActorLoss(
                    *(
                        torch.stack([getattr(loss, f.name) for loss, _ in parts]).sum(0)
                        if getattr(parts[0][0], f.name).ndim == 0
                        else torch.cat([getattr(loss, f.name) for loss, _ in parts])
                        for f in dataclasses.fields(ActorLoss)
                    )
                )
                current = concatenate_replays([output for _, output in parts], 0)
                _check_finite(
                    "actor loss, KL and joint ratio",
                    torch.cat(
                        (
                            torch.stack((result.loss, result.policy_loss, result.kl_loss, result.value_loss)),
                            result.factor_kl_WKF.flatten(),
                            result.joint_ratio_WK[selected],
                        )
                    ),
                )
                if learner.owner < 0 and self.engine.match_tracer is not None:
                    self.engine.match_tracer.actor_step(windows.rows, selected, result.joint_ratio_WK, step)
                sync.sum_gradients(policy.actor_parameters())
                noise.add(int(sync.global_sum(live.sum())), int(statistics.count))
                norm = torch.nn.utils.clip_grad_norm_(
                    policy.actor_parameters(), cfg.gradient_clip, error_if_nonfinite=True
                )
                actor_norms.append(norm.detach())
                learner.actor_optimizer.step()
                learner.scheduler.step()
                learner.actor_steps += 1
                policy_losses.append(result.policy_loss.detach())
                kl_losses.append(result.kl_loss.detach())
                value_losses.append(result.value_loss.detach())
                ratio = result.joint_ratio_WK[selected].detach()
                if step == 0:
                    metrics["policy/pre_step_clip_fraction"] = float(
                        ((ratio - 1).abs() > cfg.clip_epsilon).float().mean()
                    )
                ratios.append(ratio)
                executed = current.factor_mask_WKF & selected[..., None]
                log_ratio = (
                    torch.where(executed, current.log_probs_WKF - table.behavior[windows.rows], 0)
                    .sum(-1)[selected]
                    .detach()
                )
                old_log_ratios.append(log_ratio)
                metrics[f"policy/old_log_ratio_step{step}"] = float(log_ratio.mean())
                assert table.evaluation is not None
                new = window_evaluation(
                    current,
                    table.actions[windows.rows].flatten(0, 1),
                    torch.arange(windows.rows.numel(), device=windows.rows.device),
                )
                previous = _take_evaluation(table.evaluation, windows.rows.flatten())
                mask = (current.factor_mask_WKF & selected[..., None]).flatten(0, 1)
                old_kl = factor_kl(new, previous, mask)
                metrics[f"policy/old_kl_step{step}"] = float(torch.where(mask, old_kl, 0).sum() / selected.sum())
        ratio = torch.cat(ratios)
        metrics.update(gradient_metrics("actor", actor_norms, cfg.gradient_clip))
        metrics.update(noise.metrics())
        metrics.update(parameter_metrics("actor", learner.actor_optimizer, actor_before, policy, self.reference))
        metrics.update(
            {
                "policy/loss": float(sync.global_sum(torch.stack(policy_losses).mean())),
                "policy/kl_loss": float(sync.global_sum(torch.stack(kl_losses).mean())),
                "policy/value_loss": float(sync.global_sum(torch.stack(value_losses).mean())),
                "policy/clip_fraction": float(((ratio - 1).abs() > cfg.clip_epsilon).float().mean()),
                "policy/ratio_p01": float(ratio.quantile(0.01)),
                "policy/ratio_p99": float(ratio.quantile(0.99)),
                "policy/old_log_ratio_p99": float(torch.cat(old_log_ratios).abs().quantile(0.99)),
                "policy/batch_advantage_sigma": float(torch.stack(batch_sigmas).mean()),
                "policy/advantage_sigma": float(
                    torch.stack(batch_sigmas).mean() if fixed_sigma is None else fixed_sigma
                ),
                "systems/actor_seconds": time.perf_counter() - started,
            }
        )
        return metrics

    def _warmup(self, batch: PreparedUpdate, learner: Learner) -> dict[str, float]:
        for timing in self.engine.sampler.schedule.configurations:
            mask = (batch.decisions.delay_J == timing.delay) & (batch.decisions.replan_J == timing.replan)
            values = batch.advantages[mask].double()
            previous = learner.warmup_moments.get(timing, (0, 0.0, 0.0))
            count, total, squares = sync.global_sum(
                torch.stack((values.new_tensor(len(values)), values.sum(), values.square().sum()))
            ).tolist()
            learner.warmup_moments[timing] = (previous[0] + int(count), previous[1] + total, previous[2] + squares)
        if learner.owner >= 0:
            learner.warming = learner.age + 1 < self.config.exploiter_critic_warmup
            return {}
        if self.update + 1 < self.config.critic_warmup_updates:
            return {}
        spreads = []
        for count, total, squares in learner.warmup_moments.values():
            if count < 2:
                raise ValueError("lambda calibration needs advantages for every timing configuration")
            spreads.append(math.sqrt(max(0.0, squares / count - (total / count) ** 2)))
        spread_maximum = self.config.lambda_spread_multiplier * max(spreads)
        sampler = self.engine.sampler
        if sampler.config.lambda_min != sampler.config.lambda_max:
            if not sampler.config.lambda_min < spread_maximum:
                raise ValueError("calibrated lambda_max is below the declared conditioner range")
            sampler.lambda_max = min(spread_maximum, sampler.config.lambda_max)
        self.warming = False
        return {
            "train/warmup_ended": 1.0,
            "train/warmup_advantage_sigma": self.warmup_advantage_sigma(),
            "train/lambda_spread_maximum": spread_maximum,
            "train/lambda_max_capped": float(sampler.lambda_max < spread_maximum),
        }

    def run_update(self) -> tuple[PreparedUpdate, dict[str, float]]:
        if self.updating:
            raise ValueError("previous update did not finish; restore an update-boundary checkpoint")
        self.updating = True
        started = time.perf_counter()
        was_warming = self.warming
        for learner in self.exploiters:
            if (
                not learner.started
                and self.update
                >= self.config.critic_warmup_updates + (learner.owner - 1) * self.config.exploiter_stagger
            ):
                learner.started = True
        native_shards = [
            shard for shard in self.engine.groups[self.engine.cursor] if isinstance(shard, NativeSimulatorShard)
        ]
        before = [
            (shard.step_seconds, shard.reset_seconds, shard.stepped_frames, shard.copied_bytes)
            for shard in native_shards
        ]
        if self.policy.device.type == "cuda":
            torch.cuda.synchronize(self.policy.device)
            torch.cuda.reset_peak_memory_stats(self.policy.device)
        self.memory.active = self.policy.device.type == "cuda" and (
            not self.memory.first_checked or not self.memory.actor_checked and not self.warming
        )
        self.memory.label = "first_warmup" if self.warming else "first_ppo"
        with self.memory.phase("rollout"):
            rollout = self.engine.collect(self.update)
        with self.memory.phase("preparation"):
            if self.config.ledge_penalty:
                table = rollout.table
                flags, self.ledge_history[rollout.group] = ledge.repeated_catches(
                    table.store, table.first_new, self.ledge_history[rollout.group]
                )
                table.ledge_cost = flags.float() * self.config.ledge_penalty
            batch = self.prepare(rollout)
        with self.memory.phase("optimization"):
            metrics = self.fit(batch)
        if rollout.table.ledge_cost is not None:
            cost = rollout.table.ledge_cost
            metrics["ledge/events"] = float(torch.count_nonzero(cost))
            metrics["ledge/gross_cost"] = float(cost.sum())
        # Keep student phase-memory measurements isolated from exploiter passes.
        memory_active = self.memory.active
        self.memory.active = False
        student_rollout = batch.rollout
        for learner in self.exploiters:
            if not learner.started:
                continue
            exploiter_warming = learner.warming
            fitted = self.fit_exploiter(rollout, learner)
            learner.age += 1
            learner.training_updates += int(not exploiter_warming)
            metrics.update({f"exploiter/{learner.owner}/{key}": value for key, value in fitted.items()})
        self.memory.active = memory_active
        self.actor_staging = None
        self.student_weight_backup.clear()
        if self.engine.match_tracer is not None:
            self.engine.match_tracer.flush()
        metrics.update(self.completed_metrics(student_rollout, batch.decisions, batch.kl))
        self.record_league_results(student_rollout)
        metrics.update(self.anchor_metrics(student_rollout))
        metrics.update(self.memory.metrics())
        self.memory.first_checked = True
        for index, (shard, previous) in enumerate(zip(native_shards, before, strict=True)):
            elapsed = shard.step_seconds - previous[0]
            metrics[f"systems/native_shard{index}_seconds"] = elapsed
            metrics[f"systems/native_shard{index}_fps"] = (shard.stepped_frames - previous[2]) / elapsed
            metrics[f"systems/native_shard{index}_reset_seconds"] = shard.reset_seconds - previous[1]
            metrics[f"systems/native_shard{index}_h2d_bytes"] = float(shard.copied_bytes - previous[3])
        if self.engine.sample_timings:
            torch.cuda.synchronize(self.policy.device)
            for label, start, end in self.engine.sample_timings:
                key = f"profile/{label}_stream_seconds"
                metrics[key] = metrics.get(key, 0.0) + start.elapsed_time(end) / 1000
            for field in ("input_event_wait", "worker_wait", "output_reuse_wait"):
                metrics[f"profile/{field}_seconds"] = sum(getattr(t, field) for t in self.engine.transfer_timings)
            for field in ("simulator", "packing", "input_wait", "other"):
                metrics[f"profile/{field}_mean_shard_seconds"] = sum(
                    getattr(t, field) for shard in native_shards for t in shard.timings
                ) / len(native_shards)
        self.update += 1
        metrics.update(self.finish_exploiters())
        metrics.update(
            global_step=float(self.update),
            **{
                "train/actor_steps": float(self.actor_steps),
                "train/warming": float(self.warming),
                "train/lambda_max": self.engine.sampler.lambda_max,
            },
        )
        # Rotate only after completed PPO updates, never on the final critic-warmup update.
        ppo_updates = self.update - self.config.critic_warmup_updates
        if (
            self.config.lane_layout != "reference_only"
            and not was_warming
            and ppo_updates > 0
            and ppo_updates % self.config.snapshot_interval == 0
        ):
            snapshot_started = time.perf_counter()
            rotated = self.rotate_league()
            if self.policy.device.type == "cuda":
                torch.cuda.synchronize(self.policy.device)
            metrics["systems/snapshot_seconds"] = time.perf_counter() - snapshot_started
            metrics["league/rotated_slots"] = float(len(rotated))
            print(
                f"snapshot update={self.update} entry={self.league[-1].entry_id} rotated={list(rotated)} "
                f"slots={[self.slot_entries[slot] for slot in (1, 2, 3)]} "
                f"seconds={metrics['systems/snapshot_seconds']:.3f}",
                flush=True,
            )
        metrics.update(self.league_metrics())
        if self.policy.device.type == "cuda":
            torch.cuda.synchronize(self.policy.device)
            metrics["systems/peak_allocated_bytes"] = float(
                max(
                    torch.cuda.max_memory_allocated(self.policy.device),
                    max(
                        (
                            value[0]
                            for key, value in self.memory.peaks.items()
                            if self.memory.active and key.startswith(self.memory.label)
                        ),
                        default=0,
                    ),
                )
            )
            metrics["systems/peak_reserved_bytes"] = float(
                max(
                    torch.cuda.max_memory_reserved(self.policy.device),
                    max(
                        (
                            value[1]
                            for key, value in self.memory.peaks.items()
                            if self.memory.active and key.startswith(self.memory.label)
                        ),
                        default=0,
                    ),
                )
            )
        metrics["systems/startup_capture_seconds"] = self.startup_seconds
        metrics["systems/post_startup_compiles"] = float(
            self.compilation_counter.snapshot() if self.compilation_counter is not None else 0
        )
        metrics["systems/post_startup_captures"] = float(
            sum(
                policy.post_startup_captures
                for policy in (self.policy, *self.engine.anchors.values())
                if isinstance(policy, TransformerPolicy)
            )
        )
        if sync.world_size() > 1:
            counts = sync.global_sum(
                torch.tensor(
                    [rollout.frames, metrics["data/decisions"], metrics["data/trained_decisions"]],
                    dtype=torch.long,
                    device=self.policy.device,
                )
            ).tolist()
            (
                metrics["systems/global_frames"],
                metrics["systems/global_decisions"],
                metrics["systems/global_trained_decisions"],
            ) = counts
            metrics["systems/global_match_fps"] = counts[0] / (time.perf_counter() - started)
        metrics["systems/update_seconds"] = time.perf_counter() - started
        metrics["systems/match_frames_per_second"] = rollout.frames / metrics["systems/update_seconds"]
        self.updating = False
        return batch, metrics

    def fit_exploiter(self, rollout: Rollout, learner: Learner) -> dict[str, float]:
        try:
            return self.fit(self.prepare(rollout, learner), learner)
        finally:
            learner.policy.model.zero_grad(set_to_none=True)
