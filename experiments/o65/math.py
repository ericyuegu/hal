"""RL objective, GAE, KL, critic loss, schedule validation, and stateless counter RNG."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor

from hal.models.self_play import CriticKind
from hal.models.self_play import value_cross_entropy

FACTOR_ORDER = ("c_stick", "main_stick", "triggers", "buttons")
MAX_REPLAN = 4
# libmelee 0.47.0 Action: five forward-smash angles, up smash, down smash.
# Charge uses these same states; the enum has no separate smash-charge states.
SMASH_ACTION_STATES = (58, 59, 60, 61, 62, 63, 64)
ACTION_STATE_COUNT = 512
GAE_LAMBDA = 1.0

# PPO rows use FACTOR_ORDER. Index codec tensors with DECODE_GROUP_INDICES
# to read that order; CODEC_FACTOR_INDICES orders RNG factors for the codec.
DECODE_GROUP_INDICES = (2, 1, 3, 0)
CODEC_FACTOR_INDICES = (3, 1, 0, 2)


@dataclasses.dataclass(frozen=True, slots=True)
class DelayReplan:
    delay: int
    replan: int

    def __post_init__(self) -> None:
        if type(self.delay) is not int or self.delay < 0:
            raise ValueError("delay must be a non-negative integer")
        if type(self.replan) is not int or self.replan not in (2, 4):
            raise ValueError("replan must be 2 or 4")
        if self.delay + self.replan > 24:
            raise ValueError("delay + replan must not exceed 24")


@dataclasses.dataclass(frozen=True, slots=True)
class ScheduleConfig:
    configurations: tuple[DelayReplan, ...]
    supervised_offsets: tuple[int, ...]
    rollout_frames: int = 256

    def __post_init__(self) -> None:
        if not self.configurations or len(set(self.configurations)) != len(self.configurations):
            raise ValueError("configurations must be nonempty and unique")
        if (
            not self.supervised_offsets
            or any(type(offset) is not int or offset < 1 for offset in self.supervised_offsets)
            or tuple(sorted(set(self.supervised_offsets))) != self.supervised_offsets
        ):
            raise ValueError("supervised offsets must be positive, ordered, unique integers")
        if type(self.rollout_frames) is not int or self.rollout_frames < 1:
            raise ValueError("rollout_frames must be a positive integer")
        for config in self.configurations:
            if self.rollout_frames % config.replan:
                raise ValueError("rollout_frames must be divisible by every replan")
            missing = set(range(config.delay + 1, config.delay + config.replan + 1)) - set(self.supervised_offsets)
            if missing:
                raise ValueError(f"checkpoint never supervised executed offsets {sorted(missing)}")


def development_config(supervised_offsets: tuple[int, ...], *, rollout_frames: int = 256) -> ScheduleConfig:
    return ScheduleConfig((DelayReplan(8, 4), DelayReplan(10, 2)), supervised_offsets, rollout_frames)


def production_config(supervised_offsets: tuple[int, ...], *, rollout_frames: int = 256) -> ScheduleConfig:
    configurations = tuple(
        DelayReplan(delay, replan) for delay in range(16, 22) for replan in (2, 4) if delay + replan <= 24
    )
    return ScheduleConfig(configurations, supervised_offsets, rollout_frames)


def _check_tensor(
    name: str, value: Tensor, shape: tuple[int, ...], kind: Literal["bool", "int", "float"], device: torch.device
) -> None:
    if value.shape != shape or value.device != device:
        raise ValueError(f"{name} must have shape {shape} on {device}")
    valid_dtype = value.dtype == torch.bool if kind == "bool" else value.dtype == torch.int64
    if kind == "float":
        valid_dtype = value.is_floating_point()
    if not valid_dtype:
        raise ValueError(f"{name} must have {kind} dtype")


def _check_finite(name: str, value: Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must be finite")


def _loss_precision(value: Tensor) -> Tensor:
    return value if value.dtype == torch.float64 else value.float()


def _check_discount(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")


def _check_positive_count(count: Tensor) -> None:
    if count.ndim != 0 or (not count.is_floating_point() and count.dtype not in (torch.int32, torch.int64)):
        raise ValueError("count must be a real numeric scalar")
    _check_finite("count", count)
    if bool(count <= 0) or bool(count != count.round()):
        raise ValueError("count must be a positive integer")


def executed_factor_mask(delay_J: Tensor, replan_J: Tensor, frames_remaining_J: Tensor) -> Tensor:
    """Include offset D+1 through min(D+R, frames remaining in the match).

    The terminal frame counts as an executed frame. For an ongoing match, the
    caller supplies at least D+R; the rollout's remaining length is irrelevant.
    A time-out also discards queued actions and uses its last pre-reset frame.
    """
    shape = tuple(delay_J.shape)
    if len(shape) != 1:
        raise ValueError("delay must have shape [J]")
    for name, value in (("delay", delay_J), ("replan", replan_J), ("frames_remaining", frames_remaining_J)):
        _check_tensor(name, value, shape, "int", delay_J.device)
    if bool(((delay_J < 0) | ((replan_J != 2) & (replan_J != 4)) | (delay_J > 24 - replan_J)).any()):
        raise ValueError("invalid delay or replan")
    if bool((frames_remaining_J < 0).any()):
        raise ValueError("frames_remaining must be non-negative")
    frame = torch.arange(1, MAX_REPLAN + 1, device=delay_J.device)
    executed = (frame <= replan_J[:, None]) & (delay_J[:, None] + frame <= frames_remaining_J[:, None])
    return executed.repeat_interleave(4, dim=-1)


@dataclasses.dataclass(frozen=True, slots=True)
class DecisionBatch:
    """Store actions in decode order, padding prefixes to [J,24,4] and sampled factors to [J,16]."""

    observation_frame_J: Tensor
    decision_frame_J: Tensor
    sampled_indices_JF: Tensor
    committed_prefix_JD4: Tensor
    behavior_log_probs_JF: Tensor
    executed_factors_JF: Tensor
    duration_J: Tensor
    bootstrap_mask_J: Tensor
    trace_mask_J: Tensor
    kl_coefficient_J: Tensor
    delay_J: Tensor
    replan_J: Tensor
    policy_version_J: Tensor
    episode_id_J: Tensor
    segment_id_J: Tensor

    def __post_init__(self) -> None:
        shape = tuple(self.delay_J.shape)
        if len(shape) != 1:
            raise ValueError("decision columns must have shape [J]")
        device = self.delay_J.device
        for name, value in (
            ("observation frame", self.observation_frame_J),
            ("decision frame", self.decision_frame_J),
            ("duration", self.duration_J),
            ("delay", self.delay_J),
            ("replan", self.replan_J),
            ("policy version", self.policy_version_J),
            ("episode id", self.episode_id_J),
            ("segment id", self.segment_id_J),
        ):
            _check_tensor(name, value, shape, "int", device)
        for name, value in (("bootstrap mask", self.bootstrap_mask_J), ("trace mask", self.trace_mask_J)):
            _check_tensor(name, value, shape, "bool", device)
        _check_tensor("lambda", self.kl_coefficient_J, shape, "float", device)
        _check_finite("lambda", self.kl_coefficient_J)
        if bool((self.kl_coefficient_J <= 0).any()):
            raise ValueError("lambda must be positive")
        j = shape[0]
        _check_tensor("indices", self.sampled_indices_JF, (j, 16), "int", device)
        _check_tensor("prefix", self.committed_prefix_JD4, (j, 24, 4), "int", device)
        _check_tensor("behavior log-probs", self.behavior_log_probs_JF, (j, 16), "float", device)
        _check_tensor("execution mask", self.executed_factors_JF, (j, 16), "bool", device)
        full_mask = executed_factor_mask(self.delay_J, self.replan_J, self.delay_J + self.replan_J)
        if bool((self.sampled_indices_JF[full_mask] < 0).any()):
            raise ValueError("sampled indices must be non-negative")
        prefix_mask = torch.arange(24, device=device) < self.delay_J[:, None]
        if bool((self.committed_prefix_JD4[prefix_mask] < 0).any()):
            raise ValueError("committed indices must be non-negative")
        executed = self.executed_factors_JF.reshape(j, 4, 4)
        if (
            bool((self.executed_factors_JF & ~full_mask).any())
            or not torch.equal(executed, executed[:, :, :1].expand_as(executed))
            or bool((~executed[:, :-1, 0] & executed[:, 1:, 0]).any())
        ):
            raise ValueError("execution mask must be a prefix of complete sampled frames")
        _check_finite("executed behavior log-probs", self.behavior_log_probs_JF[self.executed_factors_JF])
        if bool(((self.duration_J < 1) | (self.duration_J > self.replan_J)).any()):
            raise ValueError("duration must be in [1, R]")
        if bool((self.trace_mask_J & ~self.bootstrap_mask_J).any()):
            raise ValueError("a terminal decision cannot continue a trace")
        if bool(((self.duration_J < self.replan_J) & self.trace_mask_J).any()):
            raise ValueError("a shortened interval must end the trace")
        if bool((self.observation_frame_J > self.decision_frame_J).any()):
            raise ValueError("observation frame cannot follow the decision frame")

    @property
    def loss_mask_J(self) -> Tensor:
        return self.executed_factors_JF.any(-1)


def categorical_kl(log_probs: Tensor, reference_log_probs: Tensor) -> Tensor:
    """Sum forward KL on shared support, detaching the reference.

    Illegal categories use -inf log-probabilities and contribute zero gradients.
    """
    _check_tensor("reference", reference_log_probs, tuple(log_probs.shape), "float", log_probs.device)
    if not log_probs.is_floating_point() or log_probs.ndim < 1 or log_probs.shape[-1] < 1:
        raise ValueError("log-probs must have a category dimension")
    log_probs = _loss_precision(log_probs)
    reference_log_probs = _loss_precision(reference_log_probs.detach())
    for value in (log_probs, reference_log_probs):
        if bool((torch.isnan(value) | torch.isposinf(value)).any()):
            raise ValueError("log-probs must not contain NaN or +inf")
    legal = torch.isfinite(log_probs)
    if not torch.equal(legal, torch.isfinite(reference_log_probs)):
        raise ValueError("policy and reference must have identical support")
    for value in (log_probs, reference_log_probs):
        if not bool(torch.isclose(value.logsumexp(-1), torch.zeros_like(value[..., 0]), atol=1e-5).all()):
            raise ValueError("log-probs must be normalized")
    safe_p = torch.where(legal, log_probs, 0)
    safe_q = torch.where(legal, reference_log_probs, 0)
    probs = torch.where(legal, safe_p.exp(), 0)
    return (probs * (safe_p - safe_q)).sum(-1)


def _masked_factors(values_JF: Tensor, executed_JF: Tensor) -> Tensor:
    _check_tensor("factor values", values_JF, tuple(executed_JF.shape), "float", executed_JF.device)
    _check_finite("executed factor values", values_JF[executed_JF])
    return torch.where(executed_JF, _loss_precision(values_JF), 0)


def _factor_sum(values_JF: Tensor, executed_JF: Tensor) -> Tensor:
    return _masked_factors(values_JF, executed_JF).sum(-1)


@torch.no_grad()
def regularized_reward(
    decisions: DecisionBatch, frame_rewards_JR: Tensor, factor_kl_JF: Tensor, *, gamma: float = 2 ** (-1 / 1800)
) -> Tensor:
    """Discount unshifted interval rewards and subtract lambda times old-policy KL."""
    _check_discount("gamma", gamma)
    _check_tensor("frame rewards", frame_rewards_JR, (len(decisions.delay_J), 4), "float", decisions.delay_J.device)
    frame = torch.arange(4, device=frame_rewards_JR.device)
    valid = frame < decisions.duration_J[:, None]
    _check_finite("interval rewards", frame_rewards_JR[valid])
    rewards = torch.where(valid, _loss_precision(frame_rewards_JR), 0)
    rewards = rewards * gamma ** frame.to(rewards.dtype)
    kl = _factor_sum(factor_kl_JF, decisions.executed_factors_JF)
    return rewards.sum(-1) - decisions.kl_coefficient_J * kl


@dataclasses.dataclass(frozen=True, slots=True)
class AdvantageTargets:
    advantages: Tensor
    value_targets: Tensor


@torch.no_grad()
def dense_advantages(
    rewards_TP: Tensor,
    values_TP: Tensor,
    next_values_TP: Tensor,
    duration_TP: Tensor,
    bootstrap_TP: Tensor,
    trace_TP: Tensor,
    decided_TP: Tensor,
    *,
    gamma: float = 2 ** (-1 / 1800),
) -> AdvantageTargets:
    """Empty ticks preserve the next decision's trace without adding a discount."""
    _check_discount("gamma", gamma)
    _check_finite("decision rewards", rewards_TP[decided_TP])
    _check_finite("decision values", values_TP[decided_TP])
    _check_finite("decision bootstrap values", next_values_TP[decided_TP & bootstrap_TP])
    values = torch.where(decided_TP, values_TP, 0)
    next_values = torch.where(decided_TP & bootstrap_TP, next_values_TP, 0)
    rewards = torch.where(decided_TP, rewards_TP, 0)
    duration = duration_TP.to(values.dtype)
    delta = rewards + gamma**duration * next_values - values
    discount = (gamma * GAE_LAMBDA) ** duration
    advantages = torch.zeros_like(delta)
    tail = torch.zeros_like(delta[-1])
    for tick in range(len(delta) - 1, -1, -1):
        candidate = delta[tick] + discount[tick] * torch.where(trace_TP[tick], tail, 0)
        tail = torch.where(decided_TP[tick], candidate, tail)
        advantages[tick] = torch.where(decided_TP[tick], tail, 0)
    targets = advantages + values
    _check_finite("decision advantages and targets", torch.stack((advantages, targets)))
    return AdvantageTargets(advantages, targets)


@torch.no_grad()
def advantage_moments(advantages_J: Tensor, selected_J: Tensor) -> Tensor:
    """Return float64 [count, sum, sum of squares] for an external SUM all-reduce."""
    if not advantages_J.is_floating_point():
        raise ValueError("advantages must have floating dtype")
    _check_tensor("selection mask", selected_J, tuple(advantages_J.shape), "bool", advantages_J.device)
    _check_finite("selected advantages", advantages_J[selected_J])
    values = torch.where(selected_J, advantages_J.double(), 0)
    return torch.stack((selected_J.sum().double(), values.sum(), values.square().sum()))


@dataclasses.dataclass(frozen=True, slots=True)
class AdvantageStatistics:
    mean: Tensor
    sigma: Tensor
    count: Tensor

    def __post_init__(self) -> None:
        _check_positive_count(self.count)
        for name, value in (("mean", self.mean), ("sigma", self.sigma)):
            _check_tensor(name, value, (), "float", self.count.device)
            _check_finite(name, value)
        if bool(self.sigma <= 0):
            raise ValueError("sigma must be positive")


@torch.no_grad()
def advantage_statistics(global_moments: Tensor, *, minimum_sigma: float = 1e-8) -> AdvantageStatistics:
    """Normalize PPO and direct KL with the same sigma over selected decisions."""
    if global_moments.shape != (3,) or not global_moments.is_floating_point():
        raise ValueError("global moments must have shape [3] and floating dtype")
    _check_finite("global moments", global_moments)
    if not math.isfinite(minimum_sigma) or minimum_sigma <= 0:
        raise ValueError("minimum_sigma must be finite and positive")
    count, total, squares = global_moments.unbind()
    _check_positive_count(count)
    if bool(squares < 0):
        raise ValueError("sum of squares must be non-negative")
    mean = total / count
    variance = squares / count - mean.square()
    roundoff = 8 * torch.finfo(global_moments.dtype).eps * (squares / count + mean.square())
    if bool(variance < -roundoff):
        raise ValueError("inconsistent advantage moments give negative variance")
    return AdvantageStatistics(mean, variance.clamp_min(0).sqrt().clamp_min(minimum_sigma), count)


@dataclasses.dataclass(frozen=True, slots=True)
class DecisionReduction:
    """Scale local sums by gradient_average_ranks/global_count before gradient averaging."""

    global_count: Tensor
    gradient_average_ranks: int = 1

    def __post_init__(self) -> None:
        _check_positive_count(self.global_count)
        if self.gradient_average_ranks < 1:
            raise ValueError("gradient_average_ranks must be a positive integer")


def _decision_mean(values_J: Tensor, selected_J: Tensor, reduction: DecisionReduction | None) -> Tensor:
    _check_tensor("selected decisions", selected_J, tuple(values_J.shape), "bool", values_J.device)
    _check_finite("selected loss values", values_J[selected_J])
    local_count = selected_J.sum()
    if reduction is None:
        reduction = DecisionReduction(local_count)
    if bool(reduction.global_count < local_count):
        raise ValueError("global count cannot be smaller than the local count")
    return torch.where(selected_J, values_J, 0).sum() * (
        reduction.gradient_average_ranks
        / reduction.global_count.detach().to(device=values_J.device, dtype=values_J.dtype)
    )


def critic_loss(
    logits_JB: Tensor,
    targets_J: Tensor,
    selected_J: Tensor,
    *,
    reduction: DecisionReduction | None = None,
    critic: CriticKind = "hl_gauss",
    value_scale: float = 150.0,
) -> Tensor:
    """Fit scalar squared error or HL-Gauss targets, including decisions with no executed factors."""
    if critic == "residual_scalar":
        if not math.isfinite(value_scale) or value_scale <= 0:
            raise ValueError("value_scale must be finite and positive")
        if not logits_JB.is_floating_point():
            raise ValueError("critic values must have floating dtype")
        _check_tensor("targets", targets_J, tuple(logits_JB.shape), "float", logits_JB.device)
        _check_tensor("selection mask", selected_J, tuple(logits_JB.shape), "bool", logits_JB.device)
        values = torch.where(selected_J, _loss_precision(logits_JB), 0)
        targets = torch.where(selected_J, _loss_precision(targets_J.detach()), 0)
        return _decision_mean(((values - targets) / value_scale).square(), selected_J, reduction)
    if critic != "hl_gauss":
        raise ValueError("unsupported critic")
    if not logits_JB.is_floating_point() or logits_JB.ndim != 2:
        raise ValueError("critic logits must be floating [J, value bins]")
    _check_tensor("targets", targets_J, (len(logits_JB),), "float", logits_JB.device)
    _check_tensor("selection mask", selected_J, (len(logits_JB),), "bool", logits_JB.device)
    targets = torch.where(selected_J, _loss_precision(targets_J.detach()), 0)
    return _decision_mean(value_cross_entropy(logits_JB, targets), selected_J, reduction)


def explained_variance(values: Tensor, targets: Tensor) -> float:
    variance = targets.double().var(unbiased=False)
    if float(variance) == 0:
        return math.nan
    return float(1 - (targets.double() - values.double()).var(unbiased=False) / variance)


@dataclasses.dataclass(frozen=True, slots=True)
class CounterRng:
    seed: int
    key: int = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        digest = hashlib.blake2b(str(self.seed).encode(), digest_size=8, person=b"hal-o65-key-v3").digest()
        object.__setattr__(self, "key", int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF)

    def uniform(self, domain: str, stream: int, episode: int, frame: int, offset: int = 0, factor: int = 0) -> float:
        key = json.dumps((self.seed, domain, stream, episode, frame, offset, factor), separators=(",", ":"))
        digest = hashlib.blake2b(key.encode(), digest_size=8, person=b"hal-o65-rng-v1").digest()
        return (int.from_bytes(digest, "little") >> 11) * 2.0**-53

    def tensor_uniform(self, domain: int, stream: Tensor, episode: Tensor, frame: Tensor) -> Tensor:
        """Stateless 63-bit integer counters with identical CPU and CUDA arithmetic."""
        mask = 0x7FFFFFFFFFFFFFFF
        value = torch.full_like(stream, self.key)
        for counter in (domain, stream, episode, frame):
            value = (value ^ counter) & mask
            value = ((value ^ (value >> 30)) * 6364136223846793005) & mask
            value = ((value ^ (value >> 27)) * 1442695040888963407) & mask
            value = value ^ (value >> 31)
        return (value >> 10).double() * 2.0**-53

    def choice(self, weights: Sequence[float], domain: str, stream: int, episode: int, frame: int) -> int:
        if not weights:
            raise ValueError("sampling weights must be finite, nonnegative, and have positive mass")
        cumulative: list[float] = []
        total = 0.0
        last_positive = -1
        for index, weight in enumerate(weights):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("sampling weights must be finite, nonnegative, and have positive mass")
            if weight > 0:
                last_positive = index
            total += weight
            cumulative.append(total)
        if total <= 0 or last_positive < 0:
            raise ValueError("sampling weights must be finite, nonnegative, and have positive mass")
        # Scale by the exact prefix-sum total so Python 3.12+ compensated sum()
        # cannot exceed cumulative[-1] by 1 ULP on long weight lists.
        draw = self.uniform(domain, stream, episode, frame) * total
        for index, bound in enumerate(cumulative):
            if draw < bound:
                return index
        return last_positive
