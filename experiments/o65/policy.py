"""Dense rollout storage, action ring, replay batches, and TransformerPolicy."""

from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from experiments.o65.math import CODEC_FACTOR_INDICES
from experiments.o65.math import DECODE_GROUP_INDICES
from experiments.o65.math import CounterRng
from experiments.o65.math import DecisionBatch
from experiments.o65.math import ScheduleConfig
from experiments.o65.math import categorical_kl
from experiments.o65.math import executed_factor_mask
from hal.data.feature_stats import FeatureStats
from hal.data.schema import MDS_PER_FRAME_DTYPES
from hal.inference.column_context import PackedColumnContextBuilder
from hal.inference.cuda_graph import CapturedCall
from hal.inference.cuda_graph import CapturePool
from hal.inference.cuda_graph import prepared_shape_compilation
from hal.inference.decision_decoder import DecisionDecoder
from hal.inference.graphed_actor import GraphedActorStep
from hal.inference.kv_cache import BlockRestartCache
from hal.inference.kv_cache import forward_tokens_with_kv_cache
from hal.models.attention import KVMemory
from hal.models.conditioning import ConditioningRanges
from hal.models.controller_codec import CONTROLLER_GROUP_NAMES
from hal.models.replay_actor import ActorLoss
from hal.models.replay_actor import ActorTargets
from hal.models.replay_actor import actor_loss
from hal.models.self_play import SelfPlayTransformer
from hal.models.window_replay import ReplayCriticFeatures
from hal.models.window_replay import ReplayOutput
from hal.models.window_replay import ReplaySlots
from hal.models.window_replay import replay_critic_logits
from hal.models.window_replay import replay_windows
from hal.sim import native
from hal.wire import ACTION_DIM

NATIVE_COLUMN_LAYOUT = {
    name: (index, np.dtype(MDS_PER_FRAME_DTYPES[name]).kind == "i")
    for index, name in enumerate(native.OBSERVATION_FIELDS)
}

CRITIC_FEATURE_NAMES = ("trunk", "decoder", "condition", "opponent_condition", "opponent_queue", "opponent_lengths")
REPLAY_SLOT_NAMES = tuple(field.name for field in dataclasses.fields(ReplaySlots))

# Device metadata columns for fixed player slots.
(
    STREAM,
    MATCH,
    SIDE,
    CLOCK,
    UPDATE,
    BLOCK,
    EPISODE,
    LANE,
    START,
    LENGTH,
    IDENTITY,
    CHARACTER,
    STAGE,
    DELAY,
    REPLAN,
    OPP_DELAY,
    OPP_REPLAN,
    OPP_LENGTH,
) = range(18)


@dataclasses.dataclass(frozen=True, slots=True)
class DeviceFrameBlock:
    """Stage write-once native transfers before copying them into group storage."""

    records: Tensor  # [128, lanes, bytes]
    actions: Tensor  # [128, lanes, 2, ACTION_DIM]


@dataclasses.dataclass(frozen=True, slots=True)
class ShardFrames:
    """Borrowed native columns for every match in a shard, on host and device."""

    records: Tensor
    actions: Tensor
    columns: NDArray[np.uint32]
    rewards: NDArray[np.float32]
    terminal: NDArray[np.bool_]
    timeout: NDArray[np.bool_]
    host_actions: NDArray[np.float32]

    def __post_init__(self) -> None:
        count = len(self.rewards)
        if (
            self.records.shape != (count, native.FRAME_DTYPE.itemsize)
            or self.records.dtype != torch.uint8
            or self.actions.shape != (count, 2, ACTION_DIM)
            or self.actions.dtype != torch.float32
            or self.host_actions.shape != (count, 2, ACTION_DIM)
            or self.host_actions.dtype != np.float32
            or self.columns.shape != (count, len(native.OBSERVATION_FIELDS))
            or self.columns.dtype != np.uint32
            or self.columns.flags.writeable
            or self.rewards.shape != (count, 2)
            or self.rewards.dtype != np.float32
            or self.terminal.shape != (count,)
            or self.timeout.shape != (count,)
            or self.terminal.dtype != np.bool_
            or self.timeout.dtype != np.bool_
        ):
            raise ValueError("native shard frame schema mismatch")
        if not np.isfinite(self.host_actions).all() or not np.isfinite(self.rewards).all():
            raise ValueError("simulator actions and rewards must be finite")
        if np.any(self.terminal & self.timeout):
            raise ValueError("a match end cannot also be a time-out")

    def __len__(self) -> int:
        return len(self.rewards)


class FrameStore:
    def __init__(self, capacity: int, matches: int, device: torch.device) -> None:
        self.records = torch.zeros(capacity, matches, native.FRAME_DTYPE.itemsize, dtype=torch.uint8, device=device)
        self.actions = torch.zeros(capacity, matches, 2, ACTION_DIM, device=device)
        self.rewards = torch.zeros(capacity, matches, 2, device=device)
        self.flags = torch.zeros(capacity, matches, 2, device=device, dtype=torch.bool)
        self.lengths = torch.zeros(matches, device=device, dtype=torch.long)

    def write(self, positions: Tensor, lanes: Tensor, batch: ShardFrames, source: Tensor) -> Tensor:
        selected = batch.records.index_select(0, source)
        self.records[positions, lanes] = selected
        self.actions[positions, lanes] = batch.actions.index_select(0, source)
        fields = native.FRAME_DTYPE.fields
        if fields is None:
            raise RuntimeError("native records must have a structured dtype")
        reward_offset = fields["reward"][1]
        flag_offset = fields["terminated"][1]
        rewards = selected[:, reward_offset : reward_offset + 8].contiguous().view(torch.float32)
        self.rewards[positions, lanes] = rewards
        self.flags[positions, lanes] = selected[:, flag_offset : flag_offset + 2].bool()
        return rewards


@dataclasses.dataclass(frozen=True, slots=True)
class CriticFeatures:
    trunk: Tensor
    decoder: Tensor
    condition: Tensor
    opponent_condition: Tensor
    opponent_queue: Tensor
    opponent_lengths: Tensor

    def detached(self) -> CriticFeatures:
        return CriticFeatures(*(getattr(self, field.name).detach().clone() for field in dataclasses.fields(self)))


@dataclasses.dataclass(frozen=True, slots=True)
class PolicyEvaluation:
    actions: Tensor  # [J, 4, 4], codec order
    log_probs: Tensor  # [J, 16], decode order
    log_distributions: tuple[Tensor, ...]  # [J, 4, K], FP32 log_softmax in decode order
    features: CriticFeatures

    @property
    def distributions(self) -> tuple[Tensor, ...]:
        return tuple(logs.exp() for logs in self.log_distributions)


def _take_features(features: CriticFeatures, indices: Tensor) -> CriticFeatures:
    return CriticFeatures(
        *(getattr(features, field.name).index_select(0, indices) for field in dataclasses.fields(features))
    )


def _take_evaluation(evaluation: PolicyEvaluation, indices: Tensor) -> PolicyEvaluation:
    return PolicyEvaluation(
        evaluation.actions[indices],
        evaluation.log_probs[indices],
        tuple(value[indices] for value in evaluation.log_distributions),
        _take_features(evaluation.features, indices),
    )


def factor_kl(policy: PolicyEvaluation, reference: PolicyEvaluation, executed_JF: Tensor) -> Tensor:
    rows = []
    for group, (log_p, log_q) in enumerate(zip(policy.log_distributions, reference.log_distributions, strict=True)):
        valid = executed_JF[:, group::4, None]
        neutral = torch.full_like(log_p, -torch.inf)
        neutral[..., 0] = 0.0
        lp = torch.where(valid, log_p, neutral)
        lq = torch.where(valid, log_q, neutral)
        rows.append(categorical_kl(lp, lq))
    return torch.stack(rows, -1).flatten(1)


@dataclasses.dataclass(frozen=True, slots=True)
class TickLayout:
    streams: tuple[int, ...]
    lanes: tuple[int, ...]
    buffer: int = 0

    def __post_init__(self) -> None:
        if self.buffer not in (0, 1):
            raise ValueError("tick buffer must be zero or one")
        if not self.streams or len(self.streams) != len(self.lanes):
            raise ValueError("tick layout lanes must match nonempty streams")
        if len(set(self.streams)) != len(self.streams):
            raise ValueError("tick layout streams must be distinct")
        if any(type(value) is not int or value < 0 for value in (*self.streams, *self.lanes)):
            raise ValueError("tick layout coordinates must be nonnegative integers")
        if len({(lane, stream % 2) for lane, stream in zip(self.lanes, self.streams, strict=True)}) != len(
            self.streams
        ):
            raise ValueError("tick layout streams must own distinct queues")


class ActionRing:
    def __init__(
        self,
        matches: int,
        capacity: int,
        device: torch.device,
        *,
        neutral_controller: Tensor | None = None,
    ) -> None:
        self.values = torch.zeros(matches, 2, capacity, 4, dtype=torch.long, device=device)
        self.controllers = torch.zeros(matches, 2, capacity, ACTION_DIM, device=device)
        self.neutral_controller = (
            torch.zeros(ACTION_DIM, device=device, dtype=torch.float32)
            if neutral_controller is None
            else neutral_controller.to(device=device, dtype=torch.float32).clone()
        )
        self.controllers.copy_(self.neutral_controller)
        self.head = torch.zeros(matches, 2, dtype=torch.long, device=device)
        self.length_device = torch.zeros(matches, 2, dtype=torch.long, device=device)
        self.capacity = capacity
        self.offsets = torch.arange(capacity, device=device)

    def reset(self, lane: int, delays: tuple[int, int]) -> None:
        self.values[lane].zero_()
        self.controllers[lane].copy_(self.neutral_controller)
        self.head[lane].zero_()
        self.length_device[lane] = torch.tensor(delays, device=self.values.device)

    def read(self, lanes: Tensor, sides: Tensor, count: int) -> Tensor:
        positions = (self.head[lanes, sides, None] + self.offsets[:count]) % self.capacity
        return self.values[lanes[:, None], sides[:, None], positions]

    def commit(self, metadata: Tensor, due: Tensor, actions: Tensor, controllers: Tensor, *, count: int) -> None:
        lanes, sides = metadata[:, LANE], metadata[:, SIDE]
        written = min(count, self.capacity)
        offsets = self.offsets[None, :written]
        positions = (self.head[lanes, sides, None] + self.length_device[lanes, sides, None] + offsets) % self.capacity
        valid = due[:, None] & (offsets < metadata[:, REPLAN, None])
        previous = self.values[lanes[:, None], sides[:, None], positions]
        self.values[lanes[:, None], sides[:, None], positions] = torch.where(
            valid[..., None], actions[:, :written], previous
        )
        previous_controls = self.controllers[lanes[:, None], sides[:, None], positions]
        self.controllers[lanes[:, None], sides[:, None], positions] = torch.where(
            valid[..., None], controllers[:, :written], previous_controls
        )
        self.length_device[lanes, sides] += torch.where(due, metadata[:, REPLAN], 0)


@dataclasses.dataclass(frozen=True, slots=True)
class TickInputs:
    table: DenseRollout
    ids: Tensor
    enabled: Tensor | None = None

    def __len__(self) -> int:
        return self.ids.numel()

    def tensor(self, value: Tensor) -> Tensor:
        selected = value.index_select(0, self.ids)
        if value is self.table.active and self.enabled is not None:
            return selected & self.enabled
        return selected

    def packed(self, length: int, tail: int | None = None) -> tuple[Tensor, ...]:
        meta = self.tensor(self.table.integers)
        lengths = meta[:, LENGTH] if tail is None else meta[:, LENGTH].clamp_max(tail)
        starts = meta[:, START] + meta[:, LENGTH] - lengths
        valid = torch.arange(length, device=meta.device)[None] < lengths[:, None]
        positions = starts[:, None] + torch.arange(length, device=meta.device)[None]
        positions = torch.where(valid, positions, 0)
        flat = (positions * self.table.store.records.shape[1] + meta[:, LANE, None]).flatten()
        records = self.table.store.records.flatten(0, 1).index_select(0, flat).reshape(len(self), length, -1)
        actions = (
            self.table.store.actions.flatten(0, 1).index_select(0, flat).reshape(len(self), length, 2, ACTION_DIM)
        )
        return (
            torch.where(valid[..., None], records, 0),
            torch.where(valid[..., None, None], actions, 0),
            meta[:, SIDE],
            meta[:, IDENTITY],
            lengths,
        )


class DenseRollout:
    """Flatten [tick,player] only for indexed writes; reserve final rows for bootstraps."""

    def __init__(self, ticks: int, store: FrameStore) -> None:
        if type(ticks) is not int or ticks < 64 or ticks % 64:
            raise ValueError("dense rollout ticks must contain whole 128-frame blocks")
        self.ticks = ticks
        self.players = store.records.shape[1] * 2
        capacity = (ticks + ticks // 64 + 1) * self.players
        self.store = store
        self.first_new = torch.zeros_like(store.lengths)
        self.ledge_cost: Tensor | None = None
        self.device = store.records.device
        self.integers = torch.zeros(capacity, 18, dtype=torch.long, device=self.device)
        self.conditions = torch.zeros(capacity, 4, device=self.device)
        self.coefficients = torch.zeros(capacity, device=self.device)
        self.age = torch.zeros(capacity, dtype=torch.long, device=self.device)
        self.owner = torch.full((capacity,), -1, dtype=torch.long, device=self.device)
        self.opponent_anchor = torch.full((capacity,), -1, dtype=torch.long, device=self.device)
        self.prefix = torch.zeros(capacity, 24, 4, dtype=torch.long, device=self.device)
        self.opponent = torch.zeros_like(self.prefix)
        self.actions = torch.zeros(capacity, 4, 4, dtype=torch.long, device=self.device)
        self.behavior = torch.zeros(capacity, 16, device=self.device)
        self.rewards = torch.zeros(capacity, 4, device=self.device)
        self.duration = torch.zeros(capacity, dtype=torch.long, device=self.device)
        self.remaining = torch.full((capacity,), -1, dtype=torch.long, device=self.device)
        self.terminal = torch.zeros(capacity, dtype=torch.bool, device=self.device)
        self.boundary = torch.zeros(capacity, dtype=torch.bool, device=self.device)
        self.following = torch.full((capacity,), -1, dtype=torch.long, device=self.device)
        self.values = torch.zeros(capacity, device=self.device)
        self.active = torch.zeros(capacity, device=self.device, dtype=torch.bool)
        self.valid = torch.zeros(capacity, device=self.device, dtype=torch.bool)
        self.bootstrap = torch.zeros(capacity, device=self.device, dtype=torch.bool)
        self.queue_error = torch.zeros((), device=self.device, dtype=torch.bool)
        self.evaluation: PolicyEvaluation | None = None

    def allocate_evaluation(self, model: SelfPlayTransformer) -> None:
        capacity = len(self.values)
        self.evaluation = PolicyEvaluation(
            self.actions,
            self.behavior,
            tuple(
                torch.zeros(capacity, 4, model.codec.group_vocabs[group], device=self.device)
                for group in DECODE_GROUP_INDICES
            ),
            CriticFeatures(
                torch.zeros(capacity, model.cfg.d_model, device=self.device),
                torch.zeros(capacity, model.cfg.temporal_d_model, device=self.device),
                torch.zeros(capacity, 4, device=self.device),
                torch.zeros(capacity, 4, device=self.device),
                torch.zeros(capacity, model.critic.max_queue, 4, dtype=torch.long, device=self.device),
                torch.zeros(capacity, dtype=torch.long, device=self.device),
            ),
        )

    def reset(self) -> None:
        self.valid.zero_()
        self.bootstrap.zero_()
        self.active.zero_()
        self.duration.zero_()
        self.rewards.zero_()
        self.remaining.fill_(-1)
        self.terminal.zero_()
        self.boundary.zero_()
        self.following.fill_(-1)
        self.queue_error.zero_()

    def record_evaluation(
        self, ids: Tensor, output: PolicyEvaluation, values: Tensor, enabled: Tensor | None = None
    ) -> None:
        if self.evaluation is None:

            def storage(value: Tensor) -> Tensor:
                return value.new_zeros((len(self.values), *value.shape[1:]))

            self.evaluation = PolicyEvaluation(
                self.actions,
                self.behavior,
                tuple(storage(p) for p in output.log_distributions),
                CriticFeatures(*(storage(getattr(output.features, name)) for name in CRITIC_FEATURE_NAMES)),
            )

        def write(target: Tensor, source: Tensor) -> None:
            mask = None if enabled is None else enabled.reshape(-1, *([1] * (source.ndim - 1)))
            target[ids] = (
                source.to(target.dtype) if mask is None else torch.where(mask, source.to(target.dtype), target[ids])
            )

        write(self.actions, output.actions)
        write(self.behavior, output.log_probs)
        write(self.values, values)
        for target, source in zip(self.evaluation.log_distributions, output.log_distributions, strict=True):
            write(target, source)
        for name in CRITIC_FEATURE_NAMES:
            write(getattr(self.evaluation.features, name), getattr(output.features, name))


@dataclasses.dataclass(frozen=True, slots=True)
class ReplayBatch:
    records: Tensor
    applied_actions: Tensor
    sides: Tensor
    identities: Tensor
    lengths: Tensor
    slots: ReplaySlots
    rows: Tensor
    metadata: Tensor

    def inputs(self) -> tuple[Tensor, ...]:
        return (
            self.records,
            self.applied_actions,
            self.sides,
            self.identities,
            self.lengths,
            *(getattr(self.slots, name) for name in REPLAY_SLOT_NAMES),
        )

    def take(self, windows: Tensor, positions: Tensor, live: Tensor) -> ReplayBatch:
        """Gather a padded actor step without materializing per-decision history."""
        at = windows.clamp(0, len(self.records) - 1)
        selected_positions = positions[at]
        fields = []
        for name in REPLAY_SLOT_NAMES:
            value = getattr(self.slots, name)
            selected = value[at]
            if name != "history_starts_WL":
                selected = selected[torch.arange(len(at), device=at.device)[:, None], selected_positions]
            if name == "valid_WK":
                selected = selected & live[:, None]
            fields.append(selected)
        return ReplayBatch(
            self.records[at],
            self.applied_actions[at],
            self.sides[at],
            self.identities[at],
            self.lengths[at],
            ReplaySlots(*fields),
            self.rows[at[:, None], selected_positions],
            self.metadata[at[:, None], selected_positions],
        )


def take_replay_windows(output: ReplayOutput, windows: Tensor) -> ReplayOutput:
    return ReplayOutput(
        output.log_probs_WKF[windows],
        tuple(value[windows] for value in output.log_distributions),
        output.factor_mask_WKF[windows],
        ReplayCriticFeatures(
            *(getattr(output.features, field.name)[windows] for field in dataclasses.fields(output.features))
        ),
    )


def concatenate_replays(outputs: Sequence[ReplayOutput], dimension: int) -> ReplayOutput:
    return ReplayOutput(
        torch.cat([output.log_probs_WKF for output in outputs], dimension),
        tuple(torch.cat([output.log_distributions[group] for output in outputs], dimension) for group in range(4)),
        torch.cat([output.factor_mask_WKF for output in outputs], dimension),
        ReplayCriticFeatures(
            *(
                torch.cat([getattr(output.features, field.name) for output in outputs], dimension)
                for field in dataclasses.fields(outputs[0].features)
            )
        ),
    )


def replay_batch(policy: LoopPolicy, table: DenseRollout, rows: Tensor, valid: Tensor) -> ReplayBatch:
    """Assemble device slots from one episode per block, guaranteed by reset cadence."""
    meta = table.integers[rows]
    active_lengths = torch.where(valid, meta[..., LENGTH], 0)
    longest = active_lengths.argmax(1)
    index = torch.arange(len(rows), device=rows.device)
    window = meta[index, longest]
    lengths = active_lengths.amax(1).clamp_min(1)
    time = torch.arange(256, device=rows.device)[None]
    in_history = time < lengths[:, None]
    positions = torch.where(in_history, window[:, START, None] + time, 0)
    flat = (positions * table.store.records.shape[1] + window[:, LANE, None]).flatten()
    records = table.store.records.flatten(0, 1)[flat].reshape(len(rows), 256, -1)
    applied = table.store.actions.flatten(0, 1)[flat].reshape(len(rows), 256, 2, ACTION_DIM)
    records = torch.where(in_history[..., None], records, 0)
    applied = torch.where(in_history[..., None, None], applied, 0)
    conditions = table.conditions[rows]
    remaining = table.remaining[rows]
    remaining = torch.where(remaining < 0, meta[..., DELAY] + meta[..., REPLAN], remaining)
    frame = torch.arange(1, 5, device=rows.device)
    mask = (frame <= meta[..., REPLAN, None]) & (meta[..., DELAY, None] + frame <= remaining[..., None])
    mask = mask.repeat_interleave(4, -1)
    slots = ReplaySlots(
        (meta[..., LENGTH] - 1).clamp_min(0),
        valid,
        torch.zeros(len(rows), 256, dtype=torch.long, device=rows.device),
        table.prefix[rows, : policy.max_delay],
        meta[..., DELAY],
        meta[..., REPLAN],
        policy.condition_ranges.normalize(
            conditions[..., 0], meta[..., DELAY], meta[..., REPLAN], percentile=conditions[..., 2], validate=False
        ),
        policy.condition_ranges.normalize(
            conditions[..., 1],
            meta[..., OPP_DELAY],
            meta[..., OPP_REPLAN],
            percentile=conditions[..., 3],
            validate=False,
        ),
        table.opponent[rows, : policy.max_opponent_queue],
        meta[..., OPP_LENGTH],
        table.actions[rows],
        mask.reshape(*rows.shape, 16),
    )
    return ReplayBatch(records, applied, window[:, SIDE], window[:, IDENTITY], lengths, slots, rows, meta)


def window_indices(rows: Tensor, players: int) -> Tensor:
    tick = rows // players
    return ((tick // 64) * players + rows % players) * 64 + tick % 64


def window_evaluation(output: ReplayOutput, actions: Tensor, indices: Tensor) -> PolicyEvaluation:
    def flatten(value: Tensor) -> Tensor:
        return value.flatten(0, 1)[indices]

    features = output.features
    return PolicyEvaluation(
        actions,
        flatten(output.log_probs_WKF),
        tuple(flatten(value) for value in output.log_distributions),
        CriticFeatures(
            *(
                flatten(getattr(features, name))
                for name in (
                    "trunk_WKd",
                    "decoder_WKt",
                    "condition_WK4",
                    "opponent_condition_WK4",
                    "opponent_queue_WKQ4",
                    "opponent_lengths_WK",
                )
            )
        ),
    )


class LoopPolicy(Protocol):
    @property
    def model(self) -> torch.nn.Module: ...
    @property
    def device(self) -> torch.device: ...
    @property
    def max_delay(self) -> int: ...
    @property
    def max_opponent_queue(self) -> int: ...
    @property
    def player_vocab_size(self) -> int: ...
    @property
    def condition_ranges(self) -> ConditioningRanges: ...
    def retain_tick_layouts(self, ring: ActionRing, layouts: tuple[TickLayout, ...]) -> None: ...
    def tick_ready(self, layout: TickLayout, ring: ActionRing, *, clock: int) -> bool: ...
    def sample_tick(
        self, states: TickInputs, rng: CounterRng, layout: TickLayout, ring: ActionRing, *, clock: int
    ) -> None: ...
    def evaluate_reference(self, batch: ReplayBatch, positions: Tensor, window_order: Tensor) -> ReplayOutput: ...
    def evaluate_values(self, batch: ReplayBatch) -> Tensor: ...
    def actor_step(
        self, batch: ReplayBatch, targets: ActorTargets, *, clip_epsilon: float
    ) -> tuple[ActorLoss, ReplayOutput]: ...
    def values(self, features: CriticFeatures) -> Tensor: ...
    def value_logits(self, features: CriticFeatures) -> Tensor: ...
    def device_wire_actions(self, indices: Tensor, *, validate: bool = True) -> Tensor: ...
    def actor_parameters(self) -> tuple[torch.nn.Parameter, ...]: ...
    def critic_parameters(self) -> tuple[torch.nn.Parameter, ...]: ...
    def clear_caches(self) -> None: ...
    def frozen_copy(self) -> LoopPolicy: ...


class TransformerPolicy:
    """Append fixed rollout slots and replay one history per training window."""

    def __init__(
        self,
        model: SelfPlayTransformer,
        schedule: ScheduleConfig,
        statistics: dict[str, FeatureStats],
    ) -> None:
        self.startup_finished = False
        self.post_startup_captures = 0
        self.capture_count = 0
        self.model = model.eval()
        self.schedule = schedule
        self.four_frame_only = all(c.replan == 4 for c in schedule.configurations)
        self.statistics = statistics
        for stat in statistics.values():
            if (
                not all(math.isfinite(value) for value in (stat.mean, stat.std, stat.min, stat.max))
                or stat.std < 0
                or stat.min > stat.max
            ):
                raise ValueError("invalid observation statistics")
        self.device = next(model.parameters()).device
        if schedule.supervised_offsets != model.head_offsets:
            raise ValueError("schedule supervised offsets must match the model checkpoint")
        required_queue = max(c.delay + c.replan - 1 for c in schedule.configurations)
        if model.critic.max_queue < required_queue:
            raise ValueError("critic opponent queue capacity is smaller than the schedule's maximum queue length")
        configurations = tuple((c.delay, c.replan) for c in schedule.configurations)
        self.packed_builder = PackedColumnContextBuilder(statistics, native.OBSERVATION_FIELDS, self.device)
        self.decode_order = torch.tensor(DECODE_GROUP_INDICES, device=self.device)
        self.tick_decoder = DecisionDecoder(model, configurations, compiled=False)
        self.tick_caches: dict[tuple[ActionRing, tuple[int, ...]], BlockRestartCache] = {}
        self.tick_graphs: dict[tuple[tuple[ActionRing, tuple[int, ...]], int, int], CapturedCall[None]] = {}
        self.current_layouts: dict[tuple[ActionRing, int], TickLayout] = {}
        self.tick_pools: dict[int, CapturePool] = {}
        self.reference_graphs: dict[tuple[tuple[int, ...], ...], CapturedCall[ReplayOutput]] = {}
        self.reference_forward_model: SelfPlayTransformer | None = None
        self.training_pool: CapturePool | None = None
        self.value_graphs: dict[tuple[tuple[int, ...], ...], CapturedCall[Tensor]] = {}
        self.queue_replay = (
            torch.compile(
                self.model.temporal.replay_window_queue_state,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False, "emulate_precision_casts": True},
            )
            if self.device.type == "cuda"
            else self.model.temporal.replay_window_queue_state
        )
        self.actor_graph: GraphedActorStep | None = None
        self.actor_clip_epsilon: float | None = None
        self.window_replay = (
            torch.compile(
                replay_windows,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False, "emulate_precision_casts": True},
            )
            if self.device.type == "cuda"
            else replay_windows
        )
        self.group_sizes = torch.tensor(model.codec.group_vocabs, device=self.device)
        self.device_wire_tables: tuple[Tensor, ...] = ()
        self._prepare_wire_tables()

    def admit_capture(self, key: object) -> None:
        if self.startup_finished:
            self.post_startup_captures += 1
            raise RuntimeError(f"CUDA graph capture after startup: {key}")
        self.capture_count += 1

    @torch.no_grad()
    def _prepare_wire_tables(self) -> None:
        tables = tuple(
            self.model.codec.semantic_values(name, torch.arange(size, device=self.device)).float()
            for name, size in zip(CONTROLLER_GROUP_NAMES, self.model.codec.group_vocabs, strict=True)
        )
        if self.device_wire_tables:
            for target, source in zip(self.device_wire_tables, tables, strict=True):
                target.copy_(source)
        else:
            self.device_wire_tables = tables

    @property
    def player_vocab_size(self) -> int:
        return self.model.cfg.player_vocab_size

    @property
    def max_delay(self) -> int:
        return self.tick_decoder.max_delay

    @property
    def max_opponent_queue(self) -> int:
        return self.model.critic.max_queue

    @property
    def condition_ranges(self) -> ConditioningRanges:
        return self.model.ranges

    def actor_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return self.model.actor_parameters()

    def critic_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return self.model.critic_parameters()

    def clear_caches(self) -> None:
        self.startup_finished = False
        self.tick_caches.clear()
        self.tick_graphs.clear()
        self.tick_pools.clear()
        self.current_layouts.clear()
        self.value_graphs.clear()
        self.reference_graphs.clear()
        self.reference_forward_model = None
        self.actor_graph = None
        self.training_pool = None

    def frozen_copy(self) -> LoopPolicy:
        model = copy.deepcopy(self.model).requires_grad_(False)
        model.zero_grad(set_to_none=True)
        return TransformerPolicy(model, self.schedule, self.statistics)

    def _validate_actions(self, actions: Tensor) -> None:
        if actions.dtype not in (torch.int32, torch.int64) or actions.shape[-1] != 4:
            raise ValueError("actions must contain integer controller factors")
        sizes = self.group_sizes
        if not bool(((actions >= 0) & (actions < sizes)).all()):
            raise ValueError("actions contain an invalid controller factor")
        valid_buttons = self.model.codec.button_valid_for_trigger
        if bool((~valid_buttons[actions[..., 3], actions[..., 0]]).any()):
            raise ValueError("actions contain buttons incompatible with their triggers")

    def _packed_context(self, inputs: tuple[Tensor, ...]) -> tuple[dict[str, Tensor], Tensor]:
        records, actions, sides, identities, lengths = inputs
        features = self.packed_builder(records, actions, sides, identities, lengths)
        length = records.shape[1]
        ego = actions.gather(2, sides[:, None, None, None].expand(-1, length, 1, ACTION_DIM)).squeeze(2)
        valid = torch.arange(length, device=self.device)[None] < lengths[:, None]
        return features, torch.where(valid[..., None], self.model.codec.quantize(ego), 0)

    def _decode_tensors(
        self,
        integers: Tensor,
        conditions: Tensor,
        prefix: Tensor,
        opponent: Tensor,
        hidden: Tensor,
        observed: Tensor,
        uniforms: Tensor,
        actions: Tensor | None,
        *,
        history: KVMemory,
        count: int,
        decoder: DecisionDecoder,
    ) -> PolicyEvaluation:
        delay = integers[:, DELAY].contiguous()
        replan = integers[:, REPLAN].contiguous()
        log_lambda = conditions[:, 0].contiguous()
        queue = prefix[:, : decoder.max_delay].contiguous()
        output = decoder(
            hidden,
            observed,
            queue,
            log_lambda,
            delay,
            replan,
            uniforms[:count],
            sampled_offsets=count,
            percentile=conditions[:, 2].contiguous(),
            history=history,
            sampled_actions=None if actions is None else actions[:, :count],
            validate=False,
        )
        condition = self.model.ranges.normalize(
            log_lambda, delay, replan, percentile=conditions[:, 2].contiguous(), validate=False
        )
        opponent_condition = self.model.ranges.normalize(
            conditions[:, 1].contiguous(),
            integers[:, OPP_DELAY].contiguous(),
            integers[:, OPP_REPLAN].contiguous(),
            percentile=conditions[:, 3].contiguous(),
            validate=False,
        )
        capacity = self.model.critic.max_queue
        features = CriticFeatures(
            hidden[:, -1].detach(),
            output.decoder_state.detach(),
            condition.detach(),
            opponent_condition.detach(),
            opponent[:, :capacity].contiguous(),
            integers[:, OPP_LENGTH].contiguous(),
        )
        log_distributions = []
        for group in DECODE_GROUP_INDICES:
            logs = output.log_distributions[group]
            padding = logs.new_full((hidden.shape[0], 4 - count, logs.shape[-1]), -torch.inf)
            padding[..., 0] = 0.0
            log_distributions.append(torch.cat((logs, padding), dim=1))
        return PolicyEvaluation(
            torch.nn.functional.pad(output.actions, (0, 0, 0, 4 - count)),
            torch.nn.functional.pad(
                output.log_probs.index_select(-1, self.decode_order), (0, 0, 0, 4 - count)
            ).flatten(1),
            tuple(log_distributions),
            features,
        )

    def retain_tick_layouts(self, ring: ActionRing, layouts: tuple[TickLayout, ...]) -> None:
        current = {(ring, (layout.buffer, len(layout.streams))) for layout in layouts}
        self.tick_caches = {
            key: cache for key, cache in self.tick_caches.items() if key[0] is not ring or key in current
        }
        self.tick_graphs = {
            key: graph for key, graph in self.tick_graphs.items() if key[0][0] is not ring or key[0] in current
        }
        buffers = {layout.buffer for layout in layouts}
        self.current_layouts = {
            key: layout for key, layout in self.current_layouts.items() if key[0] is not ring or key[1] in buffers
        }

    def tick_ready(self, layout: TickLayout, ring: ActionRing, *, clock: int) -> bool:
        if self.device.type != "cuda":
            return True
        key = ring, (layout.buffer, len(layout.streams))
        graph_key = key, (1 if clock % 128 == 0 else 2), (4 if clock % 4 == 0 else 2)
        return graph_key in self.tick_graphs

    @torch.no_grad()
    def sample_tick(
        self, states: TickInputs, rng: CounterRng, layout: TickLayout, ring: ActionRing, *, clock: int = 0
    ) -> None:
        if len(layout.streams) != len(states):
            raise ValueError("tick layout contains an unknown stream or row count")
        key = ring, (layout.buffer, len(states))
        layout_key = ring, layout.buffer
        previous_layout = self.current_layouts.get(layout_key)
        if previous_layout is not layout:
            if previous_layout is not None and clock % 128 and previous_layout.streams != layout.streams:
                raise ValueError("tick layout may change only at a block boundary")
            expected_streams = torch.tensor(layout.streams, device=self.device)
            expected_lanes = torch.tensor(layout.lanes, device=self.device)
            declared = states.tensor(states.table.integers)
            if bool((declared[:, STREAM] != expected_streams).any()):
                raise ValueError("rollout tick contains an unknown stream")
            if bool((declared[:, LANE] != expected_lanes).any()):
                raise ValueError("rollout tick metadata disagrees with its lane layout")
            self.current_layouts[layout_key] = layout
        cache = self.tick_caches.get(key)
        if cache is None:
            history_dtype = (
                torch.bfloat16
                if self.device.type == "cuda" and self.model.decoder_precision == "bf16"
                else torch.float32
            )
            cache = BlockRestartCache(
                self.model,
                len(states),
                self.device,
                dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
                history_dtype=history_dtype,
            )
            self.tick_caches[key] = cache
        meta = states.tensor(states.table.integers)
        restart = clock % 128 == 0
        enabled = self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=enabled, cache_enabled=False):
            if restart:
                features, observed = self._packed_context(states.packed(129))
                tokens = self.model.context_tokens(features, observed)
                lengths = meta[:, LENGTH] - 1
                positions = torch.arange(128, device=self.device)[None] - (128 - lengths[:, None])
                previous = tokens.gather(1, positions.clamp_min(0)[..., None].expand(-1, -1, tokens.shape[-1]))
                previous = torch.where((positions >= 0)[..., None], previous, 0)
                cache.restart(previous, lengths)
            appended = 1 if restart else 2
            inputs = (
                *states.packed(appended, tail=appended),
                meta,
                states.tensor(states.table.conditions),
                states.tensor(states.table.prefix),
                states.tensor(states.table.opponent),
                states.tensor(states.table.active),
                states.ids,
            )
            count = 4 if clock % 4 == 0 else 2
            graph_key = key, appended, count
            captured = self.tick_graphs.get(graph_key)
            if captured is None:
                static = tuple(value.clone() for value in inputs)

                def tick() -> None:
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=enabled, cache_enabled=False):
                        packed = static[:5]
                        if not restart:
                            # A staggered first episode can begin between block boundaries.
                            young = static[5][:, LENGTH] <= 2
                            cache.cache.positions.masked_fill_(young[:, None], -1)
                            cache.cache.next_position.copy_(
                                torch.where(young, static[5][:, LENGTH] - appended, cache.cache.next_position)
                            )
                            records, actions, sides, identities, lengths = packed
                            single = lengths == 1
                            records = torch.where(single[:, None, None], records.flip(1), records)
                            actions = torch.where(single[:, None, None, None], actions.flip(1), actions)
                            packed = (records, actions, sides, identities, torch.full_like(lengths, appended))
                        context, observed = self._packed_context(packed)
                        tokens = self.model.context_tokens(context, observed)
                        hidden = forward_tokens_with_kv_cache(self.model, tokens, cache.cache)
                        cache.frames_in_block.add_(appended)
                        # The cache consumes every observation. On a four-frame schedule
                        # no player can commit a plan on the intervening two-frame tick.
                        if count == 2 and self.four_frame_only:
                            return
                        result = self._decode_tensors(
                            static[5],
                            static[6],
                            static[7],
                            static[8],
                            hidden[:, -1:],
                            observed[:, -1],
                            self._tensor_action_uniforms(static[5], rng),
                            None,
                            history=cache.memory(),
                            count=count,
                            decoder=self.tick_decoder,
                        )
                        rows = static[5]
                        due = static[9] & (rows[:, CLOCK] % rows[:, REPLAN] == 0)
                        ring.commit(
                            rows,
                            due,
                            result.actions,
                            self.device_wire_actions(result.actions, validate=False),
                            count=count,
                        )
                        values = self.values(result.features, validate=False)
                        states.table.record_evaluation(static[10], result, values, static[9])

                if enabled:
                    self.admit_capture(("tick", graph_key))
                    operation = torch.compile(
                        tick, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
                    )
                    with prepared_shape_compilation(64):
                        captured = CapturedCall(
                            operation,
                            static,
                            (
                                *cache.cache.buffers(),
                                cache.frames_in_block,
                                ring.values,
                                ring.controllers,
                                ring.length_device,
                            ),
                            device=self.device,
                            pool=self.tick_pools.get(layout.buffer),
                        )
                    self.tick_graphs[graph_key] = captured
                else:
                    captured = None
            if captured is None:
                tick()
            else:
                captured(inputs)

    def _tensor_action_uniforms(self, meta: Tensor, rng: CounterRng) -> Tensor:
        offsets = meta[:, DELAY][None, None] + torch.arange(1, 5, device=self.device)[:, None, None]
        factors = torch.tensor(CODEC_FACTOR_INDICES, device=self.device)[None, :, None]
        return rng.tensor_uniform(
            3,
            meta[:, STREAM][None, None].expand(4, 4, -1),
            meta[:, EPISODE][None, None],
            meta[:, CLOCK][None, None] * 128 + offsets * 4 + factors,
        )

    def window_forward(self, inputs: tuple[Tensor, ...], *, grad: bool) -> ReplayOutput:
        with (
            torch.set_grad_enabled(grad),
            torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False
            ),
        ):
            context, observed = self._packed_context(inputs[:5])
            hidden = self.model(context, torch.zeros(len(observed), dtype=torch.long, device=self.device), observed)
        # Keep the trunk eager to meet the Torch 2.11 proxy precision limits.
        return self.window_replay(self.model, hidden, observed, ReplaySlots(*inputs[5:]), grad=grad)

    def reference_forward(self, inputs: tuple[Tensor, ...], windows_per_step: int, count: int) -> ReplayOutput:
        model = self.reference_forward_model
        if model is None:
            raise ValueError("reference forward model is not prepared")
        batches = []
        for start in range(0, len(inputs[0]), windows_per_step):
            end = start + windows_per_step
            with (
                torch.enable_grad(),
                torch.autocast(
                    self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False
                ),
            ):
                context, observed = self._packed_context(tuple(value[start:end] for value in inputs[:5]))
                hidden = model(context, torch.zeros(len(observed), dtype=torch.long, device=self.device), observed)
            parts = []
            for slot in range(0, inputs[5].shape[1], count):
                fields = tuple(
                    value[start:end].contiguous()
                    if name == "history_starts_WL"
                    else value[start:end, slot : slot + count].contiguous()
                    for name, value in zip(REPLAY_SLOT_NAMES, inputs[5:], strict=True)
                )
                with torch.enable_grad():
                    output = self.window_replay(model, hidden, observed, ReplaySlots(*fields), grad=True)
                parts.append(
                    ReplayOutput(
                        output.log_probs_WKF.detach(),
                        tuple(p.detach() for p in output.log_distributions),
                        output.factor_mask_WKF,
                        output.features.detached(),
                    )
                )
                del output
            batches.append(concatenate_replays(parts, 1))
        return concatenate_replays(batches, 0)

    @torch.no_grad()
    def evaluate_reference(self, batch: ReplayBatch, positions: Tensor, window_order: Tensor) -> ReplayOutput:
        if torch.is_inference_mode_enabled():
            raise ValueError("reference replay requires autograd metadata outside inference_mode")
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError("reference parameters must stay frozen")
        windows, slots = batch.rows.shape
        count = positions.shape[1] if positions.ndim == 2 else 0
        windows_per_step = window_order.shape[1] if window_order.ndim == 2 else 0
        if (
            windows_per_step < 1
            or window_order.dtype != torch.long
            or window_order.device != self.device
            or positions.shape != (windows, count)
            or not 1 <= count <= slots
            or positions.dtype != torch.long
            or positions.device != self.device
        ):
            raise ValueError("invalid reference actor shape")
        ordered_positions = positions.sort(-1).values
        if bool(((positions < 0) | (positions >= slots)).any()) or bool(
            (ordered_positions[:, 1:] == ordered_positions[:, :-1]).any()
        ):
            raise ValueError("reference positions must be distinct slots inside each window")
        order = window_order.flatten()
        live = order >= 0
        used = order[live]
        if bool(((order < -1) | (order >= windows)).any()) or len(used.unique()) != len(used):
            raise ValueError("reference window order must contain distinct windows or -1 padding")
        seen = torch.zeros(windows, dtype=torch.bool, device=self.device)
        seen[used] = True
        rest = torch.nonzero(~seen).flatten()
        tail = torch.nn.functional.pad(rest, (0, (-len(rest)) % windows_per_step), value=-1)
        order = torch.cat((order, tail))
        live = order >= 0
        window_inverse = torch.empty(windows, device=self.device, dtype=torch.long)
        window_inverse[order[live]] = torch.arange(windows, device=self.device)
        priority = (torch.arange(slots, device=self.device)[None] + count).expand(windows, -1).clone()
        priority.scatter_(1, positions, torch.arange(count, device=self.device)[None].expand_as(positions))
        permutation = priority.argsort(-1)
        inverse = permutation.argsort(-1)
        padded_slots = math.ceil(slots / count) * count
        permutation = torch.nn.functional.pad(permutation, (0, padded_slots - slots))
        padded_windows = len(order)
        packed = batch.take(order, permutation, live)
        packed = dataclasses.replace(
            packed,
            slots=dataclasses.replace(
                packed.slots,
                valid_WK=packed.slots.valid_WK & (torch.arange(padded_slots, device=self.device) < slots),
            ),
        )
        inputs = packed.inputs()
        if self.reference_forward_model is None:
            # Torch 2.11.0 BF16 forwards with frozen parameter metadata fail
            # the proxy KL gate. A read-only copy matches the actor's autograd
            # arithmetic. It has no optimizer or backward; the stored reference
            # stays frozen and every score is detached.
            self.reference_forward_model = copy.deepcopy(self.model).requires_grad_(True)
            self.reference_forward_model.percentile_head.requires_grad_(False)
            self.reference_forward_model.value_head.requires_grad_(False)
        if self.device.type == "cpu":
            output = take_replay_windows(self.reference_forward(inputs, windows_per_step, count), live)
        else:
            chunks = []
            for start in range(0, padded_windows, windows_per_step):
                part = tuple(value[start : start + windows_per_step] for value in inputs)
                key = ((windows_per_step, count), *(tuple(value.shape) for value in part))
                captured = self.reference_graphs.get(key)
                if captured is None:
                    self.admit_capture(("reference", key))
                    static = tuple(value.clone() for value in part)
                    with prepared_shape_compilation(64):
                        captured = CapturedCall(
                            lambda static=static: self.reference_forward(static, windows_per_step, count),
                            static,
                            device=self.device,
                            pool=self.training_pool,
                        )
                    self.reference_graphs[key] = captured
                chunks.append(take_replay_windows(captured(part), live[start : start + windows_per_step]))
            output = concatenate_replays(chunks, 0)

        def reorder(value: Tensor) -> Tensor:
            index = inverse.reshape(windows, slots, *([1] * (value.ndim - 2)))
            return value[window_inverse].gather(1, index.expand(windows, slots, *value.shape[2:]))

        return ReplayOutput(
            reorder(output.log_probs_WKF),
            tuple(reorder(p) for p in output.log_distributions),
            reorder(output.factor_mask_WKF),
            ReplayCriticFeatures(
                *(reorder(getattr(output.features, field.name)) for field in dataclasses.fields(output.features))
            ),
        )

    def value_forward(self, inputs: tuple[Tensor, ...]) -> Tensor:
        slots = ReplaySlots(*inputs[5:])
        valid = slots.valid_WK
        positions = torch.where(valid, slots.positions_WK, 0)
        delay = torch.where(valid, slots.delay_WK, 0)
        condition = torch.where(valid[..., None], slots.condition_WK4, 0)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False
        ):
            context, observed = self._packed_context(inputs[:5])
            hidden = self.model(context, torch.zeros(len(observed), dtype=torch.long, device=self.device), observed)
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.model.decoder_precision == "bf16", cache_enabled=False
        ):
            state = self.queue_replay(
                hidden.float(), observed, positions, slots.history_starts_WL, slots.forced_queue_WKD4, delay, condition
            )
        rows = torch.arange(len(observed), device=self.device)[:, None]
        lengths = torch.where(valid, slots.opponent_lengths_WK, 0)
        opponent_queue = torch.where(
            (torch.arange(self.max_opponent_queue, device=self.device) < lengths[..., None])[..., None],
            slots.opponent_queue_WKQ4,
            0,
        )
        features = CriticFeatures(
            hidden[rows, positions].flatten(0, 1).detach(),
            state.flatten(0, 1).detach(),
            condition.flatten(0, 1),
            torch.where(valid[..., None], slots.opponent_condition_WK4, 0).flatten(0, 1),
            opponent_queue.flatten(0, 1),
            lengths.flatten(),
        )
        return self.values(features, validate=False).reshape(valid.shape)

    @torch.no_grad()
    def evaluate_values(self, batch: ReplayBatch) -> Tensor:
        inputs = batch.inputs()
        if self.device.type == "cpu":
            return self.value_forward(inputs)
        key = tuple(tuple(value.shape) for value in inputs)
        captured = self.value_graphs.get(key)
        if captured is None:
            self.admit_capture(("value", key))
            static = tuple(value.clone() for value in inputs)
            with prepared_shape_compilation(64):
                captured = CapturedCall(
                    lambda: self.value_forward(static), static, device=self.device, pool=self.training_pool
                )
            self.value_graphs[key] = captured
        return captured(inputs)

    def actor_step(
        self, batch: ReplayBatch, targets: ActorTargets, *, clip_epsilon: float
    ) -> tuple[ActorLoss, ReplayOutput]:
        inputs = batch.inputs()
        if self.device.type == "cpu":
            self.model.zero_grad(set_to_none=True)
            output = self.window_forward(inputs, grad=True)
            result = actor_loss(output, self.replay_value_logits(output.features), targets, clip_epsilon=clip_epsilon)
            result.loss.backward()
            detached = ReplayOutput(
                output.log_probs_WKF.detach(),
                tuple(value.detach() for value in output.log_distributions),
                output.factor_mask_WKF,
                output.features.detached(),
            )
            return result, detached
        if self.actor_graph is not None and self.actor_clip_epsilon != clip_epsilon:
            raise ValueError("actor clip epsilon differs from the captured objective")
        if self.actor_graph is None:
            self.admit_capture(("actor", tuple(tuple(value.shape) for value in inputs)))
            with prepared_shape_compilation(64):
                self.actor_graph = GraphedActorStep(
                    lambda values: self.window_forward(values, grad=True),
                    self.replay_value_logits,
                    inputs,
                    targets,
                    self.actor_parameters(),
                    clip_epsilon=clip_epsilon,
                    pool=self.training_pool,
                )
            self.actor_clip_epsilon = clip_epsilon
        return self.actor_graph.backward(inputs, targets), self.actor_graph.evaluation()

    def value_logits(self, features: CriticFeatures, *, validate: bool = True) -> Tensor:
        return self.model.critic_logits(
            features.trunk,
            features.decoder,
            features.condition,
            features.opponent_condition,
            features.opponent_queue,
            features.opponent_lengths,
            validate=validate,
        )

    def values(self, features: CriticFeatures, *, validate: bool = True) -> Tensor:
        return self.model.self_play_value(
            features.trunk,
            features.decoder,
            features.condition,
            features.opponent_condition,
            features.opponent_queue,
            features.opponent_lengths,
            validate=validate,
        )

    def replay_value_logits(self, features: ReplayCriticFeatures) -> Tensor | None:
        """Score HL-Gauss decisions for the shared-model value loss."""
        if self.model.critic_kind == "residual_scalar":
            return None
        return replay_critic_logits(self.model, features, fixed_critic=True, validate=False)

    def device_wire_actions(self, indices: Tensor, *, validate: bool = True) -> Tensor:
        if validate:
            if indices.device != self.device:
                raise ValueError("controller factors must use the policy device")
            self._validate_actions(indices)
        tables = self.device_wire_tables
        result = torch.empty(*indices.shape[:-1], ACTION_DIM, device=indices.device, dtype=torch.float32)
        result[..., :2] = tables[1][indices[..., 1]]
        result[..., 2:4] = tables[2][indices[..., 2]]
        result[..., 4:6] = tables[3][indices[..., 3]]
        result[..., 6:] = tables[0][indices[..., 0]]
        return result


def decision_batch(table: DenseRollout, ids: Tensor) -> DecisionBatch:
    if not len(ids):
        raise ValueError("rollout has no learner decisions")
    meta = table.integers[ids]
    delay, replan = meta[:, DELAY].contiguous(), meta[:, REPLAN].contiguous()
    remaining = table.remaining[ids]
    remaining = torch.where(remaining < 0, delay + replan, remaining)
    return DecisionBatch(
        observation_frame_J=meta[:, CLOCK].contiguous(),
        decision_frame_J=meta[:, CLOCK].contiguous(),
        sampled_indices_JF=table.actions[ids][..., DECODE_GROUP_INDICES].flatten(1),
        committed_prefix_JD4=table.prefix[ids][..., DECODE_GROUP_INDICES],
        behavior_log_probs_JF=table.behavior[ids],
        executed_factors_JF=executed_factor_mask(delay, replan, remaining),
        duration_J=table.duration[ids],
        bootstrap_mask_J=~table.terminal[ids],
        trace_mask_J=~table.boundary[ids],
        kl_coefficient_J=table.coefficients[ids],
        delay_J=delay,
        replan_J=replan,
        policy_version_J=meta[:, UPDATE].contiguous(),
        episode_id_J=meta[:, EPISODE].contiguous(),
        segment_id_J=meta[:, EPISODE].contiguous(),
    )
