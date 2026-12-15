"""Native simulator shards, dual-buffer staging, and RolloutEngine."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import struct
import time
from collections.abc import Iterator
from collections.abc import Sequence
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Literal
from typing import Protocol
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from experiments.o65.policy import BLOCK
from experiments.o65.policy import CLOCK
from experiments.o65.policy import DELAY
from experiments.o65.policy import EPISODE
from experiments.o65.policy import LANE
from experiments.o65.policy import LENGTH
from experiments.o65.policy import NATIVE_COLUMN_LAYOUT
from experiments.o65.policy import OPP_LENGTH
from experiments.o65.policy import REPLAN
from experiments.o65.policy import SIDE
from experiments.o65.policy import START
from experiments.o65.policy import UPDATE
from experiments.o65.policy import ActionRing
from experiments.o65.policy import DenseRollout
from experiments.o65.policy import DeviceFrameBlock
from experiments.o65.policy import FrameStore
from experiments.o65.policy import LoopPolicy
from experiments.o65.policy import ShardFrames
from experiments.o65.policy import TickInputs
from experiments.o65.policy import TickLayout
from experiments.o65.policy import TransformerPolicy
from experiments.o65.sampling import Episode
from experiments.o65.sampling import EpisodeSampler
from hal.sim import native
from hal.sim import native_shard
from hal.sim.inputs import native_controller_readback
from hal.sim.native_shard import NativeShard
from hal.wire import ACTION_DIM

if TYPE_CHECKING:
    from experiments.o65.tracing import MatchTracer


class SimulatorShard(Protocol):
    """Return borrowed shard frames through the first active episode end."""

    @property
    def match_ids(self) -> tuple[int, ...]: ...
    def step(self, inputs: Tensor, active: NDArray[np.bool_]) -> tuple[ShardFrames, ...]: ...
    def reset(self, lane: int, episode: Episode) -> ShardFrames: ...
    def save(self) -> bytes: ...
    def restore(self, state: bytes) -> None: ...


@dataclasses.dataclass(frozen=True, slots=True)
class ShardTiming:
    started: float
    wall: float
    simulator: float
    packing: float
    input_wait: float
    other: float


@dataclasses.dataclass(frozen=True, slots=True)
class NativePoolSnapshot:
    match_ids: tuple[int, ...]
    max_frame: int
    states: tuple[native.NativeSnapshot, ...]


def encode_native_pool(snapshot: NativePoolSnapshot) -> bytes:
    header = json.dumps(
        {"format": "hal.o65.native_pool.v2", "matches": snapshot.match_ids, "max_frame": snapshot.max_frame}
    ).encode()
    states = tuple(native.encode_snapshot(state) for state in snapshot.states)
    return (
        struct.pack("<I", len(header)) + header + b"".join(struct.pack("<I", len(state)) + state for state in states)
    )


class NativeSimulatorShard:
    """Step native matches using pinned buffers for device transfers."""

    def __init__(
        self, data_dir: Path, match_ids: tuple[int, ...], *, cpu: int, device: torch.device, max_frame: int = 28800
    ) -> None:
        if not match_ids or len(set(match_ids)) != len(match_ids) or min(match_ids) < 0:
            raise ValueError("native shard needs distinct nonnegative match ids")
        self.match_ids = match_ids
        self.device = device
        self.max_frame = max_frame
        count = len(match_ids)
        pinned = device.type == "cuda"
        self._output = torch.zeros(count * native.FRAME_DTYPE.itemsize, dtype=torch.uint8, pin_memory=pinned)
        self._records = self._output.numpy().view(native.FRAME_DTYPE)
        self._step_input = torch.empty(2, count, 2, ACTION_DIM, dtype=torch.float32, pin_memory=pinned)
        self._observed = torch.empty(count, 2, ACTION_DIM, dtype=torch.float32, pin_memory=pinned)
        self._event: torch.cuda.Event | None = torch.cuda.Event() if pinned else None
        self._event_recorded = False
        self._device_block: DeviceFrameBlock | None = None
        self._device_frame = 128
        self.step_seconds = 0.0
        self.reset_seconds = 0.0
        self.stepped_frames = 0
        self.copied_bytes = 0
        self.timings: list[ShardTiming] = []
        self._configs = [native.NativeMatch(25, (native.NativePlayer(1, 1), native.NativePlayer(2, 22)), 0)] * count
        self.shard = NativeShard(data_dir, count, cpu=cpu, records=self._records)

    def _before_write(self) -> None:
        if self._event is not None and self._event_recorded:
            self._event.synchronize()
            self._event_recorded = False

    def _frames(self, frame: native.NativeFrameBatch) -> ShardFrames:
        if frame.records is None:
            raise ValueError("native rollout requires packed adapter records")
        columns = frame.records["columns"].copy()
        columns.flags.writeable = False
        observed = native_controller_readback(frame.applied_action)
        self._observed.copy_(torch.from_numpy(observed))
        if self._device_frame == 128:
            self._device_block = DeviceFrameBlock(
                torch.zeros(
                    128, len(self.match_ids), native.FRAME_DTYPE.itemsize, device=self.device, dtype=torch.uint8
                ),
                torch.zeros(128, len(self.match_ids), 2, ACTION_DIM, device=self.device),
            )
            self._device_frame = 0
        block = self._device_block
        if block is None:
            raise RuntimeError("native device frame storage was not allocated")
        packed = block.records[self._device_frame]
        actions = block.actions[self._device_frame]
        packed.copy_(self._output.reshape(len(self.match_ids), -1), non_blocking=True)
        actions.copy_(self._observed, non_blocking=True)
        if self._event is not None:
            self._event.record(torch.cuda.current_stream(self.device))
            self._event_recorded = True
            self.copied_bytes += self._output.numel() + self._observed.numel() * self._observed.element_size()
        self._device_frame += 1
        return ShardFrames(
            packed, actions, columns, frame.reward.copy(), frame.terminated.copy(), frame.truncated.copy(), observed
        )

    def step(self, inputs: Tensor, active: NDArray[np.bool_]) -> tuple[ShardFrames, ...]:
        started = time.perf_counter()
        simulator = packing = 0.0
        source = inputs
        if (
            source.dtype != torch.float32
            or source.ndim != 4
            or source.shape[1:] != (len(self.match_ids), 2, ACTION_DIM)
            or not len(source)
        ):
            raise ValueError("native step needs float32 [frames, lanes, 2, ACTION_DIM]")
        if active.shape != (len(self.match_ids),) or active.dtype != np.bool_:
            raise ValueError("native active mask must be bool [lanes]")
        if self._step_input.shape[0] < len(source):
            self._step_input = torch.empty(source.shape, dtype=torch.float32, pin_memory=self.device.type == "cuda")
        waiting = time.perf_counter()
        self._step_input[: len(source)].copy_(source)
        input_wait = time.perf_counter() - waiting
        rows = []
        for actions in self._step_input[: len(source)]:
            self._before_write()
            frame = self.shard.step(actions.numpy(), active).result()
            simulator += self.shard.last_step_seconds
            packing_started = time.perf_counter()
            rows.append(self._frames(frame))
            packing += time.perf_counter() - packing_started
            if ((frame.terminated | frame.truncated) & active).any():
                break
        elapsed = time.perf_counter() - started
        self.step_seconds += elapsed
        self.timings.append(
            ShardTiming(started, elapsed, simulator, packing, input_wait, elapsed - simulator - packing - input_wait)
        )
        return tuple(rows)

    def reset(self, lane: int, episode: Episode) -> ShardFrames:
        started = time.perf_counter()
        if type(lane) is not int or not 0 <= lane < len(self.match_ids):
            raise ValueError("native reset lane is out of range")
        left, right = episode.players
        if left.stocks != right.stocks:
            raise ValueError("native reset does not support unequal starting stocks")
        if any(p.percent != int(p.percent) for p in episode.players):
            raise ValueError("native reset requires integer starting percents")
        config = native.NativeMatch(
            episode.stage,
            (
                native.NativePlayer(1, left.character, start_percent=int(left.percent)),
                native.NativePlayer(2, right.character, start_percent=int(right.percent)),
            ),
            episode.seed,
            max_frame=self.max_frame,
            stocks=left.stocks,
        )
        self._configs[lane] = config
        mask = np.arange(len(self.match_ids)) == lane
        self._before_write()
        frame = self.shard.reset(self._configs, mask).result()
        result = self._frames(frame)
        self.reset_seconds += time.perf_counter() - started
        return result

    def capture(self) -> Future[tuple[native.NativeSnapshot, ...]]:
        return self.shard.capture_many(tuple(range(len(self.match_ids))))

    def save(self) -> bytes:
        return encode_native_pool(NativePoolSnapshot(self.match_ids, self.max_frame, self.capture().result()))

    def restore(self, state: bytes) -> None:
        if len(state) < 4:
            raise ValueError("truncated native pool snapshot")
        length = struct.unpack_from("<I", state)[0]
        at = 4 + length
        expected = {"format": "hal.o65.native_pool.v2", "matches": list(self.match_ids), "max_frame": self.max_frame}
        if json.loads(state[4:at]) != expected:
            raise ValueError("native pool snapshot identity mismatch")
        states = []
        for _ in self.match_ids:
            if at + 4 > len(state):
                raise ValueError("truncated native pool snapshot")
            size = struct.unpack_from("<I", state, at)[0]
            at += 4
            if at + size > len(state):
                raise ValueError("truncated native pool snapshot")
            states.append(state[at : at + size])
            at += size
        if at != len(state):
            raise ValueError("unexpected native pool snapshot bytes")
        self._before_write()
        self.shard.restore_many(tuple(range(len(self.match_ids))), states).result()

    def close(self) -> None:
        try:
            self._before_write()
        finally:
            self.shard.close()


def _step_shard(shard: SimulatorShard, inputs: Tensor, active: NDArray[np.bool_]) -> tuple[ShardFrames, ...]:
    return shard.step(inputs, active)


@dataclasses.dataclass(frozen=True, slots=True)
class RolloutBuffer:
    index: int
    shards: tuple[SimulatorShard, ...]
    lanes: NDArray[np.int64]
    stream: torch.cuda.Stream | None


@dataclasses.dataclass(frozen=True, slots=True)
class BufferTiming:
    buffer: int
    started: float
    input_copy_submit: float
    input_event_wait: float
    output_reuse_wait: float
    worker_wait: float
    output_copy_submit: float


class BufferStaging:
    def __init__(self, lanes: int, device: torch.device) -> None:
        pinned = device.type == "cuda"
        self.inputs = torch.empty(2, lanes, 2, ACTION_DIM, dtype=torch.float32, pin_memory=pinned)
        self.output = torch.zeros(2, lanes, native_shard.STAGING_DTYPE.itemsize, dtype=torch.uint8, pin_memory=pinned)
        self.host_inputs = self.inputs.numpy()
        self.host_output = self.output.numpy().view(native_shard.STAGING_DTYPE).reshape(2, lanes)
        self.device_output = torch.empty(self.output.shape, dtype=torch.uint8, device=device)
        self.ready: Future[None] = Future()
        self.ready.set_result(None)
        self.input_copied = torch.cuda.Event() if pinned else None
        self.output_copied = torch.cuda.Event() if pinned else None
        self.output_pending = False
        self.started = 0.0
        self.input_copy_submit = 0.0
        self.input_event_wait = 0.0
        self.output_reuse_wait = 0.0

    def release_inputs(self) -> None:
        if self.ready.done():
            return
        started = time.perf_counter()
        if self.input_copied is not None:
            self.input_copied.synchronize()
        self.ready.set_result(None)
        self.input_event_wait = time.perf_counter() - started


type PendingStep = tuple[
    RolloutBuffer, SimulatorShard, Future[native_shard.PackedStep] | Future[tuple[ShardFrames, ...]]
]


@dataclasses.dataclass(slots=True)
class MatchState:
    episode: Episode
    episode_start: int
    end_clock: int | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class EpisodeResult:
    match: int
    episode: Episode
    duration: int
    returns: tuple[float, float]
    timeout: bool
    stocks: tuple[int, int] | None


@dataclasses.dataclass(frozen=True, slots=True)
class Rollout:
    """Retain group tensors until the next collection from that group."""

    table: DenseRollout
    ids: Tensor
    group: int
    update: int
    frames: int
    resets: int
    timeouts: int
    elapsed: float
    results: tuple[EpisodeResult, ...]
    idle_frames: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class PoolMatchSnapshot:
    match: int
    episode: Episode
    episode_start: int
    history_start: int
    history_length: int
    returns: tuple[float, float]
    end_clock: int | None


@dataclasses.dataclass(frozen=True, slots=True)
class PoolGroupSnapshot:
    fields: tuple[str, ...]
    records: Tensor
    actions: Tensor
    rewards: Tensor
    flags: Tensor
    queue: Tensor
    head: Tensor
    length: Tensor
    matches: tuple[PoolMatchSnapshot, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class PoolSnapshot:
    format: str
    groups: tuple[PoolGroupSnapshot, ...]


def opponent_slots(lanes: int) -> tuple[int | None, ...]:
    """Spread 12:12:12:12 anchors over 64 lanes; sub-four test shards use self-play.

    Self-play lanes train both players, so 16 self-play and 48 anchor lanes give
    the student 40% self-play and 60% anchor decisions. Shards above four lanes
    keep at least one self-play lane; a four-lane shard holds one lane per slot.
    """
    if type(lanes) is not int or lanes < 1:
        raise ValueError("shard lanes must be positive")
    if lanes < 4:
        return (None,) * lanes
    count = max(1, min((lanes - 1) // 4, round(lanes * 3 / 16)))
    roles: list[int | None] = [None] * lanes
    anchors = [slot for _ in range(count) for slot in range(4)]
    for index, slot in enumerate(anchors):
        roles[(2 * index + 1) * lanes // (2 * len(anchors))] = slot
    return tuple(roles)


def reference_slots(lanes: int) -> tuple[int, ...]:
    return (0,) * lanes


def self_play_heavy_opponent_slots(lanes: int) -> tuple[int | None, ...]:
    """Spread the historical 4:2:2:2 anchors over 64 lanes."""
    if type(lanes) is not int or lanes < 1:
        raise ValueError("shard lanes must be positive")
    counts = (max(1, round(lanes / 16)), *(max(1, round(lanes / 32)) for _ in range(3)))
    if lanes < 4:
        return (None,) * lanes
    roles: list[int | None] = [None] * lanes
    anchors = [slot for slot, count in enumerate(counts) for _ in range(count)]
    for index, slot in enumerate(anchors):
        roles[(2 * index + 1) * lanes // (2 * len(anchors))] = slot
    return tuple(roles)


def group_opponents(shards: int, lanes: int) -> tuple[int, ...]:
    """Group the four frozen policies into quarters without changing logical match IDs."""
    if shards < 4 or shards % 4 or lanes < 4:
        raise ValueError("opponent grouping requires four equal sets of shards")
    roles = self_play_heavy_opponent_slots(lanes) * shards
    live = iter(i for i, role in enumerate(roles) if role is None)
    quarter = len(roles) // 4
    result: list[int] = []
    for slot in range(4):
        frozen = [i for i, role in enumerate(roles) if role == slot]
        if len(frozen) > quarter:
            raise ValueError("too many frozen opponents for one quarter")
        result.extend(frozen)
        result.extend(next(live) for _ in range(quarter - len(frozen)))
    return tuple(result)


def concatenate_shard_frames(frames: Sequence[ShardFrames]) -> ShardFrames:
    if not frames:
        raise ValueError("shard frames must be nonempty")
    if len(frames) == 1:
        return frames[0]
    columns = np.concatenate([batch.columns for batch in frames], axis=0)
    columns.flags.writeable = False
    return ShardFrames(
        torch.cat([batch.records for batch in frames], dim=0),
        torch.cat([batch.actions for batch in frames], dim=0),
        columns,
        np.concatenate([batch.rewards for batch in frames], axis=0),
        np.concatenate([batch.terminal for batch in frames], axis=0),
        np.concatenate([batch.timeout for batch in frames], axis=0),
        np.concatenate([batch.host_actions for batch in frames], axis=0),
    )


class RolloutEngine:
    def __init__(
        self,
        groups: tuple[tuple[SimulatorShard, ...], ...],
        policy: LoopPolicy,
        sampler: EpisodeSampler,
        anchors: dict[int, LoopPolicy],
        *,
        lane_layout: Literal["anchor_heavy", "self_play_heavy", "reference_only"] = "anchor_heavy",
        grouped_opponents: bool = False,
    ) -> None:
        if not groups or any(not group or any(not shard.match_ids for shard in group) for group in groups):
            raise ValueError("rollout groups and shards must be nonempty")
        ids = [match for group in groups for shard in group for match in shard.match_ids]
        if not ids or len(set(ids)) != len(ids) or min(ids) < 0:
            raise ValueError("logical match ids must be nonempty, nonnegative, and globally unique")
        if 0 not in anchors:
            raise ValueError("anchor zero must be the frozen reference")
        student_parameters = {id(parameter) for parameter in policy.model.parameters()}
        self.learner_slots: tuple[int, ...] = ()
        for anchor in anchors.values():
            if any(parameter.requires_grad for parameter in anchor.model.parameters()) or any(
                id(parameter) in student_parameters for parameter in anchor.model.parameters()
            ):
                raise ValueError("anchors must be frozen and have independent parameters")
        self.groups = groups
        self.match_tracer: MatchTracer | None = None
        self.policy = policy
        self.sampler = sampler
        self.configurations = sampler.schedule.configurations
        self.anchors = anchors
        self.tick_layouts: dict[tuple[int, int | None], TickLayout] = {}
        self.group_layouts: list[dict[tuple[int, int | None], TickLayout]] = [{} for _ in groups]
        self.layout_anchors: list[tuple[int, ...]] = [() for _ in groups]
        self.clocks = [0] * len(groups)
        self.cursor = 0
        self.matches: dict[int, MatchState] = {}
        self._initialized = False
        self.staggering = False
        self.completed_update = -1
        self.results: list[EpisodeResult] = []
        self.group_matches = tuple(tuple(match for shard in group for match in shard.match_ids) for group in groups)
        capacity = max(t.delay + t.replan for t in sampler.schedule.configurations)
        neutral_wire = policy.device_wire_actions(torch.zeros(1, 4, dtype=torch.long, device=policy.device))[0]
        self.rings = tuple(
            ActionRing(len(matches), capacity, policy.device, neutral_controller=neutral_wire)
            for matches in self.group_matches
        )
        if lane_layout not in ("anchor_heavy", "self_play_heavy", "reference_only"):
            raise ValueError("unsupported lane layout")
        self.lane_layout = lane_layout
        layout = {
            "anchor_heavy": opponent_slots,
            "self_play_heavy": self_play_heavy_opponent_slots,
            "reference_only": reference_slots,
        }[lane_layout]
        self.lane_roles = {
            match: role
            for group in groups
            for shard in group
            for match, role in zip(shard.match_ids, layout(len(shard.match_ids)), strict=True)
        }
        if grouped_opponents:
            lanes = len(groups[0][0].match_ids)
            if lane_layout != "self_play_heavy" or any(
                len(shard.match_ids) != lanes for group in groups for shard in group
            ):
                raise ValueError("opponent grouping requires equal self-play-heavy shards")
            # Physical lanes have moved. The original lane still determines the opponent and seed.
            roles = self_play_heavy_opponent_slots(lanes)
            self.lane_roles = {match: roles[match % lanes] for match in ids}
        self.locations = {
            match: (group, lane)
            for group, matches in enumerate(self.group_matches)
            for lane, match in enumerate(matches)
        }
        self.shard_lanes = {
            id(shard): np.array([self.locations[match][1] for match in shard.match_ids], dtype=np.int64)
            for group in groups
            for shard in group
        }
        self.device_lanes = {key: torch.from_numpy(lanes).to(policy.device) for key, lanes in self.shard_lanes.items()}
        self.buffer_device_lanes: dict[int, Tensor] = {}
        self.staging: dict[int, BufferStaging] = {}
        self.transfer_timings: list[BufferTiming] = []
        self.profile_update: int | None = None
        self.sample_timings: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        buffers: list[tuple[RolloutBuffer, ...]] = []
        streams: dict[int, torch.cuda.Stream | None] = {}
        for shards in groups:
            split = (len(shards) + 1) // 2
            prepared: list[RolloutBuffer] = []
            for index, half in enumerate((shards[:split], shards[split:])):
                if not half:
                    continue
                lanes = np.concatenate([self.shard_lanes[id(shard)] for shard in half])
                lanes.flags.writeable = False
                if index not in streams:
                    streams[index] = torch.cuda.Stream(device=policy.device) if policy.device.type == "cuda" else None
                stream = streams[index]
                buffer = RolloutBuffer(index, half, lanes, stream)
                prepared.append(buffer)
                if all(isinstance(shard, NativeSimulatorShard) for shard in half):
                    self.staging[id(buffer)] = BufferStaging(len(lanes), policy.device)
                elif any(isinstance(shard, NativeSimulatorShard) for shard in half):
                    raise ValueError("a rollout buffer cannot mix native and test shards")
                self.buffer_device_lanes[id(buffer)] = torch.from_numpy(lanes.copy()).to(policy.device)
            buffers.append(tuple(prepared))
        self.buffers = tuple(buffers)
        self.group_slots: list[dict[tuple[int, int | None], Tensor]] = [{} for _ in groups]
        self.stores: list[FrameStore | None] = [None] * len(groups)
        self.dense_meta = [
            torch.zeros(2 * len(ids), 18, dtype=torch.long, device=policy.device) for ids in self.group_matches
        ]
        self.dense_logs = [torch.zeros(2 * len(ids), 4, device=policy.device) for ids in self.group_matches]
        self.stops = [torch.zeros(len(ids), dtype=torch.long, device=policy.device) for ids in self.group_matches]
        self.episode_clocks = [torch.zeros_like(value) for value in self.stops]
        self.observed_clocks = [torch.zeros_like(value) for value in self.stops]
        self.active = [torch.ones(len(ids), dtype=torch.bool, device=policy.device) for ids in self.group_matches]
        self.live_host = [np.ones(len(ids), dtype=np.bool_) for ids in self.group_matches]
        self.assignments = [np.full(2 * len(ids), -1, dtype=np.int64) for ids in self.group_matches]
        self.owners = [
            torch.full((2 * len(ids),), -1, dtype=torch.long, device=policy.device) for ids in self.group_matches
        ]
        self.tables: list[DenseRollout | None] = [None] * len(groups)
        self.episode_returns = [torch.zeros(len(ids), 2, device=policy.device) for ids in self.group_matches]

    def snapshot(self) -> PoolSnapshot:
        groups = []
        for group_id, matches in enumerate(self.group_matches):
            store = self.stores[group_id]
            if store is None:
                raise ValueError("pool has no frame storage")
            lengths = (self.observed_clocks[group_id] - self.episode_clocks[group_id] + 1).clamp_max(129)
            time_grid = torch.arange(129, device=self.policy.device)[:, None]
            valid = time_grid < lengths[None]
            positions = torch.where(valid, self.stops[group_id][None] - lengths[None] + time_grid, 0)
            lanes = torch.arange(len(matches), device=self.policy.device)[None]
            packed = []
            for source in (store.records, store.actions, store.rewards, store.flags):
                mask = valid.reshape(*valid.shape, *([1] * (source.ndim - 2)))
                packed.append(torch.where(mask, source[positions, lanes], source.new_zeros(())).cpu())
            retained = lengths.cpu().tolist()
            starts = (self.observed_clocks[group_id] - lengths + 1).cpu().tolist()
            returns = self.episode_returns[group_id].cpu().tolist()
            metadata = tuple(
                PoolMatchSnapshot(
                    match,
                    self.matches[match].episode,
                    self.matches[match].episode_start,
                    starts[lane],
                    retained[lane],
                    (returns[lane][0], returns[lane][1]),
                    self.matches[match].end_clock,
                )
                for lane, match in enumerate(matches)
            )
            ring = self.rings[group_id]
            groups.append(
                PoolGroupSnapshot(
                    fields=native.OBSERVATION_FIELDS,
                    records=packed[0],
                    actions=packed[1],
                    rewards=packed[2],
                    flags=packed[3],
                    queue=ring.values.to(device="cpu", copy=True),
                    head=ring.head.to(device="cpu", copy=True),
                    length=ring.length_device.to(device="cpu", copy=True),
                    matches=metadata,
                )
            )
        return PoolSnapshot("hal.o65.rollout_pool.v4", tuple(groups))

    def restore_pool(self, snapshot: PoolSnapshot) -> None:
        if not isinstance(snapshot, PoolSnapshot) or snapshot.format != "hal.o65.rollout_pool.v4":
            raise ValueError("unsupported rollout pool snapshot identity")
        if len(snapshot.groups) != len(self.groups):
            raise ValueError("rollout pool topology mismatch")
        restored: dict[int, MatchState] = {}
        for group_id, (saved, ids) in enumerate(zip(snapshot.groups, self.group_matches, strict=True)):
            if tuple(match.match for match in saved.matches) != ids or saved.fields != native.OBSERVATION_FIELDS:
                raise ValueError("rollout pool match or schema mismatch")
            store = FrameStore(129, len(ids), self.policy.device)
            ring = self.rings[group_id]
            pairs = (
                (store.records, saved.records),
                (store.actions, saved.actions),
                (store.rewards, saved.rewards),
                (store.flags, saved.flags),
                (ring.values, saved.queue),
                (ring.head, saved.head),
                (ring.length_device, saved.length),
            )
            for target, source in pairs:
                if target.shape != source.shape or target.dtype != source.dtype:
                    raise ValueError("rollout pool tensor schema mismatch")
                target.copy_(source)
            if bool(((saved.head < 0) | (saved.head >= ring.capacity)).any()) or bool(
                ((saved.length < 0) | (saved.length > ring.capacity)).any()
            ):
                raise ValueError("invalid rollout pool queues")
            ring.controllers.copy_(self.policy.device_wire_actions(ring.values))
            for lane, match in enumerate(saved.matches):
                if not 1 <= match.history_length <= 129 or match.history_start < match.episode_start:
                    raise ValueError("invalid rollout pool history span")
                if sorted(p.anchor for p in match.episode.players if p.anchor is not None) != (
                    [] if self.lane_roles[match.match] is None else [self.lane_roles[match.match]]
                ):
                    raise ValueError("checkpoint episode disagrees with its fixed opponent slot")
                restored[match.match] = MatchState(match.episode, match.episode_start, match.end_clock)
                self._publish_episode(group_id, lane, match.match, 0, match.episode, match.episode_start)
                self.stops[group_id][lane] = match.history_length
                self.observed_clocks[group_id][lane] = match.history_start + match.history_length - 1
                self.active[group_id][lane] = match.end_clock is None
                self.live_host[group_id][lane] = match.end_clock is None
                self.episode_returns[group_id][lane] = torch.tensor(match.returns, device=self.policy.device)
            store.lengths.copy_(self.stops[group_id])
            self.stores[group_id] = store
        self.matches = restored
        self.tables = [None] * len(self.groups)
        for policy in (self.policy, *self.anchors.values()):
            policy.clear_caches()

    def initialize(self) -> None:
        if self._initialized:
            raise ValueError("pool is already initialized")
        for group in self.groups:
            for shard in group:
                for lane, match in enumerate(shard.match_ids):
                    self._reset(shard, lane, match, 0, 0)
        self._initialized = True

    def stagger_starts(self, maximum: int) -> tuple[int, ...]:
        """Wait before each initial episode so its age at the common end is uniform."""
        if not self._initialized or self.staggering or any(self.clocks) or self.completed_update != -1:
            raise ValueError("head start requires a fresh initialized pool")
        if type(maximum) is not int or maximum < 1:
            raise ValueError("head start maximum must be a positive integer")
        self.staggering = True
        count = self.sampler.schedule.rollout_frames
        end = math.ceil(maximum / count) * count
        offsets = []
        for group, shards in enumerate(self.groups):
            store = FrameStore(2, len(self.group_matches[group]), self.policy.device)
            previous = self.stores[group]
            if previous is None:
                raise ValueError("pool has no initial frame storage")
            for target, source in (
                (store.records, previous.records),
                (store.actions, previous.actions),
                (store.rewards, previous.rewards),
                (store.flags, previous.flags),
            ):
                target[0].copy_(source[0])
            self.stores[group] = store
            ring = self.rings[group]
            for shard in shards:
                odd = np.zeros(len(shard.match_ids), dtype=np.bool_)
                for lane, match in enumerate(shard.match_ids):
                    offset = int(self.sampler.rng.uniform("head_start", match, 0, 0) * (maximum + 1))
                    offsets.append(offset)
                    start = end - offset
                    at = self.locations[match][1]
                    state = self.matches[match]
                    state.episode_start = start
                    self._publish_episode(group, at, match, 0, state.episode, start)
                    ring.length_device[at] = torch.tensor(
                        [p.timing.delay + (-start) % p.timing.replan for p in state.episode.players],
                        device=self.policy.device,
                    )
                    odd[lane] = bool(start % 2)
                if odd.any():
                    neutral = ring.controllers[self.device_lanes[id(shard)], :, 0].unsqueeze(0)
                    frames = shard.step(neutral, odd)
                    if len(frames) != 1 or ((frames[0].terminal | frames[0].timeout) & odd).any():
                        raise ValueError("initial neutral head-start frame must remain live")
                    source = torch.from_numpy(np.flatnonzero(odd)).to(self.policy.device)
                    lanes = self.device_lanes[id(shard)][source]
                    store.write(torch.ones_like(lanes), lanes, frames[0], source)
                    self.stops[group][lanes] += 1
                    self.observed_clocks[group][lanes] += 1
                    ring.head[lanes] = 1
                    ring.length_device[lanes] -= 1
            self.active[group].zero_()
            self.live_host[group].fill(False)
        return tuple(offsets)

    def _reset(self, shard: SimulatorShard, lane: int, match: int, clock: int, number: int) -> None:
        if clock % 128:
            raise ValueError("episodes must start on a block boundary")
        episode = self.sampler.sample(match, number, self.lane_roles[match])
        for player in episode.players:
            if not 0 <= player.identity < self.policy.player_vocab_size:
                raise ValueError("episode identity is outside the checkpoint vocabulary")
            if player.timing not in self.configurations:
                raise ValueError("episode uses an unsupported decision configuration")
            low, high = self.policy.condition_ranges.log_lambda
            if not low <= player.log_lambda <= high:
                raise ValueError("episode conditioning is outside its declared range")
        group, at = self.locations[match]
        store = self.stores[group]
        if store is None:
            store = FrameStore(1, len(self.group_matches[group]), self.policy.device)
            self.stores[group] = store
        previous = self.matches.get(match)
        position = int(self.stops[group][at]) if previous is not None else 0
        if position >= len(store.records):
            raise ValueError("frame store capacity exhausted during reset")
        frame = shard.reset(lane, episode)
        if frame.terminal[lane] or frame.timeout[lane] or bool(frame.host_actions[lane].any()):
            raise ValueError("reset must return a live initial state with neutral applied inputs")
        store.write(
            torch.tensor([position], device=self.policy.device),
            torch.tensor([at], device=self.policy.device),
            frame,
            torch.tensor([lane], device=self.policy.device),
        )
        ring = self.rings[group]
        ring.reset(at, (episode.players[0].timing.delay, episode.players[1].timing.delay))
        self.matches[match] = MatchState(episode, clock)
        self._publish_episode(group, at, match, position, episode, clock)
        if self.match_tracer is not None:
            self.match_tracer.reset(match, episode, clock, frame, lane)

    def _publish_episode(
        self, group: int, lane: int, match: int, position: int, episode: Episode, episode_start: int
    ) -> None:
        rows = []
        for side, player in enumerate(episode.players):
            if not math.isfinite(player.percentile) or not 0.1 <= player.percentile <= 0.999:
                raise ValueError("episode percentile must be in [0.1, 0.999]")
            opponent = episode.players[1 - side]
            rows.append(
                [
                    2 * match + side,
                    match,
                    side,
                    episode_start,
                    0,
                    episode_start,
                    episode.number,
                    lane,
                    position,
                    1,
                    player.identity,
                    player.character,
                    episode.stage,
                    player.timing.delay,
                    player.timing.replan,
                    opponent.timing.delay,
                    opponent.timing.replan,
                    opponent.timing.delay,
                ]
            )
            self.assignments[group][2 * lane + side] = -1 if player.anchor is None else player.anchor
        at = slice(2 * lane, 2 * lane + 2)
        self.dense_meta[group][at] = torch.tensor(rows, device=self.policy.device)
        self.owners[group][at] = torch.from_numpy(self.assignments[group][at].copy()).to(self.policy.device)
        logs = tuple(player.log_lambda for player in episode.players)
        u = tuple(player.percentile for player in episode.players)
        self.dense_logs[group][at] = torch.tensor(((*logs, *u), (*logs[::-1], *u[::-1])), device=self.policy.device)
        self.stops[group][lane] = position + 1
        self.episode_clocks[group][lane] = episode_start
        self.observed_clocks[group][lane] = episode_start
        self.active[group][lane] = True
        self.live_host[group][lane] = True
        self.episode_returns[group][lane].zero_()

    def _dense_metadata(
        self, clock: int, update: int, *, bootstrap: bool = False, slots: Tensor | None = None
    ) -> Tensor:
        group = self.cursor
        if slots is None:
            meta = self.dense_meta[group].clone()
            observed = self.observed_clocks[group].repeat_interleave(2)
            episode_clocks = self.episode_clocks[group].repeat_interleave(2)
            stops = self.stops[group].repeat_interleave(2)
            opp_lengths = self.rings[group].length_device.flip(1).flatten()
        else:
            # Slice only the requested lanes so concurrent buffer streams never read
            # across each other's stops, clocks, or action-ring lengths.
            lanes = slots // 2
            opp_sides = 1 - (slots % 2)
            meta = self.dense_meta[group][slots].clone()
            observed = self.observed_clocks[group][lanes]
            episode_clocks = self.episode_clocks[group][lanes]
            stops = self.stops[group][lanes]
            opp_lengths = self.rings[group].length_device[lanes, opp_sides]
        clocks = observed if bootstrap else torch.full_like(observed, clock)
        block = ((clocks - int(bootstrap)) // 128) * 128
        start = torch.maximum(episode_clocks, block - 128)
        start = torch.maximum(start, clocks - 255)
        length = (observed - start + 1).clamp(1, 256)
        meta[:, CLOCK] = clocks
        meta[:, UPDATE] = update
        meta[:, BLOCK] = block
        meta[:, START] = stops - length
        meta[:, LENGTH] = length
        meta[:, OPP_LENGTH] = opp_lengths
        return meta

    def _stage_tick(
        self,
        clock: int,
        update: int,
        table: DenseRollout,
        pending: Tensor,
    ) -> Tensor:
        group = self.cursor
        players = len(self.dense_meta[group])
        tick = (clock - self.clocks[group]) // 2
        at = torch.arange(players, device=self.policy.device) + tick * players
        meta = self._dense_metadata(clock, update)
        table.integers[at] = meta
        if clock % 128 == 0:
            # Opponents change only at resets on block boundaries.
            table.opponent_anchor[tick * players : (tick + 64) * players].view(64, players).copy_(
                self.owners[group].reshape(-1, 2).flip(1).flatten()
            )
        table.age[at] = meta[:, CLOCK] - self.episode_clocks[group].repeat_interleave(2)
        table.remaining[at] = -1
        table.conditions[at] = self.dense_logs[group]
        table.coefficients[at] = self.dense_logs[group][:, 0].exp()
        ring = self.rings[group]
        lanes, sides = meta[:, LANE], meta[:, SIDE]
        offsets = torch.arange(24, device=self.policy.device)[None]
        queue = ring.read(lanes, sides, min(24, ring.capacity))
        queue = torch.nn.functional.pad(queue, (0, 0, 0, 24 - queue.shape[1]))
        table.prefix[at] = torch.where((offsets < meta[:, DELAY, None])[..., None], queue, 0)
        opponent = queue.reshape(-1, 2, 24, 4).flip(1).flatten(0, 1)
        table.opponent[at] = torch.where((offsets < meta[:, OPP_LENGTH, None])[..., None], opponent, 0)
        active = self.active[group].repeat_interleave(2)
        table.active[at] = active
        due = active & (clock % meta[:, REPLAN] == 0)
        table.queue_error.logical_or_((due & (ring.length_device.flatten() != meta[:, DELAY])).any())
        owners = self.owners[group]
        table.owner[at] = owners
        learner = owners < 0
        for slot in self.learner_slots:
            learner = learner | (owners == slot)
        table.valid[at] = due & learner
        previous = torch.where(pending >= 0, pending, torch.arange(players, device=self.policy.device))
        continuing = due & learner & (pending >= 0)
        table.following[previous] = torch.where(continuing, at, table.following[previous])
        pending.copy_(torch.where(due & learner, at, pending))
        anchor_ids = tuple(self.anchors)
        # Tick layouts depend only on immutable lane_roles and the set of anchor slots,
        # not per-episode anchor_side assignments. Rebuild only when anchors change.
        if clock % 128 == 0 and self.layout_anchors[group] != anchor_ids:
            self.layout_anchors[group] = anchor_ids
            self.tick_layouts.clear()
            self.group_slots[group].clear()
            logical = np.asarray(self.group_matches[group], dtype=np.int64).repeat(2) * 2 + np.tile(
                (0, 1), len(self.group_matches[group])
            )
            for buffer in self.buffers[group]:
                in_buffer = np.isin(np.arange(players) // 2, buffer.lanes)
                for owner in (-1, *anchor_ids):
                    # Both ports occupy slots; only the episode's owner writes queues.
                    owned = np.array(
                        [owner == -1 or self.lane_roles[match] == owner for match in self.group_matches[group]]
                    ).repeat(2)
                    selected = np.flatnonzero(in_buffer & owned)
                    if not len(selected):
                        continue
                    anchor = None if owner < 0 else int(owner)
                    key = buffer.index, anchor
                    self.group_slots[group][key] = torch.from_numpy(selected).to(self.policy.device)
                    self.tick_layouts[key] = TickLayout(
                        tuple(logical[selected].tolist()),
                        tuple((selected // 2).tolist()),
                        buffer.index,
                    )
            if self.policy.device.type == "cuda":
                layout_ready = torch.cuda.Event()
                layout_ready.record()
                layout_ready.synchronize()
            for owner, policy in ((None, self.policy), *self.anchors.items()):
                layouts = tuple(layout for (_, anchor), layout in self.tick_layouts.items() if anchor == owner)
                policy.retain_tick_layouts(ring, layouts)
        return at

    def _sample_buffer(
        self,
        buffer: RolloutBuffer,
        clock: int,
        table: DenseRollout,
        ids: Tensor,
    ) -> None:
        ring = self.rings[self.cursor]
        for key, layout in self.tick_layouts.items():
            buffer_index, anchor = key
            if buffer_index != buffer.index:
                continue
            policy = self.policy if anchor is None else self.anchors[anchor]
            selected = ids[self.group_slots[self.cursor][key]]
            owner = -1 if anchor is None else anchor
            enabled = self.owners[self.cursor][self.group_slots[self.cursor][key]] == owner
            rows = TickInputs(table, selected, enabled)
            if self.profile_update is None or self.profile_update != self.completed_update + 2 or self.staggering:
                policy.sample_tick(rows, self.sampler.rng, layout, ring, clock=clock)
                continue
            # Streams overlap. Durations include GPU contention and must not be summed as wall time.
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            policy.sample_tick(rows, self.sampler.rng, layout, ring, clock=clock)
            end.record()
            role = "student" if anchor is None else "anchor"
            tick = "prefill" if clock % 128 == 0 else "full" if clock % 4 == 0 else "half"
            self.sample_timings.append((f"buffer{buffer.index}_{role}_{tick}", start, end))

    def _tick_ready(self, buffer: RolloutBuffer, clock: int) -> bool:
        ring = self.rings[self.cursor]
        for (buffer_index, anchor), layout in self.tick_layouts.items():
            if buffer_index != buffer.index:
                continue
            policy = self.policy if anchor is None else self.anchors[anchor]
            if not policy.tick_ready(layout, ring, clock=clock):
                return False
        return True

    @contextlib.contextmanager
    def _host_transfers(self, buffers: tuple[RolloutBuffer, ...]) -> Iterator[None]:
        try:
            yield
            for buffer in buffers:
                staging = self.staging.get(id(buffer))
                if staging is not None:
                    staging.release_inputs()
        except BaseException as error:
            for buffer in buffers:
                staging = self.staging.get(id(buffer))
                if staging is not None and not staging.ready.done():
                    staging.ready.set_exception(error)
            raise

    def _submit_buffer(self, workers: ThreadPoolExecutor | None, buffer: RolloutBuffer) -> list[PendingStep]:
        pending: list[PendingStep] = []
        staging = self.staging.get(id(buffer))
        if staging is None:
            for shard in buffer.shards:
                active = self._active(shard)
                if active.any():
                    inputs = self._inputs(shard, 2)
                    if workers is not None and self.policy.device.type == "cpu":
                        future = workers.submit(_step_shard, shard, inputs, active)
                    else:
                        future: Future[tuple[ShardFrames, ...]] = Future()
                        future.set_result(shard.step(inputs, active))
                    pending.append((buffer, shard, future))
            return pending
        staging.started = time.perf_counter()
        if staging.output_pending and staging.output_copied is not None:
            staging.output_copied.synchronize()
        staging.output_reuse_wait = time.perf_counter() - staging.started
        staging.ready = Future()
        staging.output.zero_()
        copying_started = time.perf_counter()
        staging.inputs.copy_(self._controller_inputs(self.buffer_device_lanes[id(buffer)], 2), non_blocking=True)
        if staging.input_copied is not None:
            staging.input_copied.record()
        staging.input_copy_submit = time.perf_counter() - copying_started
        offset = 0
        for shard in buffer.shards:
            active = self._active(shard)
            stop = offset + len(shard.match_ids)
            if active.any():
                if not isinstance(shard, NativeSimulatorShard):
                    raise TypeError("native staging requires native shards")
                pending.append(
                    (
                        buffer,
                        shard,
                        shard.shard.step_packed(
                            staging.host_inputs[:, offset:stop],
                            active,
                            staging.host_output[:, offset:stop],
                            staging.ready,
                        ),
                    )
                )
            offset = stop
        return pending

    def _complete_buffer(
        self, buffer: RolloutBuffer, pending: list[PendingStep]
    ) -> list[tuple[SimulatorShard, tuple[ShardFrames, ...]]]:
        staging = self.staging.get(id(buffer))
        if staging is None:
            return [
                (shard, cast(Future[tuple[ShardFrames, ...]], future).result())
                for owner, shard, future in pending
                if owner is buffer
            ]
        waiting_started = time.perf_counter()
        results = {
            id(shard): cast(Future[native_shard.PackedStep], future).result()
            for owner, shard, future in pending
            if owner is buffer
        }
        worker_wait = time.perf_counter() - waiting_started
        copying_started = time.perf_counter()
        staging.device_output.copy_(staging.output, non_blocking=True)
        if staging.output_copied is not None:
            staging.output_copied.record()
            staging.output_pending = True
        self.transfer_timings.append(
            BufferTiming(
                buffer.index,
                staging.started,
                staging.input_copy_submit,
                staging.input_event_wait,
                staging.output_reuse_wait,
                worker_wait,
                time.perf_counter() - copying_started,
            )
        )
        completed = []
        offset = 0
        for shard in buffer.shards:
            stop = offset + len(shard.match_ids)
            result = results.get(id(shard))
            if result is not None:
                if not isinstance(shard, NativeSimulatorShard):
                    raise TypeError("native staging requires native shards")
                shard.copied_bytes += result.frames * len(shard.match_ids) * native_shard.STAGING_DTYPE.itemsize
                shard.timings.append(
                    ShardTiming(
                        result.started, result.wall, result.simulator, result.packing, result.input_wait, result.other
                    )
                )
                shard.step_seconds += result.wall
                rows = []
                for frame in range(result.frames):
                    packed = staging.device_output[frame, offset:stop]
                    host = staging.host_output[frame, offset:stop]
                    records = host["records"]
                    columns = records["columns"].copy()
                    columns.flags.writeable = False
                    rows.append(
                        ShardFrames(
                            packed[:, : native.FRAME_DTYPE.itemsize],
                            packed[:, native.FRAME_DTYPE.itemsize :].view(torch.float32).reshape(-1, 2, ACTION_DIM),
                            columns,
                            records["reward"].copy(),
                            records["terminated"].copy(),
                            records["truncated"].copy(),
                            host["observed"].copy(),
                        )
                    )
                completed.append((shard, tuple(rows)))
            offset = stop
        return completed

    def _inputs(self, shard: SimulatorShard, count: int) -> Tensor:
        return self._controller_inputs(self.device_lanes[id(shard)], count)

    def _controller_inputs(self, lanes: Tensor, count: int) -> Tensor:
        ring = self.rings[self.cursor]
        sides = torch.arange(2, device=self.policy.device)[None, :, None]
        positions = (ring.head[lanes, :, None] + ring.offsets[:count]) % ring.capacity
        result = ring.controllers[lanes[:, None, None], sides, positions].permute(2, 0, 1, 3)
        return torch.where(self.active[self.cursor][lanes][None, :, None, None], result, 0)

    def _accept(
        self,
        buffer: RolloutBuffer,
        shards: tuple[SimulatorShard, ...],
        batches: tuple[ShardFrames, ...],
        end_clock: int,
        update: int,
        table: DenseRollout,
        pending: Tensor,
    ) -> tuple[int, int]:
        for shard, frames in zip(shards, batches, strict=True):
            if len(frames) != len(shard.match_ids):
                raise ValueError("simulator returned the wrong lane count")
        group = self.cursor
        players = len(self.dense_meta[group])
        ring = self.rings[group]
        if len(shards) == len(buffer.shards):
            host_lanes, lanes = buffer.lanes, self.buffer_device_lanes[id(buffer)]
        else:
            host_lanes = np.concatenate([self.shard_lanes[id(shard)] for shard in shards])
            lanes = torch.cat([self.device_lanes[id(shard)] for shard in shards])
        frames = concatenate_shard_frames(batches)
        slots = (2 * lanes[:, None] + torch.arange(2, device=self.policy.device)[None]).flatten()
        timeouts = 0
        active_host = self.live_host[group][host_lanes]
        if self.match_tracer is not None and group == 0:
            for match in self.match_tracer.recordings:
                sources = np.flatnonzero(host_lanes == self.locations[match][1])
                if len(sources) and active_host[sources[0]]:
                    self.match_tracer.frame(match, end_clock, frames, int(sources[0]))
        active = self.active[group][lanes]
        positions = self.stops[group][lanes]
        rewards = table.store.write(positions, lanes, frames, torch.arange(len(lanes), device=lanes.device))
        terminals, truncations = frames.terminal, frames.timeout
        ids = torch.where(pending[slots] >= 0, pending[slots], slots)
        valid = (pending[slots] >= 0) & active.repeat_interleave(2)
        duration = table.duration[ids]
        table.rewards[ids, duration.clamp_max(3)] = torch.where(
            valid, rewards.flatten(), table.rewards[ids, duration.clamp_max(3)]
        )
        table.duration[ids] += valid.long()
        self.episode_returns[group][lanes] += torch.where(active[:, None], rewards, 0)
        self.stops[group][lanes] += active.long()
        self.observed_clocks[group][lanes] += active.long()
        ring.head[lanes] = (ring.head[lanes] + active[:, None].long()) % ring.capacity
        ring.length_device[lanes] -= active[:, None].long()
        frames_stepped = int(active_host.sum())
        for shard in shards:
            if isinstance(shard, NativeSimulatorShard):
                shard.stepped_frames += int(self._active(shard).sum())
        ends = active_host & (terminals | truncations)
        tick_count = (end_clock - self.clocks[group] - 1) // 2 + 1
        for source in np.flatnonzero(ends):
            lane = int(host_lanes[source])
            match = self.group_matches[group][lane]
            state = self.matches[match]
            returns = (
                float(self.episode_returns[group][lane, 0]),
                float(self.episode_returns[group][lane, 1]),
            )
            stocks = tuple(
                int(frames.columns[source, NATIVE_COLUMN_LAYOUT[f"p{side}_stock"][0]].view(np.int32))
                for side in (1, 2)
            )
            self.results.append(
                EpisodeResult(
                    match,
                    state.episode,
                    end_clock - state.episode_start,
                    returns,
                    bool(truncations[source]),
                    cast(tuple[int, int] | None, stocks),
                )
            )
            match_slots = torch.arange(2 * lane, 2 * lane + 2, device=self.policy.device)
            pending_ids = pending[match_slots]
            valid_pending = pending_ids >= 0
            target = pending_ids[valid_pending]
            table.boundary[target] = True
            table.terminal[target] = bool(terminals[source])
            # Index only this match's rows in [0..tick_count) so concurrent buffer
            # streams never read across another buffer's bootstrap writes.
            candidate_rows = (
                torch.arange(tick_count, device=self.policy.device)[:, None] * players + match_slots[None]
            ).flatten()
            episode_mask = (table.integers[candidate_rows, EPISODE] == state.episode.number) & table.valid[
                candidate_rows
            ]
            ended_rows = candidate_rows[episode_mask]
            table.remaining[ended_rows] = end_clock - table.integers[ended_rows, CLOCK]
            if truncations[source]:
                boot = (
                    self.sampler.schedule.rollout_frames // 2 + (end_clock - self.clocks[group] - 1) // 128
                ) * players + match_slots
                self._write_bootstrap(table, boot, match_slots, end_clock, update)
                table.following[target] = boot[valid_pending]
            pending[match_slots] = -1
            state.end_clock = end_clock
            self.active[group][lane] = False
            self.live_host[group][lane] = False
            timeouts += int(truncations[source])
        return frames_stepped, timeouts

    def _write_bootstrap(self, table: DenseRollout, ids: Tensor, slots: Tensor, clock: int, update: int) -> None:
        meta = self._dense_metadata(clock, update, bootstrap=True, slots=slots)
        table.bootstrap[ids] = True
        table.owner[ids] = self.owners[self.cursor][slots]
        table.integers[ids] = meta
        table.conditions[ids] = self.dense_logs[self.cursor][slots]
        ring = self.rings[self.cursor]
        lanes, sides = meta[:, LANE], meta[:, SIDE]
        count = min(24, ring.capacity)
        queue = torch.nn.functional.pad(ring.read(lanes, sides, count), (0, 0, 0, 24 - count))
        opponent = torch.nn.functional.pad(ring.read(lanes, 1 - sides, count), (0, 0, 0, 24 - count))
        offsets = torch.arange(24, device=self.policy.device)[None]
        table.prefix[ids] = torch.where((offsets < meta[:, DELAY, None])[..., None], queue, 0)
        table.opponent[ids] = torch.where((offsets < meta[:, OPP_LENGTH, None])[..., None], opponent, 0)

    def truncate_slot(self, slot: int) -> tuple[tuple[int, int], ...]:
        """End old-weight episodes at their saved boundary values before promotion."""
        truncated = []
        for match, role in self.lane_roles.items():
            if role != slot:
                continue
            state = self.matches[match]
            if state.end_clock is not None:
                continue
            group, lane = self.locations[match]
            state.end_clock = self.clocks[group]
            self.active[group][lane] = False
            self.live_host[group][lane] = False
            truncated.append((match, state.episode.number))
        return tuple(truncated)

    def _reset_waiting(self, shards: Sequence[SimulatorShard], clock: int) -> int:
        if clock % 128 and not self.staggering:
            return 0
        resets = 0
        for shard in shards:
            waiting = np.flatnonzero(~self._active(shard))
            for lane in waiting:
                match = shard.match_ids[lane]
                state = self.matches[match]
                at = self.locations[match][1]
                if state.end_clock is None:
                    if clock >= state.episode_start + state.episode_start % 2:
                        self.active[self.cursor][at] = True
                        self.live_host[self.cursor][at] = True
                elif clock % 128 == 0:
                    self._reset(shard, int(lane), match, clock, state.episode.number + 1)
                    resets += 1
        return resets

    def _active(self, shard: SimulatorShard) -> NDArray[np.bool_]:
        return self.live_host[self.cursor][self.shard_lanes[id(shard)]]

    def collect(self, update: int) -> Rollout:
        if not self._initialized:
            raise ValueError("initialize or restore the pool before rollout")
        started = time.perf_counter()
        self.results = []
        group_id = self.cursor
        if self.match_tracer is not None:
            self.match_tracer.update = update
        shards = self.groups[group_id]
        self.transfer_timings.clear()
        self.sample_timings.clear()
        for shard in shards:
            if isinstance(shard, NativeSimulatorShard):
                shard.timings.clear()
        start = self.clocks[group_id]
        count = self.sampler.schedule.rollout_frames
        if count % 128:
            raise ValueError("rollouts must end on a 128-frame block boundary")
        self.tick_layouts = self.group_layouts[group_id]
        previous_store = self.stores[group_id]
        if previous_store is None:
            raise ValueError("pool has no frame storage")
        matches = self.group_matches[group_id]
        capacity = 129 + count + count // 128 + 1
        store = (
            previous_store
            if len(previous_store.records) == capacity
            else FrameStore(capacity, len(matches), self.policy.device)
        )
        lengths = (self.observed_clocks[group_id] - self.episode_clocks[group_id] + 1).clamp_max(129)
        positions = self.stops[group_id][None] - lengths[None] + torch.arange(129, device=self.policy.device)[:, None]
        valid = torch.arange(129, device=self.policy.device)[:, None] < lengths[None]
        positions = torch.where(valid, positions, 0)
        lanes = torch.arange(len(matches), device=self.policy.device)[None]
        for target, source in (
            (store.records, previous_store.records),
            (store.actions, previous_store.actions),
            (store.rewards, previous_store.rewards),
            (store.flags, previous_store.flags),
        ):
            mask = valid.reshape(*valid.shape, *([1] * (target.ndim - 2)))
            target[:129].copy_(torch.where(mask, source[positions, lanes], 0))
        self.stops[group_id].copy_(lengths)
        self.stores[group_id] = store
        table = self.tables[group_id]
        if table is None:
            table = DenseRollout(count // 2, store)
            self.tables[group_id] = table
            if isinstance(self.policy, TransformerPolicy):
                table.allocate_evaluation(self.policy.model)
        table.store = store
        table.first_new = lengths
        table.ledge_cost = None
        table.reset()
        pending = torch.full((2 * len(matches),), -1, dtype=torch.long, device=self.policy.device)
        resets = timeouts = frames_stepped = 0
        buffers = self.buffers[group_id]
        default_stream = torch.cuda.current_stream(self.policy.device) if self.policy.device.type == "cuda" else None
        needs_workers = self.policy.device.type == "cpu" and any(id(buffer) not in self.staging for buffer in buffers)
        with ThreadPoolExecutor(max_workers=len(shards)) if needs_workers else contextlib.nullcontext(None) as workers:
            for clock in range(start, start + count, 2):
                with self._host_transfers(buffers):
                    if default_stream is not None:
                        for buffer in buffers:
                            default_stream.wait_stream(cast(torch.cuda.Stream, buffer.stream))
                    resets += self._reset_waiting(shards, clock)
                    ids = self._stage_tick(clock, update, table, pending)
                    ready = all(self._tick_ready(buffer, clock) for buffer in buffers)
                    futures: list[PendingStep] = []
                    for buffer in buffers:
                        inference_stream = buffer.stream if ready else default_stream
                        if ready and buffer.stream is not None:
                            buffer.stream.wait_stream(cast(torch.cuda.Stream, default_stream))
                        with (
                            torch.cuda.stream(inference_stream)
                            if inference_stream is not None
                            else contextlib.nullcontext()
                        ):
                            self._sample_buffer(buffer, clock, table, ids)
                            if ready:
                                futures.extend(self._submit_buffer(workers, buffer))
                    if not ready:
                        for buffer in buffers:
                            if buffer.stream is not None:
                                buffer.stream.wait_stream(cast(torch.cuda.Stream, default_stream))
                            with (
                                torch.cuda.stream(buffer.stream)
                                if buffer.stream is not None
                                else contextlib.nullcontext()
                            ):
                                futures.extend(self._submit_buffer(workers, buffer))
                    for buffer in buffers:
                        staging = self.staging.get(id(buffer))
                        if staging is not None:
                            staging.release_inputs()
                    for buffer in buffers:
                        with (
                            torch.cuda.stream(buffer.stream) if buffer.stream is not None else contextlib.nullcontext()
                        ):
                            completed = self._complete_buffer(buffer, futures)
                        for shard, rows in completed:
                            if not 1 <= len(rows) <= 2:
                                raise ValueError("simulator must return between one and two frames")
                            if (
                                not isinstance(shard, NativeSimulatorShard)
                                and len(rows) == 2
                                and bool(((rows[0].terminal | rows[0].timeout) & self._active(shard)).any())
                            ):
                                raise ValueError("simulator stepped beyond an episode boundary")
                        with (
                            torch.cuda.stream(buffer.stream) if buffer.stream is not None else contextlib.nullcontext()
                        ):
                            for offset in range(2):
                                accepted: list[tuple[SimulatorShard, ShardFrames]] = []
                                for shard, rows in completed:
                                    if offset < len(rows):
                                        accepted.append((shard, rows[offset]))
                                    elif self._active(shard).any():
                                        rest = _step_shard(shard, self._inputs(shard, 1), self._active(shard))
                                        if len(rest) != 1:
                                            raise ValueError("one-frame step returned the wrong duration")
                                        accepted.append((shard, rest[0]))
                                if not accepted:
                                    continue
                                stepped, ended_timeouts = self._accept(
                                    buffer,
                                    tuple(shard for shard, _ in accepted),
                                    tuple(frames for _, frames in accepted),
                                    clock + offset + 1,
                                    update,
                                    table,
                                    pending,
                                )
                                frames_stepped += stepped
                                timeouts += ended_timeouts
                    if default_stream is not None:
                        for buffer in buffers:
                            default_stream.wait_stream(cast(torch.cuda.Stream, buffer.stream))
        end = start + count
        live_slots = torch.nonzero(pending >= 0).flatten()
        pending_ids = pending[live_slots]
        table.boundary[pending_ids] = True
        boot_ids = (count // 2 + count // 128) * (2 * len(matches)) + live_slots
        self._write_bootstrap(table, boot_ids, live_slots, end, update)
        table.following[pending_ids] = boot_ids
        resets += self._reset_waiting(shards, end)
        store.lengths.copy_(self.stops[group_id])
        if bool(table.queue_error):
            raise ValueError("decision must see exactly D committed frames")
        ids = torch.nonzero(table.valid).flatten()
        self.clocks[group_id] = end
        self.cursor = (group_id + 1) % len(self.groups)
        self.completed_update = update
        return Rollout(
            table,
            ids,
            group_id,
            update,
            frames_stepped,
            resets,
            timeouts,
            time.perf_counter() - started,
            tuple(self.results),
            count * len(matches) - frames_stepped,
        )
