"""O66. Distill the frozen production policy on the complete O59 replay mixture."""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import defaultdict
from collections import deque
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Annotated
from typing import ClassVar
from typing import Final
from typing import Literal
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import tyro
import wandb
from beartype import beartype
from jaxtyping import Bool
from jaxtyping import Int
from jaxtyping import jaxtyped
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR

from hal import r2
from hal import streams
from hal.data.feature_stats import FeatureStats
from hal.data.feature_stats import load_consolidated_mixture_stats
from hal.data.player_identity import PlayerIdentitySidecar
from hal.data.player_identity import ReplayPlayerLookup
from hal.data.player_identity import load_player_identity_artifact
from hal.data.policy_schema import unpack_player_stock
from hal.data.policy_world_schema import POLICY_WORLD_SCHEMA_VERSION
from hal.inference.action_sequence_artifact import ActionSequenceArtifact
from hal.inference.action_sequence_artifact import read_action_sequence_artifact
from hal.models.action_sequence import ActionSequenceConfig
from hal.models.action_sequence import ActionSequenceTransformer
from hal.models.action_sequence import decoder_rmsnorm
from hal.models.controller_codec import CONTROLLER_GROUP_NAMES
from hal.representation.features import ITEM_PLAYER_COLUMNS
from hal.representation.features import ITEM_PLAYER_PROJECTION
from hal.representation.features import Context
from hal.representation.features import FeatureProjection
from hal.representation.features import stack_actions
from hal.representation.player_identity import MASKED_PLAYER_ID
from hal.representation.player_identity import PlayerVocabulary
from hal.training import returns as returns_lib
from hal.training.batches import TrainBatch
from hal.training.buffered_mds_replay_loader import BufferedMDSReplayLoader
from hal.training.buffered_mds_replay_loader import MDSStorageAdapter
from hal.training.buffered_mds_replay_loader import PhysicalShardSelection
from hal.training.buffered_mds_replay_loader import SourceRowSelection
from hal.training.buffered_mds_replay_loader import build_shard_plan
from hal.training.checkpoints import checkpoint_sha256
from hal.training.muon import SingleDeviceMuonWithAuxAdam
from hal.training.replay_windows import train_batch_from_columns
from hal.training.returns import ReturnCalibration
from hal.training.validation_replay_loader import make_validation_replay_loader
from hal.wire import ACTION_DIM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_EXPERIMENT_ID: Final[str] = "066_distillation_v1"
_CHECKPOINT_FORMAT_VERSION: Final[int] = 1
_STARTUP_LOG_INTERVAL_S: Final[float] = 60.0
POLICY_PREFIXES_PER_WINDOW: Final[int] = 32
OFFSET_LOSS_WEIGHTS: Final[tuple[float, ...]] = (
    0.50,
    0.07,
    0.07,
    0.07,
    0.07,
    0.07,
    0.015,
    0.015,
    0.015,
    0.015,
    0.015,
    0.015,
    0.015,
    0.015,
    0.015,
    0.015,
)


RETURN_HORIZON: Final[int] = 60
RETURN_SCALE: Final[float] = 120.0
CALIBRATION_WINDOWS: Final[int] = 65_536


def future_return_labels(sample: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    reward = returns_lib.frame_reward(
        sample,
        ego="p1",
        opp="p2",
        damage_shaping=1.0,
        win_reward=50.0,
        stock_value=120.0,
    )
    terminal_events = returns_lib.match_point_events(sample["p1_stock"]) + returns_lib.match_point_events(
        sample["p2_stock"]
    )
    terminal_indices = np.flatnonzero(terminal_events)
    terminal = bool(terminal_indices.size) or returns_lib.infer_terminal_replay(sample)
    if terminal_indices.size:
        reward[int(terminal_indices[0]) + 1 :] = 0.0
    frames = len(reward)
    values = np.zeros(frames, dtype=np.float64)
    for offset in range(1, min(RETURN_HORIZON, frames - 1) + 1):
        values[:-offset] += 0.99855 ** (offset - 1) * reward[offset:].astype(np.float64)
    available = (np.arange(frames) + RETURN_HORIZON < frames) | terminal
    values = np.where(available, values, np.nan).astype(np.float32)
    return {
        "p1_return60": values,
        "p2_return60": -values,
        "p1_return60_valid": available,
        "p2_return60_valid": available.copy(),
    }


@dataclass(frozen=True, slots=True)
class ReturnLabels:
    full_match: returns_lib.PolicyReturnLabels

    def __call__(self, compact: Mapping[str, object]) -> dict[str, np.ndarray]:
        labels = self.full_match(compact)
        frames = int(np.asarray(compact["num_frames"]).item())
        labels = {
            name: np.full(frames, value.item(), dtype=value.dtype) if value.shape == () else value
            for name, value in labels.items()
        }
        sample = {}
        for port in ("p1", "p2"):
            sample[f"{port}_percent"] = np.asarray(compact[f"{port}_percent"], dtype=np.float32)
            sample[f"{port}_stock"] = unpack_player_stock(np.asarray(compact[f"{port}_state"]))
        if "mc_terminated" in compact:
            sample["mc_terminated"] = np.asarray(compact["mc_terminated"])
        return {**labels, **future_return_labels(sample)}


@dataclass(frozen=True, slots=True)
class ReturnBatch:
    batch: TrainBatch
    returns: Tensor
    eligible: Tensor
    future_return: Tensor
    available: Tensor
    condition_present: Tensor

    @property
    def context(self) -> Context:
        return self.batch.context

    @property
    def target(self) -> Tensor:
        return self.batch.target

    def to(self, device: str | torch.device) -> ReturnBatch:
        return ReturnBatch(
            self.batch.to(device),
            self.returns.to(device, non_blocking=True),
            self.eligible.to(device, non_blocking=True),
            self.future_return.to(device, non_blocking=True),
            self.available.to(device, non_blocking=True),
            self.condition_present.to(device, non_blocking=True),
        )

    def pin_memory(self) -> ReturnBatch:
        return ReturnBatch(
            self.batch.pin_memory(),
            self.returns.pin_memory(),
            self.eligible.pin_memory(),
            self.future_return.pin_memory(),
            self.available.pin_memory(),
            self.condition_present.pin_memory(),
        )

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        self.batch.record_stream(stream)
        for tensor in (self.returns, self.eligible, self.future_return, self.available, self.condition_present):
            tensor.record_stream(stream)

    def slice(self, count: int) -> ReturnBatch:
        return ReturnBatch(
            TrainBatch(
                Context(
                    {name: value[:count] for name, value in self.context.features.items()},
                    self.context.ctx_pad[:count],
                ),
                self.target[:count],
                None if self.batch.replay_ids is None else self.batch.replay_ids[:count],
            ),
            self.returns[:count],
            self.eligible[:count],
            self.future_return[:count],
            self.available[:count],
            self.condition_present[:count],
        )


@dataclass(frozen=True)
class Architecture:
    player_embed_dim: ClassVar[int] = 32
    activation_percentile_sample_size: ClassVar[int] = 65_536
    trunk_attention_backend: ClassVar[str] = "varlen_flash"
    trunk_reference_layers: ClassVar[int] = 8
    temporal_reference_layers: ClassVar[int] = 2
    trunk_reference_attention_scale: ClassVar[float] = 0.25
    temporal_reference_attention_scale: ClassVar[float] = 0.5

    d_model: int = 896
    n_layers: int = 5
    n_heads: int = 14
    attn_window: int = 0
    L_ctx: int = 256

    sample_chunk_length: int = 28
    head_offsets: tuple[int, ...] = (*range(1, 13), 16, 20, 24, 28)
    temporal_d_model: int = 896
    temporal_layers: int = 4
    temporal_heads: int = 14
    temporal_ff_dim: int = 3584
    group_head_dim: int = 896
    return_embed_dim: int = 128
    action_embed_dim: int = 32
    offset_embed_dim: int = 16
    action_vocab: int = 1024
    action_state_embed_dim: int = 48
    char_vocab: int = 32
    char_dim: int = 8
    stage_vocab: int = 32
    stage_dim: int = 4
    item_type_dim: int = 16
    item_state_dim: int = 4
    item_hidden_dim: int = 64
    item_dim: int = 32
    value_hidden_dim: int = 512

    @property
    def direct_loss_start(self) -> int:
        if self.L_ctx % 2:
            raise ValueError("context length must be even for suffix supervision")
        return self.L_ctx // 2


@dataclass(frozen=True)
class AWRCalibration:
    return_suffix: ClassVar[str] = "awr_return"
    near_offsets: ClassVar[int] = 6
    start_update: ClassVar[int] = 4097

    beta: float = 150.0
    weight_max: float = 10.0
    gamma: float = 0.99855
    stock_value: float = 120.0
    damage_shaping: float = 1.0
    win_reward: float = 50.0
    # Regressing the value error in beta units keeps the critic loss O(1)
    # despite the reward's roughly hundred-point scale.
    value_loss_weight: float = 1.0
    # Retained at 1.0 for checkpoint-format compatibility; offsets own the objective.
    auxiliary_loss_weight: float = 1.0

    @property
    def ego_return_column(self) -> str:
        return f"ego_{self.return_suffix}"

    @property
    def ego_return_valid_column(self) -> str:
        return f"{self.ego_return_column}_valid"


@dataclass(frozen=True)
class TrainConfig:
    reference_batch_size: ClassVar[int] = 512
    reference_positions: ClassVar[int] = 2**30
    base_adam_betas: ClassVar[tuple[float, float]] = (0.9, 0.95)
    base_adam_eps: ClassVar[float] = 1e-12
    inference_buckets: ClassVar[tuple[int, ...]] = (1, 2, 4, 8, 16, 32, 64)
    train_metrics_every: ClassVar[int] = 25
    train_prefetch_factor: ClassVar[int] = 4
    raw_shard_materialization_threads: ClassVar[int] = 64
    materialization_threads_env: ClassVar[str] = "HAL_O59_MATERIALIZATION_THREADS"
    data_protocol: ClassVar[str] = "o59-replay-ring-v2"
    mds_index_version: ClassVar[int] = 2
    mds_manifest_schema_sha256: ClassVar[str] = "405199de9494fe01350506734f0b2ec392fe79b0122d69cbcb5cae2afabc0d49"
    windows_per_generation: ClassVar[int] = 8
    minimum_replay_gap_batches: ClassVar[int] = 200
    reserved_disk_bytes: ClassVar[int] = 256 * 2**30
    player_sidecar_remote: ClassVar[str] = "s3://hal/processed/player-identity-v1/professional-code-v1.jsonl.gz"

    arch: Annotated[Architecture, tyro.conf.Suppress] = Architecture()
    awr: Annotated[AWRCalibration, tyro.conf.Suppress] = AWRCalibration()

    prediction_frames: int = 8
    delay_frames: int = 2
    replan_interval_frames: int = 4
    inference_mode: str = "compiled"  # explicit "eager" is for debugging
    # Hardware-derived by default. An explicit power of two is a reproducibility
    # or memory-pressure override, not an architecture parameter.
    compiled_inference_bucket: int | None = None

    seed: int = 0
    eval_seed: int = 0
    batch_size: int = 512
    optimizer: Literal["muon", "adamw"] = "muon"
    muon_lr: float = 0.007
    muon_lr_multiplier: Annotated[float, tyro.conf.Suppress] = 1.0
    muon_weight_decay: float = 1e-4
    adam_lr: float = 4.25e-4
    adam_weight_decay: float = 1e-4
    grad_clip: float = 1.0
    lr_floor_ratio: float = 1 / 170
    amp_dtype: str = "bfloat16"
    allow_tf32: bool = True
    compile_trunk: bool = True
    compile_temporal: bool = True
    train_compile_mode: Literal["reduce-overhead", "max-autotune"] = "reduce-overhead"

    wandb_log_code: bool = True
    val_every: int = 4096
    val_n_samples: int = 2048
    val_batch_size: int = 128
    ckpt_every: int = 2048
    eval_every: int = 32768
    eval_max_frames: int = 28924
    eval_n_matchups: int = 384
    final_eval_n_matchups: int = 384
    eval_max_parallel: int | None = 32

    source_names: tuple[str, ...] = tuple(source.name for source in streams.POLICY_WORLD_V8_SOURCES)
    mds_schema_version: int = 7
    policy_world_schema_version: int = POLICY_WORLD_SCHEMA_VERSION
    download_retry: int = 8
    val_split: str = "val"
    num_workers: int = 24
    push_to_r2: bool = True
    system_metrics_every: int = 25
    system_metrics_interval_s: float = 5.0
    process_metrics_interval_s: float = 30.0
    cache_metrics_interval_s: float = 30.0
    identity_dropout: float = 0.10
    return_conditioning: bool = True
    return_dropout: float = 0.2
    parent_run_name: Annotated[str | None, tyro.conf.Suppress] = None
    parent_checkpoint_name: Annotated[str | None, tyro.conf.Suppress] = None
    parent_checkpoint_sha256: Annotated[str | None, tyro.conf.Suppress] = None
    parent_wandb_id: Annotated[str | None, tyro.conf.Suppress] = None
    player_sidecar_local: str = "data/processed/player-identity-v1/professional-code-v1.jsonl.gz"
    player_sidecar_sha256: str = "54ccf8a2497fe240313117297ca2ea31158e08db2cc53c67e7aa46853a8dac1c"
    player_vocab_sha256: str = "c67c97c995ad033ea7f5b2223efce5b061394566439f091ff6e7aaa6a9d1cfd6"
    player_vocab_size: int = 21_181
    target_positions: int = 2 * 2**30
    stable_updates: int = 24_576
    decay_start_update: int | None = 24_576
    decay_duration: int | None = 8192
    depth_alpha: float = 0.5
    hidden_std_multiplier: float = 0.5
    readout_init: Literal["mup-normal"] = "mup-normal"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-12

    @property
    def max_steps(self) -> int:
        positions_per_update = self.batch_size * (self.arch.L_ctx - self.arch.L_ctx // 2)
        updates, remainder = divmod(self.target_positions, positions_per_update)
        if remainder:
            raise ValueError("target_positions must end on an optimizer boundary")
        return updates

    @property
    def warmup_steps(self) -> int:
        return 1024

    @property
    def policy_prefixes_per_update(self) -> int:
        return self.batch_size * 32

    @property
    def value_prefixes_per_update(self) -> int:
        return self.batch_size * (self.arch.L_ctx - self.arch.direct_loss_start)

    @property
    def minimum_replay_frames(self) -> int:
        return self.arch.L_ctx + self.arch.sample_chunk_length + self.windows_per_generation - 1

    @property
    def replay_slots(self) -> int:
        if self.source_names == ("ranked-anonymized-1-policy-world-v8",):
            return 112_128
        return 131_072

    @property
    def replay_phase_block_batches(self) -> int:
        if self.source_names == ("ranked-anonymized-1-policy-world-v8",):
            # 219 ring periods minus 20 phase batches preserves the 200-batch gap.
            return 20
        return 25

    @property
    def selection_sha256(self) -> str:
        if self.source_names == ("ranked-anonymized-1-policy-world-v8",):
            return "ad28edec1ad37565707d1bb0fb2262d94f05617fc957d4d8c8b234979cf3a381"
        return "2593361352b92e705be3fbeae1b4e9bb1a3c9f1787cd713014a7a95b7df62477"

    @property
    def source_list_sha256(self) -> str:
        encoded = json.dumps(self.source_names, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def train_replays(self) -> int:
        return sum(streams.POLICY_WORLD_V8_TRAIN_REPLAYS[name] for name in self.source_names)

    @property
    def train_frames(self) -> int:
        return sum(streams.POLICY_WORLD_V8_TRAIN_FRAMES[name] for name in self.source_names)

    def materialization_threads(self) -> int:
        value = os.environ.get(self.materialization_threads_env)
        if value is None:
            return self.raw_shard_materialization_threads
        try:
            threads = int(value)
        except ValueError as error:
            raise ValueError(f"{self.materialization_threads_env} must be an integer") from error
        if threads not in (32, 64, 96):
            raise ValueError(f"{self.materialization_threads_env} must be 32, 64, or 96")
        return threads


def model_config(cfg: TrainConfig) -> ActionSequenceConfig:
    """Translate saved experiment choices to the neural model contract."""
    return ActionSequenceConfig(
        **asdict(cfg.arch),
        player_vocab_size=cfg.player_vocab_size,
        player_vocab_sha256=cfg.player_vocab_sha256,
        depth_alpha=cfg.depth_alpha,
        hidden_std_multiplier=cfg.hidden_std_multiplier,
        return_conditioning=cfg.return_conditioning,
    )


def make_model(cfg: TrainConfig, vocabulary: PlayerVocabulary | None = None) -> ActionSequenceTransformer:
    return ActionSequenceTransformer(
        model_config(cfg),
        vocabulary,
        live_horizons=(cfg.prediction_frames,),
        training_diagnostics=cfg.optimizer == "adamw",
    )


def observe_calibration(calibration: ReturnCalibration, batch: ReturnBatch) -> None:
    if batch.batch.replay_ids is None:
        raise ValueError("calibration requires replay identities")
    calibration.observe(
        future_returns_BL=batch.future_return,
        available_BL=batch.available,
        replay_ids=batch.batch.replay_ids,
    )


class IdentityMasker:
    """Checkpointable, per-window identity dropout independent of all other RNGs."""

    def __init__(self, seed: int, probability: float) -> None:
        self.probability = probability
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.forced = 0
        self.total = 0
        self.masked = 0

    def __call__(self, batch: ReturnBatch) -> ReturnBatch:
        features = dict(batch.context.features)
        player_id = features["ego_player_id"]
        drop = torch.rand(player_id.shape[0], generator=self.generator) < self.probability
        naturally_masked = player_id[:, 0] == MASKED_PLAYER_ID
        features["ego_player_id"] = player_id.masked_fill(drop[:, None], MASKED_PLAYER_ID)
        self.forced += int(drop.sum())
        self.masked += int((drop | naturally_masked).sum())
        self.total += len(drop)
        train_batch = TrainBatch(
            context=Context(features=features, ctx_pad=batch.context.ctx_pad),
            target=batch.target,
            replay_ids=batch.batch.replay_ids,
        )
        return replace(batch, batch=train_batch)

    def state_dict(self) -> dict[str, object]:
        return {
            "generator": self.generator.get_state(),
            "forced": self.forced,
            "masked": self.masked,
            "total": self.total,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        generator_state = state["generator"]
        if not isinstance(generator_state, Tensor):
            raise TypeError("identity-mask generator state must be a tensor")
        self.generator.set_state(generator_state.detach().cpu())
        counts = (state["forced"], state["masked"], state["total"])
        if any(not isinstance(value, int) or isinstance(value, bool) for value in counts):
            raise TypeError("identity-mask counts must be integers")
        self.forced, self.masked, self.total = cast(tuple[int, int, int], counts)

    def metrics(self) -> dict[str, float]:
        denominator = max(self.total, 1)
        return {
            "data/id_dropout_fraction": self.forced / denominator,
            "data/id_masked_fraction": self.masked / denominator,
        }


class ReturnMasker:
    """Checkpointable per-position dropout, independent of prefix selection."""

    def __init__(self, seed: int, probability: float, *, enabled: bool = True) -> None:
        if not 0 <= probability <= 1 or not isinstance(enabled, bool):
            raise ValueError("invalid return dropout configuration")
        self.probability = probability
        self.enabled = enabled
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def __call__(self, batch: ReturnBatch) -> ReturnBatch:
        keep = torch.rand(batch.available.shape, generator=self.generator) >= self.probability
        return replace(batch, condition_present=batch.available & keep & self.enabled)

    def state_dict(self) -> dict[str, object]:
        return {
            "version": 1,
            "probability": self.probability,
            "enabled": self.enabled,
            "generator": self.generator.get_state(),
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        if (
            set(state) != {"version", "probability", "enabled", "generator"}
            or state["version"] != 1
            or state["probability"] != self.probability
            or state["enabled"] != self.enabled
        ):
            raise ValueError("incompatible return masker state")
        generator = state["generator"]
        if not isinstance(generator, Tensor):
            raise TypeError("return masker RNG state must be a tensor")
        self.generator.set_state(generator.cpu())


class PrefixSampler:
    """Checkpointable uniform sampling without replacement on the device."""

    def __init__(self, seed: int, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    def sample(self, ctx_pad: Tensor, *, length: int, suffix_start: int, validated_on_cpu: bool = False) -> Tensor:
        if ctx_pad.ndim != 1:
            raise ValueError("ctx_pad must be one-dimensional")
        positions = torch.arange(suffix_start, length, device=ctx_pad.device)
        valid = positions[None, :] >= ctx_pad[:, None]
        if length - suffix_start < POLICY_PREFIXES_PER_WINDOW:
            raise ValueError("every O59 window must expose at least 32 real suffix positions")
        if not validated_on_cpu and not bool((valid.sum(dim=1) >= POLICY_PREFIXES_PER_WINDOW).all()):
            raise ValueError("every O59 window must expose at least 32 real suffix positions")
        draws = torch.rand(ctx_pad.shape[0], positions.numel(), device=ctx_pad.device, generator=self.generator)
        draws = draws.masked_fill(~valid, torch.inf)
        selected = draws.topk(POLICY_PREFIXES_PER_WINDOW, dim=1, largest=False).indices
        return positions[selected].sort(dim=1).values

    def state_dict(self) -> dict[str, object]:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        generator = state.get("generator")
        if not isinstance(generator, Tensor):
            raise TypeError("prefix RNG state must be a tensor")
        # CUDA generators also require their serialized ByteTensor on the CPU.
        self.generator.set_state(generator.cpu())


@jaxtyped(typechecker=beartype)
def prepared_targets(
    model: ActionSequenceTransformer, batch: TrainBatch | ReturnBatch
) -> tuple[
    Int[Tensor, "B L_ctx n_groups"],  # noqa: F722
    Int[Tensor, "B L_ctx n_offsets n_groups"],  # noqa: F722
    Bool[Tensor, "B L_ctx"],  # noqa: F722
]:
    """Quantize history+future exactly once, then align every selected offset."""
    history = stack_actions(batch.context.features)
    full = model.codec.quantize(torch.cat((history, batch.target[:, : model.L_chunk]), dim=1))
    length = history.shape[1]
    targets = torch.stack([full[:, offset : offset + length] for offset in model.head_offsets], dim=2)
    valid = torch.arange(length, device=full.device)[None, :] >= batch.context.ctx_pad[:, None]
    suffix = slice(length // 2, None)
    return full[:, :length][:, suffix], targets[:, suffix], valid[:, suffix]


class DeviceBatchPrefetcher:
    """Keep a bounded serial CPU lookahead and stage one device batch."""

    def __init__(
        self,
        loader: Iterable[ReturnBatch],
        cfg: TrainConfig,
        device: str | torch.device,
        identity_masker: IdentityMasker | None = None,
        *,
        return_masker: ReturnMasker | None = None,
        calibration: ReturnCalibration | None = None,
        iterator: Iterator[ReturnBatch] | None = None,
        first_batch_future: Future[ReturnBatch] | None = None,
    ) -> None:
        self._loader = loader
        self._iterator = iter(loader) if iterator is None else iterator
        self._cfg = cfg
        self._device = torch.device(device)
        self._identity_masker = identity_masker
        self._return_masker = return_masker
        self._calibration = calibration
        self._copy_stream = torch.cuda.Stream(device=self._device) if self._device.type == "cuda" else None
        self._staged: tuple[ReturnBatch, ReturnBatch, int] | None = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="device-batch-prefetch")
        self._futures: deque[Future[ReturnBatch]] = deque()
        if first_batch_future is None:
            self.fill_lookahead(1)
        else:
            self._futures.append(first_batch_future)
        self.stage_next()

    def _load_cpu_batch(self) -> ReturnBatch:
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self._loader)
            return next(self._iterator)

    def _prepare_cpu_batch(self, cpu_batch: ReturnBatch) -> ReturnBatch:
        """Apply the parent-side transforms to an already-fetched batch."""
        if not isinstance(cpu_batch, ReturnBatch):
            raise TypeError(f"advantage loader yielded {type(cpu_batch).__name__}, expected ReturnBatch")
        if self._identity_masker is not None:
            cpu_batch = self._identity_masker(cpu_batch)
        if self._return_masker is not None:
            cpu_batch = self._return_masker(cpu_batch)
        validate_batch_geometry(cpu_batch, self._cfg, self._cfg.batch_size)
        return cpu_batch

    def _stage(self, cpu_batch: ReturnBatch) -> None:
        start = self._cfg.arch.direct_loss_start
        if bool((cpu_batch.context.ctx_pad > start).any()):
            raise ValueError("O59 requires all 128 suffix positions for dense value and AWR normalization")
        valid_prefixes = self._cfg.batch_size * POLICY_PREFIXES_PER_WINDOW
        if self._copy_stream is None:
            device_batch = cpu_batch.to(self._device)
        else:
            with torch.cuda.stream(self._copy_stream):
                device_batch = cpu_batch.to(self._device)
        self._staged = (device_batch, cpu_batch, valid_prefixes)

    def fill_lookahead(self, batch_limit: int) -> None:
        """Submit up to four batches without crossing the next state boundary."""
        if batch_limit < 0:
            raise ValueError("lookahead batch limit must be non-negative")
        if self._staged is not None:
            raise RuntimeError("consume the staged batch before filling lookahead")
        if len(self._futures) > batch_limit:
            raise RuntimeError("queued batches cross the next state boundary")
        target = min(self._cfg.train_prefetch_factor, batch_limit)
        while len(self._futures) < target:
            self._futures.append(self._pool.submit(self._load_cpu_batch))

    def stage_next(self) -> float:
        """Stage the oldest queued batch and return its uncovered wait."""
        if self._staged is not None:
            raise RuntimeError("consume the staged batch before staging another")
        if not self._futures:
            raise RuntimeError("fill lookahead before staging another batch")
        started = time.monotonic()
        future = self._futures.popleft()
        cpu_batch = self._prepare_cpu_batch(future.result())
        self._stage(cpu_batch)
        return time.monotonic() - started

    def next(self) -> tuple[ReturnBatch, int]:
        """Wait only for the uncovered tail of the staged transfer."""
        if self._staged is None:
            raise RuntimeError("preload a batch before consuming it")
        device_batch, cpu_batch, valid_prefixes = self._staged
        if self._copy_stream is not None:
            compute_stream = torch.cuda.current_stream(self._device)
            compute_stream.wait_stream(self._copy_stream)
            device_batch.record_stream(compute_stream)
        self._staged = None
        if self._calibration is not None:
            observe_calibration(self._calibration, cpu_batch)
        del cpu_batch
        return device_batch, valid_prefixes

    @property
    def queue_depth(self) -> int:
        """Return submitted CPU batches for legacy telemetry consumers."""
        return len(self._futures)

    @property
    def submitted_batches(self) -> int:
        return len(self._futures)

    @property
    def ready_batches(self) -> int:
        return sum(future.done() and not future.cancelled() and future.exception() is None for future in self._futures)

    @property
    def drained(self) -> bool:
        return self._staged is None and not self._futures

    def close(self) -> None:
        """Release the background loader thread."""
        self._pool.shutdown(wait=True, cancel_futures=True)


def _train_batch_state(batch: TrainBatch) -> dict[str, object]:
    return {
        "features": {name: value.detach().cpu().contiguous() for name, value in batch.context.features.items()},
        "ctx_pad": batch.context.ctx_pad.detach().cpu().contiguous(),
        "target": batch.target.detach().cpu().contiguous(),
        "replay_ids": batch.replay_ids,
    }


def _train_batch_sha256(batch: TrainBatch) -> str:
    digest = hashlib.sha256()
    state = _train_batch_state(batch)
    features = cast(dict[str, Tensor], state["features"])
    tensors = [(f"feature/{name}", features[name]) for name in sorted(features)]
    tensors.extend((("ctx_pad", cast(Tensor, state["ctx_pad"])), ("target", cast(Tensor, state["target"]))))
    for name, tensor in tensors:
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(json.dumps(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    digest.update(json.dumps(state["replay_ids"], separators=(",", ":")).encode())
    return digest.hexdigest()


RETURN_BATCH_FIELDS = ("returns", "eligible", "future_return", "available", "condition_present")


def _return_batch_sha256(batch: ReturnBatch) -> str:
    digest = hashlib.sha256(_train_batch_sha256(batch.batch).encode())
    for name in RETURN_BATCH_FIELDS:
        tensor = getattr(batch, name).detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(json.dumps(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _learning_rate_scale(
    step: int,
    *,
    warmup_steps: int,
    decay_start_update: int | None,
    decay_duration: int | None,
    lr_floor_ratio: float,
) -> float:
    update = step + 1
    if update <= warmup_steps:
        return update / warmup_steps
    if decay_start_update is None or update <= decay_start_update:
        return 1.0
    if decay_duration is None:
        raise RuntimeError("decay duration is missing")
    progress = min((update - decay_start_update) / decay_duration, 1.0)
    return 1.0 + progress * (lr_floor_ratio - 1.0)


def lr_schedule(cfg: TrainConfig) -> Callable[[int], float]:
    """Return warmup/stable/decay WSD independent of the stopping update."""
    return partial(
        _learning_rate_scale,
        warmup_steps=cfg.warmup_steps,
        decay_start_update=cfg.decay_start_update,
        decay_duration=cfg.decay_duration,
        lr_floor_ratio=cfg.lr_floor_ratio,
    )


class LearningRateScheduler(LambdaLR):
    def state_dict(self) -> dict[str, object]:
        # Torch 2.11 serializes a partial's attributes but omits a function's.
        # 059 format 4 stores schedule values in cfg and None in this record.
        # Remove this normalization when that checkpoint format is retired.
        state = super().state_dict()
        state["lr_lambdas"] = [None] * len(self.lr_lambdas)
        return state


def scaling_multipliers(cfg: TrainConfig) -> tuple[float, float]:
    return cfg.batch_size / cfg.reference_batch_size, cfg.target_positions / cfg.reference_positions


def scaled_adam_betas(cfg: TrainConfig) -> tuple[float, float]:
    batch_multiplier, duration_multiplier = scaling_multipliers(cfg)
    ratio = batch_multiplier / duration_multiplier
    betas = (1 - (1 - cfg.adam_beta1) * ratio, 1 - (1 - cfg.adam_beta2) * ratio)
    if any(not 0 <= beta < 1 for beta in betas):
        raise ValueError(f"scaled Adam betas are invalid: {betas}")
    return betas


def scaled_adam_epsilon(cfg: TrainConfig) -> float:
    batch_multiplier, duration_multiplier = scaling_multipliers(cfg)
    return cfg.adam_eps * math.sqrt(duration_multiplier / batch_multiplier)


@dataclass(frozen=True, slots=True)
class OptimizerRole:
    optimizer: Literal["muon", "adamw"]
    lr_kind: Literal["hidden", "input", "output", "vector"]
    decay: bool
    logical_splits: int = 1
    fan_in_multiplier: float = 1.0


def _is_final_readout(name: str) -> bool:
    return (
        (name.startswith("temporal.outputs.") and ".down." in name)
        or (name.startswith("temporal.trunk_outputs.") and ".down." in name)
        or name.startswith("value_head.down.")
    )


def _output_fan_in_multiplier(name: str, cfg: TrainConfig) -> float:
    if name.startswith("temporal.outputs."):
        return cfg.arch.group_head_dim / 128
    if name.startswith("temporal.trunk_outputs."):
        return cfg.arch.group_head_dim / 128
    if name.startswith("value_head.down."):
        return cfg.arch.value_hidden_dim / 128
    raise ValueError(f"{name!r} is not a final readout")


def optimizer_roles(model: ActionSequenceTransformer, cfg: TrainConfig) -> dict[str, OptimizerRole]:
    """Assign each parameter by its semantic role."""
    embedding_prefixes = (
        "codec.class_embeddings.",
        "cat_embeds.",
        "char_emb.",
        "stage_emb.",
        "item_type_emb.",
        "item_state_emb.",
        "player_embedding.",
        "temporal.offset_embedding.",
    )
    finite_prefixes = (
        "codec.semantic_projections.",
        "item_encoder.",
        "observation_encoder.",
        "player_projection.",
        "temporal.group_condition.",
    )
    roles: dict[str, OptimizerRole] = {}
    for name, parameter in model.named_parameters():
        if _is_final_readout(name):
            roles[name] = OptimizerRole(
                "adamw", "output", parameter.ndim >= 2, fan_in_multiplier=_output_fan_in_multiplier(name, cfg)
            )
        elif name.startswith("trunk.blocks."):
            splits = 3 if name.endswith("attn.c_attn.weight") else 1
            roles[name] = OptimizerRole(cfg.optimizer, "hidden", True, logical_splits=splits)
        elif name.startswith("temporal.blocks."):
            splits = 3 if name.endswith("qkv.weight") else 1
            roles[name] = OptimizerRole(cfg.optimizer, "hidden", True, logical_splits=splits)
        elif name.startswith("temporal.history_attention."):
            splits = 2 if name.endswith("key_value.weight") else 1
            roles[name] = OptimizerRole(cfg.optimizer, "hidden", True, logical_splits=splits)
        elif name == "temporal.token_projection.weight" or (
            name.startswith(("temporal.outputs.", "temporal.trunk_outputs.")) and name.endswith("up.weight")
        ):
            roles[name] = OptimizerRole(cfg.optimizer, "hidden", True)
        elif name == "value_head.up.weight":
            roles[name] = OptimizerRole(cfg.optimizer, "hidden", True, logical_splits=2)
        elif name.startswith(embedding_prefixes):
            roles[name] = OptimizerRole("adamw", "input", False)
        elif name.startswith((*finite_prefixes, "temporal.return_conditioner.")):
            roles[name] = OptimizerRole("adamw", "input" if parameter.ndim >= 2 else "vector", parameter.ndim >= 2)
        elif name == "temporal.token_projection.bias":
            roles[name] = OptimizerRole("adamw", "vector", False)
        else:
            raise RuntimeError(f"O59 has no optimizer role for {name} {tuple(parameter.shape)}")
    return roles


def _role_lr(role: OptimizerRole, cfg: TrainConfig) -> float:
    if role.optimizer == "muon":
        return cfg.muon_lr * cfg.muon_lr_multiplier
    batch_multiplier, duration_multiplier = scaling_multipliers(cfg)
    lr = cfg.adam_lr * math.sqrt(batch_multiplier / duration_multiplier)
    return lr / role.fan_in_multiplier if role.lr_kind == "output" else lr


def make_optimizer(model: ActionSequenceTransformer, cfg: TrainConfig) -> torch.optim.Optimizer:
    """Build the selected optimizer with O51's semantic learning-rate roles."""
    roles = optimizer_roles(model, cfg)
    named = dict(model.named_parameters())
    buckets: dict[tuple[object, ...], list[nn.Parameter]] = defaultdict(list)
    for name, role in roles.items():
        lr = _role_lr(role, cfg)
        key = (
            ("muon", lr, cfg.muon_weight_decay if role.decay else 0.0, role.logical_splits)
            if role.optimizer == "muon"
            else ("adamw", lr, cfg.adam_weight_decay if role.decay else 0.0)
        )
        buckets[key].append(named[name])
    groups: list[dict[str, object]] = []
    for key, parameters in buckets.items():
        if key[0] == "muon":
            groups.append(
                {
                    "params": parameters,
                    "lr": key[1],
                    "momentum": 0.95,
                    "weight_decay": key[2],
                    "use_muon": True,
                    "muon_scale_clamp_min_one": False,
                    "logical_splits": key[3],
                }
            )
        else:
            groups.append(
                {
                    "params": parameters,
                    "lr": key[1],
                    "betas": scaled_adam_betas(cfg),
                    "eps": scaled_adam_epsilon(cfg),
                    "weight_decay": key[2],
                    "update_clip_threshold": None,
                    "use_muon": False,
                }
            )
    if cfg.optimizer == "muon":
        return SingleDeviceMuonWithAuxAdam(groups)
    return torch.optim.AdamW(
        groups,
        betas=scaled_adam_betas(cfg),
        eps=scaled_adam_epsilon(cfg),
        fused=DEVICE == "cuda",
    )


def data_selection(cfg: TrainConfig) -> PhysicalShardSelection:
    """Return all policy-world-v8 train rows with their pinned identity."""
    if tuple(cfg.source_names) not in (
        tuple(source.name for source in streams.POLICY_WORLD_V8_SOURCES),
        ("ranked-anonymized-1-policy-world-v8",),
    ):
        raise ValueError("O59 selection requires the full corpus in registry order or ranked-anonymized-1 alone")
    sources = tuple(SourceRowSelection(name, streams.POLICY_WORLD_V8_TRAIN_REPLAYS[name]) for name in cfg.source_names)
    selection = PhysicalShardSelection.from_sources(sources)
    if selection.sha256 != cfg.selection_sha256:
        raise RuntimeError(f"policy-world-v8 selection hash changed: {selection.sha256} != {cfg.selection_sha256}")
    if selection.row_count != cfg.train_replays:
        raise RuntimeError(f"policy-world-v8 selection has {selection.row_count} rows, expected {cfg.train_replays}")
    return selection


def source_mixture_weights(cfg: TrainConfig) -> tuple[float, ...]:
    """Return the natural MDS replay-count mixture."""
    return tuple(float(streams.POLICY_WORLD_V8_TRAIN_REPLAYS[name]) for name in cfg.source_names)


def validate_batch_geometry(
    batch: TrainBatch | ReturnBatch, cfg: TrainConfig, expected_batch_size: int | None = None
) -> None:
    if isinstance(batch, ReturnBatch):
        expected = (batch.target.shape[0], cfg.arch.L_ctx)
        for name in RETURN_BATCH_FIELDS:
            value = getattr(batch, name)
            if value.shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
        for name in ("eligible", "available", "condition_present"):
            if getattr(batch, name).dtype != torch.bool:
                raise ValueError(f"{name} must be boolean")
        if bool((batch.condition_present & ~batch.available).any()):
            raise ValueError("conditioning cannot be present for unavailable labels")
        if not bool(torch.isfinite(batch.future_return[batch.available]).all()):
            raise ValueError("available return labels must be finite")
    if batch.target.shape[1:] != (cfg.arch.sample_chunk_length, ACTION_DIM):
        raise ValueError(
            f"target must be [B, {cfg.arch.sample_chunk_length}, {ACTION_DIM}], got {tuple(batch.target.shape)}"
        )
    batch_size = batch.target.shape[0]
    if expected_batch_size is not None and batch_size != expected_batch_size:
        raise ValueError(f"fixed training batch must contain {expected_batch_size} rows, got {batch_size}")
    if batch.context.ctx_pad.shape != (batch_size,):
        raise ValueError("ctx_pad shape does not match the batch")
    wrong = {
        name: tuple(value.shape)
        for name, value in batch.context.features.items()
        if value.shape[:2] != (batch_size, cfg.arch.L_ctx)
    }
    if wrong:
        raise ValueError(f"context features have the wrong geometry: {wrong}")


def cache_validation(loader: Iterable[ReturnBatch], n_samples: int) -> list[ReturnBatch]:
    print(f"[validation] caching {n_samples:,} samples", flush=True)
    started = time.monotonic()
    last_progress_log = started
    batches: list[ReturnBatch] = []
    count = 0
    for batch in loader:
        remaining = n_samples - count
        if remaining <= 0:
            break
        if batch.target.shape[0] > remaining:
            batch = batch.slice(remaining)
        batches.append(batch)
        count += batch.target.shape[0]
        now = time.monotonic()
        if count < n_samples and now - last_progress_log >= _STARTUP_LOG_INTERVAL_S:
            print(
                f"[validation] cached {count:,}/{n_samples:,} samples; {now - started:.1f}s elapsed",
                flush=True,
            )
            last_progress_log = now
    if count != n_samples:
        raise RuntimeError(f"validation yielded {count} samples, expected {n_samples}")
    print(f"[validation] cache complete: {count:,} samples in {time.monotonic() - started:.1f}s", flush=True)
    return batches


@dataclass(frozen=True, slots=True)
class Corpus:
    """Where the policy-world v8 sources and the player sidecar are read from.

    R2 and the Hugging Face mirror serve byte-identical index, stats, and sidecar
    files, and training validates their hashes, so the choice does not change the
    experiment.
    """

    sources: tuple[streams.StreamSource, ...]
    player_sidecar: Path
    from_huggingface: bool


def r2_corpus(cfg: TrainConfig) -> Corpus:
    return Corpus(
        sources=tuple(streams.BY_NAME[name] for name in cfg.source_names),
        player_sidecar=Path(cfg.player_sidecar_local),
        from_huggingface=False,
    )


def load_stats(cfg: TrainConfig, corpus: Corpus) -> dict[str, FeatureStats]:
    if tuple(cfg.source_names) != tuple(source.name for source in corpus.sources):
        raise ValueError("the corpus does not serve the configured sources in order")
    paths = []
    for source in corpus.sources:
        path = source.local_root / "stats.json"
        paths.append(path if path.is_file() else streams.pull_stats(source))
    return load_consolidated_mixture_stats(
        paths,
        source_mixture_weights(cfg),
        expected_mds_schema_version=cfg.mds_schema_version,
    )


def rng_state() -> dict[str, object]:
    """Capture every process RNG used by the training path."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: Mapping[str, object]) -> None:
    random.setstate(cast(tuple, state["python"]))
    np.random.set_state(cast(tuple, state["numpy"]))
    torch.set_rng_state(cast(Tensor, state["torch"]).cpu())
    cuda = cast(list[Tensor], state["cuda"])
    if len(cuda) != torch.cuda.device_count():
        raise ValueError("resume requires the same CUDA device count")
    if cuda:
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda])


@functools.cache
def run_provenance(cfg: TrainConfig, corpus: Corpus) -> dict[str, object]:
    """Resolve immutable code, data, artifact, optimizer, and environment identities."""
    root = Path(__file__).resolve().parents[1]
    git_sha = os.environ.get("HAL_GIT_SHA")
    if git_sha is None:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if re.fullmatch(r"[0-9a-f]{40}", git_sha) is None:
        raise RuntimeError(f"HAL_GIT_SHA must be a full lowercase Git SHA, got {git_sha!r}")
    statistics = {source.name: checkpoint_sha256(source.local_root / "stats.json") for source in corpus.sources}
    return {
        "schema_version": 1,
        "git_sha": git_sha,
        "experiment_id": _EXPERIMENT_ID,
        "source_selection_sha256": data_selection(cfg).sha256,
        "source_manifest_sha256": {
            name: streams.POLICY_WORLD_V8_TRAIN_MANIFEST_SHA256[name] for name in cfg.source_names
        },
        "source_statistics_sha256": statistics,
        "player_sidecar_sha256": cfg.player_sidecar_sha256,
        "player_vocab_sha256": cfg.player_vocab_sha256,
        "optimizer": {
            "muon_lr": cfg.muon_lr,
            "muon_momentum": 0.95,
            "muon_weight_decay": cfg.muon_weight_decay,
            "adam_lr": cfg.adam_lr,
            "adam_betas": scaled_adam_betas(cfg),
            "adam_epsilon": scaled_adam_epsilon(cfg),
            "adam_weight_decay": cfg.adam_weight_decay,
            "gradient_clip": cfg.grad_clip,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "device": DEVICE,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "lock_sha256": checkpoint_sha256(root / "uv.lock"),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        },
    }


def load_identity_sidecar(cfg: TrainConfig, corpus: Corpus) -> PlayerIdentitySidecar:
    if corpus.from_huggingface and not corpus.player_sidecar.is_file():
        streams.pull_huggingface_file(streams.HUGGINGFACE_PLAYER_SIDECAR, corpus.player_sidecar)
    return load_player_identity_artifact(
        corpus.player_sidecar,
        remote=cfg.player_sidecar_remote,
        expected_sha256=cfg.player_sidecar_sha256,
        expected_vocabulary_size=cfg.player_vocab_size,
        expected_vocabulary_sha256=cfg.player_vocab_sha256,
    )


def _collate_o59_batch(
    replay_ids: tuple[str, ...],
    columns: Mapping[str, np.ndarray],
    *,
    stats: dict[str, FeatureStats],
    projection: FeatureProjection,
    context_length: int,
    return_column: str,
    return_valid_column: str,
) -> ReturnBatch:
    batch = train_batch_from_columns(
        columns,
        stats=stats,
        L_ctx=context_length,
        extra=ITEM_PLAYER_COLUMNS,
        projection=projection,
    )
    batch = TrainBatch(batch.context, batch.target, replay_ids)
    next_frames = slice(1, context_length + 1)
    returns = columns[return_column][:, next_frames]
    eligible = columns[return_valid_column][:, next_frames]
    return ReturnBatch(
        batch,
        torch.from_numpy(np.ascontiguousarray(returns)),
        torch.from_numpy(np.ascontiguousarray(eligible)).bool(),
        torch.from_numpy(np.ascontiguousarray(columns["ego_return60"][:, :context_length])),
        torch.from_numpy(np.ascontiguousarray(columns["ego_return60_valid"][:, :context_length])).bool(),
        torch.from_numpy(np.ascontiguousarray(columns["ego_return60_valid"][:, :context_length])).bool(),
    )


def _require_loader_disk(loader: BufferedMDSReplayLoader[ReturnBatch]) -> None:
    required = loader.required_disk_bytes
    available = loader.disk_free_bytes
    if available < required:
        raise RuntimeError(
            "policy-world-v8 raw shards and the 256 GiB reserve do not fit: "
            f"required={required / 2**30:.1f} GiB, free={available / 2**30:.1f} GiB"
        )


def _make_train_loader(
    cfg: TrainConfig,
    stats: dict[str, FeatureStats],
    player_lookup: ReplayPlayerLookup,
    corpus: Corpus,
    *,
    qualification: bool = False,
) -> BufferedMDSReplayLoader[ReturnBatch]:
    selection = data_selection(cfg)
    adapter = MDSStorageAdapter(selection, sources=corpus.sources, download_retry=cfg.download_retry)
    adapter.validate_manifests(
        expected_sha256={name: streams.POLICY_WORLD_V8_TRAIN_MANIFEST_SHA256[name] for name in cfg.source_names},
        expected_index_version=cfg.mds_index_version,
        expected_schema_sha256=cfg.mds_manifest_schema_sha256,
        expected_rows={name: streams.POLICY_WORLD_V8_TRAIN_REPLAYS[name] for name in cfg.source_names},
    )
    projection = FeatureProjection(
        columns=ITEM_PLAYER_PROJECTION.columns
        | {cfg.awr.ego_return_column, cfg.awr.ego_return_valid_column, "ego_return60", "ego_return60_valid"},
    )
    train_loader = BufferedMDSReplayLoader[ReturnBatch](
        selection=selection,
        adapter=adapter,
        tasks=build_shard_plan(selection, adapter.manifests),
        data_protocol=cfg.data_protocol,
        source_manifest_sha256={
            name: streams.POLICY_WORLD_V8_TRAIN_MANIFEST_SHA256[name] for name in cfg.source_names
        },
        batch_transform=functools.partial(
            _collate_o59_batch,
            stats=stats,
            projection=projection,
            context_length=cfg.arch.L_ctx,
            return_column=cfg.awr.ego_return_column,
            return_valid_column=cfg.awr.ego_return_valid_column,
        ),
        batch_size=cfg.batch_size,
        replay_slots=cfg.replay_slots,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
        labels=ReturnLabels(
            returns_lib.PolicyReturnLabels(
                player_lookup=player_lookup,
                gamma=cfg.awr.gamma,
                damage_shaping=cfg.awr.damage_shaping,
                win_reward=cfg.awr.win_reward,
                stock_value=cfg.awr.stock_value,
                suffix=cfg.awr.return_suffix,
            )
        ),
        projection=projection,
        context_length=cfg.arch.L_ctx,
        chunk_length=cfg.arch.sample_chunk_length,
        windows_per_generation=cfg.windows_per_generation,
        replay_phase_block_batches=cfg.replay_phase_block_batches,
        schema_version=cfg.mds_schema_version,
        reserved_disk_bytes=cfg.reserved_disk_bytes,
        pin_memory=torch.cuda.is_available(),
        materialization_threads=0 if qualification else cfg.materialization_threads(),
    )
    try:
        _require_loader_disk(train_loader)
        if sum(train_loader.source_sample_counts.values()) != cfg.train_replays:
            raise ValueError("physical-shard loader does not expose every policy-world-v8 training row")
        if train_loader.minimum_replay_gap_batches < cfg.minimum_replay_gap_batches:
            raise ValueError("replay ring is too small for the 200-batch reuse-gap contract")
    except Exception:
        train_loader.close()
        raise
    return train_loader


def _make_loaders(
    cfg: TrainConfig,
    stats: dict[str, FeatureStats],
    corpus: Corpus,
    player_lookup: ReplayPlayerLookup | None = None,
) -> tuple[BufferedMDSReplayLoader[ReturnBatch], list[ReturnBatch]]:
    """Build buffered training and the fixed 059 validation cohort."""
    if player_lookup is None:
        player_lookup = ReplayPlayerLookup(load_identity_sidecar(cfg, corpus).by_replay)
    train_loader = _make_train_loader(cfg, stats, player_lookup, corpus)
    try:
        val_loader = make_validation_replay_loader(
            sources=corpus.sources,
            stats=stats,
            context_length=cfg.arch.L_ctx,
            chunk_length=cfg.arch.sample_chunk_length,
            batch_size=cfg.val_batch_size,
            seed=cfg.seed,
            cache_limit="1792gb",
            schema_version=cfg.mds_schema_version,
            extra=ITEM_PLAYER_COLUMNS,
            projection=FeatureProjection(
                columns=ITEM_PLAYER_PROJECTION.columns
                | {cfg.awr.ego_return_column, cfg.awr.ego_return_valid_column, "ego_return60", "ego_return60_valid"},
            ),
            batch_transform=functools.partial(collate_awr_batch, L_ctx=cfg.arch.L_ctx),
            replay_labels=ReturnLabels(
                returns_lib.PolicyReturnLabels(
                    player_lookup,
                    cfg.awr.gamma,
                    cfg.awr.damage_shaping,
                    cfg.awr.win_reward,
                    cfg.awr.stock_value,
                    cfg.awr.return_suffix,
                )
            ),
        )
        validation = cache_validation(val_loader, cfg.val_n_samples)
    except Exception:
        train_loader.close()
        raise
    return train_loader, validation


TEACHER_SHA = "0ff1daf80caa36a94a713c4ccba9223db8d7ba7c1379b5865bbc40b8a8c2f3ec"


def teacher_artifact(path: Path) -> ActionSequenceArtifact:
    if checkpoint_sha256(path) != TEACHER_SHA:
        raise ValueError("Production bundle mismatch")
    artifact = read_action_sequence_artifact(path)
    if artifact.model_config != ActionSequenceConfig():
        raise ValueError("Unexpected teacher architecture")
    return artifact


def frozen_teacher(artifact: ActionSequenceArtifact) -> ActionSequenceTransformer:
    with torch.device("meta"):
        teacher = ActionSequenceTransformer(artifact.model_config, artifact.vocabulary)
    teacher.load_state_dict(artifact.model_tensors, strict=True, assign=True)
    return teacher.requires_grad_(False).eval().to(DEVICE)


def forward_kl(student: Tensor, teacher: Tensor) -> Tensor:
    # Illegal actions have log probability -inf in both policies.
    masked = teacher.isneginf()
    t = teacher.detach().float().log_softmax(-1)
    s = student.float().log_softmax(-1)
    return (t.exp() * (t.masked_fill(masked, 0) - s.masked_fill(masked, 0))).sum(-1)


@dataclass(frozen=True, slots=True)
class Network:
    model: ActionSequenceTransformer
    trunk: Callable
    decoder: Callable


def network(model: ActionSequenceTransformer, compile_model: bool) -> Network:
    trunk: Callable = model.forward
    decoder: Callable = model.temporal.teacher_forced_logits_by_group
    if compile_model:
        model.trunk.resolve_attention(DEVICE)
        if model.trunk.attn_path != "varlen_flash":
            raise RuntimeError("Expected varlen flash attention")
        trunk = torch.compile(trunk, dynamic=False, fullgraph=True, mode="reduce-overhead")
        decoder = torch.compile(decoder, dynamic=False, fullgraph=True, mode="reduce-overhead")
    return Network(model, trunk, decoder)


def distill(
    student: Network, teacher: Network, batch: ReturnBatch, prefix: Tensor, weights: Tensor, *, diagnose: bool = False
) -> tuple[Tensor, dict[str, Tensor]]:
    observed, targets, valid = prepared_targets(student.model, batch)
    rows = torch.arange(prefix.shape[0], device=prefix.device)[:, None]
    local = prefix - 128
    y = targets[rows, local]
    pad = batch.context.ctx_pad
    args = (
        pad,
        prefix,
        observed[rows, local],
        y,
        batch.future_return[rows, prefix],
        batch.condition_present[rows, prefix],
    )
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=prefix.is_cuda):
        with torch.no_grad():
            ref_hidden = teacher.trunk(batch.context.features, pad)
            ref = teacher.decoder(ref_hidden, *args)
        hidden = student.trunk(batch.context.features, pad)
        logits = student.decoder(hidden, *args)
    kl = torch.stack([forward_kl(logits[g], ref[g]) for g in CONTROLLER_GROUP_NAMES], -1)
    policy = (kl.sum(-1) * weights).sum(-1).mean()

    def value(net: Network, h: Tensor) -> Tensor:
        return net.model.value_head(decoder_rmsnorm(h[:, 128:].detach()).float()).squeeze(-1)

    error = value(student, hidden) - value(teacher, ref_hidden)
    selected = batch.eligible[:, 128:] & valid
    mse = error.square().masked_fill(~selected, 0).sum() / selected.sum().clamp_min(1)
    loss = policy + mse / 150**2
    metrics = {"loss": loss.detach(), "kl": policy.detach(), "value_rmse": mse.detach().sqrt()}
    if diagnose:
        detail = kl.detach().mean((0, 1))
        for i, g in enumerate(CONTROLLER_GROUP_NAMES):
            for j, offset in enumerate(student.model.head_offsets):
                metrics[f"kl/{g}/{offset}"] = detail[j, i]
        metrics["deployed_kl"] = detail[3:7].sum(-1).mean()
        metrics["nll"] = student.model.temporal.nll_from_logits(logits, y).sum(-1).mean()
        metrics["invalid_mass"] = (
            logits["buttons"].float().softmax(-1).masked_fill(~ref["buttons"].isneginf(), 0).sum(-1).mean()
        )
    return loss, metrics


@torch.no_grad()
def validate(
    student: ActionSequenceTransformer, teacher: ActionSequenceTransformer, batches: list[ReturnBatch], weights: Tensor
) -> dict[str, float]:
    identity = IdentityMasker(0x0501D, 0.1)
    returns = ReturnMasker(0x059C0D, 0.2, enabled=True)
    sampler = PrefixSampler(0x059A11, DEVICE)
    results: dict[str, list[Tensor]] = defaultdict(list)
    student.eval()
    for item in batches:
        batch = returns(identity(item)).to(DEVICE)
        prefix = sampler.sample(batch.context.ctx_pad, length=256, suffix_start=128)
        _, metrics = distill(network(student, False), network(teacher, False), batch, prefix, weights, diagnose=True)
        for k, v in metrics.items():
            results[k].append(v)
    student.train()
    return {"val/" + k: float(torch.stack(v).mean()) for k, v in results.items()}


def collate_awr_batch(windows: list[dict], batch: TrainBatch, *, L_ctx: int) -> ReturnBatch:
    """Attach ``G_{t+1}`` and its validity mask to each context position."""
    next_frames = slice(1, L_ctx + 1)
    calibration = AWRCalibration()
    returns = np.stack([window[calibration.ego_return_column] for window in windows])[:, next_frames]
    eligible = np.stack([window[calibration.ego_return_valid_column] for window in windows])[:, next_frames]
    return ReturnBatch(
        batch=batch,
        returns=torch.from_numpy(np.ascontiguousarray(returns)),
        eligible=torch.from_numpy(np.ascontiguousarray(eligible)).bool(),
        future_return=torch.from_numpy(np.stack([window["ego_return60"][:L_ctx] for window in windows])),
        available=torch.from_numpy(np.stack([window["ego_return60_valid"][:L_ctx] for window in windows])).bool(),
        condition_present=torch.from_numpy(
            np.stack([window["ego_return60_valid"][:L_ctx] for window in windows])
        ).bool(),
    )


def state_digest(values: object) -> str:
    digest = hashlib.sha256()

    def consume(item: object) -> None:
        if isinstance(item, Tensor):
            digest.update(str((item.shape, item.dtype)).encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                consume(key)
                consume(cast(dict[object, object], item)[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                consume(child)
        else:
            digest.update(repr(item).encode())
        digest.update(b"\0")

    consume(values)
    return digest.hexdigest()


def upload(path: Path, run: str) -> None:
    client = r2.client(timeout_seconds=120, attempts=4)
    key = f"runs/{run}/{path.name}"
    digest = checkpoint_sha256(path)
    client.upload_file(str(path), r2.bucket(), key, ExtraArgs={"Metadata": {"sha256": digest}})
    info = client.head_object(Bucket=r2.bucket(), Key=key)
    if info["ContentLength"] != path.stat().st_size or info["Metadata"]["sha256"] != digest:
        raise RuntimeError("upload identity changed")
    print(f"Published {key} sha256={digest}", flush=True)


def train_segment(
    cfg: TrainConfig,
    run: str,
    teacher: Network,
    sidecar: PlayerIdentitySidecar,
    corpus: Corpus,
    loader: BufferedMDSReplayLoader[ReturnBatch],
    validation: list[ReturnBatch],
    *,
    stop: int,
    qualification: bool,
    resume: Path | None = None,
) -> tuple[str, str]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    identity = IdentityMasker(cfg.seed ^ 0x0501D, cfg.identity_dropout)
    returns = ReturnMasker(cfg.seed ^ 0x059C0D, cfg.return_dropout, enabled=True)
    sampler = PrefixSampler(cfg.seed ^ 0x059A11, DEVICE)
    calibration = ReturnCalibration(window_count=CALIBRATION_WINDOWS)
    student = network(make_model(cfg, sidecar.vocabulary).to(DEVICE), True)
    model = student.model
    if sum(p.numel() for p in model.parameters()) != 102206077:
        raise ValueError("O66 model size mismatch")
    optimizer = make_optimizer(model, cfg)
    scheduler = LearningRateScheduler(optimizer, lr_schedule(cfg))
    weights = torch.tensor(OFFSET_LOSS_WEIGHTS, device=DEVICE)
    provenance = run_provenance(cfg, corpus)
    metadata = {
        "format": _CHECKPOINT_FORMAT_VERSION,
        "experiment": _EXPERIMENT_ID,
        "teacher": TEACHER_SHA,
        "config": asdict(cfg),
        "provenance": provenance,
        "run": run,
        "qualification": qualification,
    }
    start = 0
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["metadata"] != metadata:
            raise ValueError("resume identity mismatch")
        start = saved["update"]
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["opt"])
        scheduler.load_state_dict(saved["sched"])
        loader.load_state_dict(saved["loader"])
        identity.load_state_dict(saved["identity"])
        returns.load_state_dict(saved["returns"])
        sampler.load_state_dict(saved["prefix"])
        calibration.load_state_dict(saved["calibration"])
        restore_rng(saved["rng"])
        del saved
    batch_hash = update_hash = ""
    with ExitStack() as stack:
        print("Starting replay ring", start, stop, flush=True)
        stream = DeviceBatchPrefetcher(loader, cfg, DEVICE, identity, return_masker=returns, calibration=calibration)
        print("First batch ready", flush=True)
        stack.callback(stream.close)
        timing_start = time.monotonic()
        last = start
        for update in range(start + 1, stop + 1):
            torch.compiler.cudagraph_mark_step_begin()
            batch, count = stream.next()
            cadence = 32 if qualification else cfg.ckpt_every
            boundary = min(stop, ((update - 1) // cadence + 1) * cadence)
            stream.fill_lookahead(boundary - update)
            optimizer.zero_grad(set_to_none=True)
            prefix = sampler.sample(batch.context.ctx_pad, length=256, suffix_start=128, validated_on_cpu=True)
            if count != prefix.numel():
                raise ValueError("invalid prefix count")
            if qualification and update == 33:
                batch_hash = state_digest((_return_batch_sha256(batch), prefix))
            loss, metrics = distill(student, teacher, batch, prefix, weights)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if qualification and update == 33:
                update_hash = state_digest((model.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
                print("resume comparison", batch_hash, update_hash, flush=True)
            if update % cfg.train_metrics_every == 0 or update in (1, 33, 64) or update == stop:
                data = {"train/" + key: float(v) for key, v in metrics.items()}
                data.update(
                    global_step=update,
                    grad_norm=float(norm),
                    examples_s=(update - last) * cfg.batch_size / (time.monotonic() - timing_start),
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                if not all(math.isfinite(x) for x in data.values()):
                    raise ValueError("nonfinite training metric")
                print(json.dumps(data), flush=True)
                if not qualification:
                    wandb.log(data, step=update, commit=update % cfg.val_every != 0)
                timing_start = time.monotonic()
                last = update
            if update == boundary:
                if not stream.drained:
                    raise RuntimeError("prefetch crossed snapshot")
                if not qualification or update == 32:
                    path = Path(f"step-{update:07d}.pt")
                    torch.save(
                        dict(
                            metadata=metadata,
                            update=update,
                            model=model.state_dict(),
                            opt=optimizer.state_dict(),
                            sched=scheduler.state_dict(),
                            loader=loader.state_dict(),
                            identity=identity.state_dict(),
                            returns=returns.state_dict(),
                            prefix=sampler.state_dict(),
                            calibration=calibration.state_dict(),
                            rng=rng_state(),
                        ),
                        path,
                    )
                    if not qualification:
                        upload(path, run)
                if not qualification and update % cfg.val_every == 0:
                    result = validate(model, teacher.model, validation, weights)
                    print(json.dumps(result), flush=True)
                    wandb.log(result, step=update, commit=True)
                if update < stop:
                    stream.fill_lookahead(min(cadence, stop - update))
            if update < stop:
                stream.stage_next()
    return batch_hash, update_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available() or "B200" not in torch.cuda.get_device_name() or torch.cuda.device_count() != 1:
        raise RuntimeError("O66 requires one B200")
    import signal

    signal.alarm(1560)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("high")
    cfg = TrainConfig()
    corpus = r2_corpus(cfg)
    print("Fetching teacher", flush=True)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        teacher_path = Path(tmp) / "teacher.halpolicy"
        r2.client(timeout_seconds=120, attempts=4).download_file(
            r2.bucket(), f"netplay/policies/{TEACHER_SHA}.halpolicy", str(teacher_path)
        )
        artifact = teacher_artifact(teacher_path)
        with zipfile.ZipFile(teacher_path) as bundle:
            expected_stats = json.loads(bundle.read("backend.json"))["source_stats_sha256"]
    stats = load_stats(cfg, corpus)
    provenance = run_provenance(cfg, corpus)
    if expected_stats != provenance["source_statistics_sha256"]:
        raise ValueError("Teacher normalization sources changed")
    sidecar = load_identity_sidecar(cfg, corpus)
    if sidecar.vocabulary.codes != artifact.vocabulary.codes:
        raise ValueError("Teacher identity ordering changed")
    teacher = network(frozen_teacher(artifact), True)
    print("Starting real-data qualification", flush=True)

    def segment(stop: int, qualification: bool, resume: Path | None = None) -> tuple[str, str]:
        if qualification:
            loader = _make_train_loader(cfg, stats, ReplayPlayerLookup(sidecar.by_replay), corpus, qualification=True)
            val: list[ReturnBatch] = []
        else:
            loader, val = _make_loaders(cfg, stats, corpus, ReplayPlayerLookup(sidecar.by_replay))
        with contextlib.closing(loader):
            return train_segment(
                cfg,
                args.run,
                teacher,
                sidecar,
                corpus,
                loader,
                val,
                stop=stop,
                qualification=qualification,
                resume=resume,
            )

    expected = segment(64, True)
    actual = segment(33, True, Path("step-0000032.pt"))
    if not all(expected) or actual != expected:
        raise RuntimeError(f"resume mismatch {expected} vs {actual}")
    Path("step-0000032.pt").unlink()
    print("Exact next batch and update verified", flush=True)
    signal.alarm(8 * 3600)
    with wandb.init(
        project="hal", name=args.run, config={"teacher": TEACHER_SHA, "config": asdict(cfg), "provenance": provenance}
    ) as tracking:
        print(tracking.url, flush=True)
        print(json.dumps(provenance), flush=True)
        segment(cfg.max_steps, False, args.resume)
    signal.alarm(0)


if __name__ == "__main__":
    main()
