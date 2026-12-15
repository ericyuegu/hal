"""Checkpointing, background publication, exact restore, and resume verification."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import io
import json
import math
import os
import platform
import random
import time
import zlib
from collections.abc import Iterator
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from experiments.o65 import sync
from experiments.o65.league import ExploiterState
from experiments.o65.league import LeagueEntry
from experiments.o65.league import league_payload
from experiments.o65.league import load_league_entry
from experiments.o65.math import ACTION_STATE_COUNT
from experiments.o65.math import _check_finite
from experiments.o65.policy import TransformerPolicy
from experiments.o65.rollout import NativePoolSnapshot
from experiments.o65.rollout import NativeSimulatorShard
from experiments.o65.rollout import encode_native_pool
from experiments.o65.trainer import PreparedUpdate
from experiments.o65.trainer import Trainer
from hal.eval.self_play_checkpoint import EVALUATION_FORMAT
from hal.eval.self_play_checkpoint import TRAINING_FORMAT
from hal.eval.self_play_checkpoint import TRAINING_VERSION
from hal.eval.self_play_checkpoint import evaluation_actor_path
from hal.eval.self_play_checkpoint import evaluation_checkpoint_metadata
from hal.eval.self_play_checkpoint import read_training_manifest
from hal.eval.self_play_checkpoint import sha256
from hal.sim import native
from hal.training import self_play_publication

CHECKPOINT_VERSION = TRAINING_VERSION


def _durable_file(directory: Path, payload: bytes, suffix: str) -> tuple[str, str]:
    digest = hashlib.sha256(payload).hexdigest()
    name = f"{digest}.{suffix}"
    target = directory / name
    temporary = directory / f".{name}.{os.getpid()}.partial"
    with temporary.open("wb") as output:
        output.write(payload)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, target)
    return name, digest


def _cuda_rng() -> list[Tensor]:
    if not torch.cuda.is_available():
        return []
    if sync.world_size() > 1:
        return [torch.cuda.get_rng_state()]
    return torch.cuda.get_rng_state_all()


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": str(torch.version.cuda),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "world_size": str(sync.world_size()),
        "tf32_matmul": str(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": str(torch.backends.cudnn.allow_tf32),
    }


def _configuration_identity(trainer: Trainer, *, before_ledge: bool = False) -> dict[str, object]:
    engine = trainer.engine
    model = trainer.policy.model
    schema = [(name, tuple(value.shape), str(value.dtype)) for name, value in model.state_dict().items()]
    training = dataclasses.asdict(trainer.config)
    del training["deterministic"]
    if before_ledge or not trainer.config.ledge_penalty:
        del training["ledge_penalty"]
    else:
        training["ledge_rule"] = "four_in_240_unchanged_center_vulnerable_v1"
    # Original O65 checkpoints charged KL in the return.
    if not training["actor_only_kl"]:
        del training["actor_only_kl"]
    identity: dict[str, object] = {
        "train": training,
        "sampler": dataclasses.asdict(engine.sampler.config),
        "schedule": dataclasses.asdict(engine.sampler.schedule),
        "seed": engine.sampler.rng.seed,
        "schema": schema,
        "execution_device": str(trainer.policy.device),
        "resume_contract": "execution_mode_independent_v2",
        "groups": [[s.match_ids for s in group] for group in engine.groups],
        "native_limits": [
            [s.max_frame if isinstance(s, NativeSimulatorShard) else None for s in group] for group in engine.groups
        ],
        "episode_reset": "shared_stocks_block_wait_v1",
        "rollout_storage": "dense_windows_v7",
        "selection_rng": "integer_counter_v4",
        "opponent_layout": "pfsp_league_slots_v2",
        "lane_roles": sorted(engine.lane_roles.items()),
    }
    if isinstance(trainer.policy, TransformerPolicy):
        identity["decision_kernels"] = "dense_tick_window_graph_v7"
        identity["reference_kernels"] = "actor_order_chunk_graph_v5"
        identity["decoder_precision"] = trainer.policy.model.decoder_precision
        identity["model"] = dataclasses.asdict(trainer.policy.model.cfg)
        identity["ranges"] = dataclasses.asdict(trainer.policy.model.ranges)
        identity["statistics"] = {key: dataclasses.asdict(value) for key, value in trainer.policy.statistics.items()}
    return identity


def _configuration_digest(trainer: Trainer, *, before_ledge: bool = False) -> str:
    return hashlib.sha256(
        json.dumps(_configuration_identity(trainer, before_ledge=before_ledge), sort_keys=True).encode()
    ).hexdigest()


def critic_metadata(trainer: Trainer) -> dict[str, str | int]:
    if isinstance(trainer.policy, TransformerPolicy):
        model = trainer.policy.model
        return {"kind": model.critic_kind, "hidden_dim": model.critic.hidden_dim, "depth": model.critic.depth}
    return {
        "kind": trainer.config.critic,
        "hidden_dim": trainer.config.critic_hidden_dim,
        "depth": trainer.config.critic_depth,
    }


@dataclasses.dataclass(frozen=True, slots=True)
class CheckpointSnapshot:
    update: int
    state: dict[str, object]
    simulators: tuple[tuple[str, bytes | NativePoolSnapshot], ...]
    actor: dict[str, object] | None
    manifest: dict[str, object]
    league: tuple[LeagueEntry, ...]


def _checkpoint_tensors(value: object) -> Iterator[Tensor]:
    if isinstance(value, Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _checkpoint_tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _checkpoint_tensors(child)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _checkpoint_tensors(getattr(value, field.name))


def capture_checkpoint(trainer: Trainer, provenance: dict[str, str]) -> CheckpointSnapshot:
    """Own every mutable byte before the next update can change it."""
    if torch.are_deterministic_algorithms_enabled() != trainer.config.deterministic:
        raise ValueError("checkpoint execution mode differs from the trainer configuration")
    if (
        not trainer.engine._initialized
        or trainer.engine.staggering
        or trainer.updating
        or trainer.engine.completed_update != trainer.update - 1
    ):
        raise ValueError("checkpoint requires a complete update boundary")
    required = {"git_sha", "checkpoint_sha256", "data_manifest_sha256", "simulator_sha256", "adapter_sha256"}
    if set(provenance) != required or any(not value for value in provenance.values()):
        raise ValueError("checkpoint provenance must identify source, BC checkpoint, data, simulator, and adapter")
    engine = trainer.engine
    state: dict[str, object] = {
        "version": CHECKPOINT_VERSION,
        "critic": critic_metadata(trainer),
        "execution": {
            "deterministic": trainer.config.deterministic,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
        "model": trainer.policy.model.state_dict(),
        "actor_optimizer": trainer.actor_optimizer.state_dict(),
        "critic_optimizer": trainer.critic_optimizer.state_dict(),
        "scheduler": trainer.scheduler.state_dict(),
        "reference": trainer.reference.model.state_dict(),
        "league": [
            {"entry_id": entry.entry_id, "update": entry.update, "sha256": entry.sha256} for entry in trainer.league
        ],
        "league_stock_shares": dict(trainer.league_stock_shares),
        "slot_entries": dict(trainer.slot_entries),
        "pool": engine.snapshot(),
        "clocks": engine.clocks,
        "cursor": engine.cursor,
        "sampler_cursor": engine.sampler.cursor,
        "lambda_max": engine.sampler.lambda_max,
        "update": trainer.update,
        "actor_steps": trainer.actor_steps,
        "warming": trainer.warming,
        "warmup_moments": trainer.warmup_moments,
        "warmup_action_histogram": trainer.warmup_action_histogram,
        "episode_metrics": trainer.episode_metrics,
        "partial_episodes": sorted(trainer.partial_episodes),
        "anchor_win_history": trainer.anchor_win_history,
        "memory_guard": (trainer.memory.first_checked, trainer.memory.actor_checked, trainer.memory.peaks),
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": _cuda_rng(),
        "counter_rng": {"seed": engine.sampler.rng.seed, "key": engine.sampler.rng.key},
    }
    if trainer.ledge_history:
        state["ledge_history_v1"] = trainer.ledge_history
    if trainer.exploiters:
        state["exploiters"] = {
            "format": "hal.o65.exploiters.v1",
            "warmup_slot_histograms": trainer.warmup_slot_histograms,
            "learners": [
                ExploiterState(
                    owner=learner.owner,
                    model=learner.policy.model.state_dict(),
                    actor_optimizer=learner.actor_optimizer.state_dict(),
                    critic_optimizer=learner.critic_optimizer.state_dict(),
                    scheduler=learner.scheduler.state_dict(),
                    warming=learner.warming,
                    warmup_moments=learner.warmup_moments,
                    actor_steps=learner.actor_steps,
                    started=learner.started,
                    age=learner.age,
                    training_updates=learner.training_updates,
                    stock_share=learner.stock_share,
                    retires=learner.retires,
                    banks=learner.banks,
                )
                for learner in trainer.exploiters
            ],
        }
    memo: dict[int, object] = {}
    for tensor in _checkpoint_tensors(state):
        if id(tensor) in memo:
            continue
        host = torch.empty_like(tensor, device="cpu", pin_memory=tensor.device.type == "cuda")
        host.copy_(tensor.detach(), non_blocking=tensor.device.type == "cuda")
        memo[id(tensor)] = host
    if trainer.policy.device.type == "cuda":
        torch.cuda.synchronize(trainer.policy.device)
    state = copy.deepcopy(state, memo)
    simulators: list[tuple[str, bytes | NativePoolSnapshot]] = []
    pending: list[tuple[str, NativeSimulatorShard, Future[tuple[native.NativeSnapshot, ...]]]] = []
    for group_id, group in enumerate(engine.groups):
        for shard_id, shard in enumerate(group):
            role = f"simulator_{group_id}_{shard_id}"
            if isinstance(shard, NativeSimulatorShard):
                pending.append((role, shard, shard.capture()))
            else:
                simulators.append((role, shard.save()))
    for role, shard, future in pending:
        simulators.append((role, NativePoolSnapshot(shard.match_ids, shard.max_frame, future.result())))
    actor: dict[str, object] | None = None
    if isinstance(trainer.policy, TransformerPolicy):
        actor = {
            **evaluation_checkpoint_metadata(
                trainer.policy.model,
                trainer.policy.statistics,
                provenance={
                    "reference_sha256": provenance["checkpoint_sha256"],
                    "git_sha": provenance["git_sha"],
                    "update": trainer.update,
                    "data_manifests": {"training": provenance["data_manifest_sha256"]},
                },
            ),
            "model": state["model"],
        }
    manifest: dict[str, object] = {
        "format": TRAINING_FORMAT,
        "version": CHECKPOINT_VERSION,
        "experiment": "065_selfplay_ppo",
        "update": trainer.update,
        "configuration_sha256": _configuration_digest(trainer),
        "environment": _environment(),
        "provenance": dict(provenance),
    }
    return CheckpointSnapshot(trainer.update, state, tuple(simulators), actor, manifest, tuple(trainer.league))


def _rank_manifests(index: Path, size: int) -> tuple[Path, ...]:
    return tuple(index.parent / f"rank-{rank}" / "checkpoints" / index.name for rank in range(size))


def _group_record(paths: tuple[Path, ...]) -> dict[str, object]:
    manifests = [read_training_manifest(path) for path in paths]
    first = manifests[0]
    if (
        first["environment"]["world_size"] != str(len(paths))
        or len({m["configuration_sha256"] for m in manifests}) != len(paths)
        or any(
            m["update"] != first["update"]
            or m["environment"] != first["environment"]
            or m["provenance"] != first["provenance"]
            or m["version"] != first["version"]
            for m in manifests
        )
        or paths[0].name != f"update-{first['update']:08d}.json"
    ):
        raise ValueError("inconsistent PPO rank checkpoints")
    return {
        "format": "hal.o65.synchronous.v1",
        "update": first["update"],
        "rank_manifest_sha256": [sha256(path) for path in paths],
    }


def rank_checkpoint(index: Path, rank: int, size: int) -> Path:
    """Require a complete, hash-bound group before opening a rank's own state."""
    if not 0 <= rank < size or size < 2:
        raise ValueError("invalid checkpoint rank or world size")
    paths = _rank_manifests(index, size)
    if json.loads(index.read_text()) != _group_record(paths):
        raise ValueError("PPO group checkpoint does not match rank manifests")
    return paths[rank]


def _write_manifest(target: Path, manifest: dict[str, object]) -> None:
    directory = target.parent
    temporary = directory / f".{target.name}.{os.getpid()}.partial"
    with temporary.open("w") as output:
        json.dump(manifest, output, sort_keys=True)
        output.flush()
        os.fsync(output.fileno())
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
        os.replace(temporary, target)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_checkpoint(snapshot: CheckpointSnapshot, directory: Path) -> Path:
    """Publish the manifest only after all immutable files are durable."""
    directory.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save(snapshot.state, buffer)
    name, digest = _durable_file(directory, buffer.getvalue(), "rank0.pt")
    shards = [{"name": name, "sha256": digest, "role": "training"}]
    for role, state in snapshot.simulators:
        payload = encode_native_pool(state) if isinstance(state, NativePoolSnapshot) else state
        name, digest = _durable_file(directory, zlib.compress(payload), "sim.zlib")
        shards.append({"name": name, "sha256": digest, "role": role})
    if snapshot.actor is not None:
        buffer = io.BytesIO()
        torch.save(snapshot.actor, buffer)
        name, digest = _durable_file(directory, buffer.getvalue(), "actor.pt")
        shards.append({"name": name, "sha256": digest, "role": "actor"})
    for entry in snapshot.league:
        name = f"{entry.sha256}.league.pt"
        if not (directory / name).exists():
            _, digest = _durable_file(
                directory, league_payload(entry.entry_id, entry.update, entry.weights), "league.pt"
            )
            if digest != entry.sha256:
                raise ValueError("league entry serialization changed after it was banked")
        shards.append({"name": name, "sha256": entry.sha256, "role": f"league_{entry.entry_id}"})
    manifest = {**snapshot.manifest, "shards": shards}
    target = directory / f"update-{snapshot.update:08d}.json"
    _write_manifest(target, manifest)
    if sync.world_size() > 1:
        # Each writer publishes its own manifest first. The last writer on the
        # shared host can see every rank. Concurrent writers produce the same index.
        index = directory.parent.parent / target.name
        paths = _rank_manifests(index, sync.world_size())
        if target != paths[sync.rank()]:
            raise ValueError("distributed checkpoint outside the rank directory")
        if all(path.is_file() for path in paths):
            _write_manifest(index, _group_record(paths))
    return target


def save_checkpoint(trainer: Trainer, directory: Path, provenance: dict[str, str]) -> Path:
    return write_checkpoint(capture_checkpoint(trainer, provenance), directory)


def _write_and_publish_checkpoint(
    snapshot: CheckpointSnapshot,
    directory: Path,
    publisher: self_play_publication.CheckpointPublisher | None,
    metadata: dict[Path, bytes] | None,
) -> float:
    started = time.perf_counter()
    checkpoint = write_checkpoint(snapshot, directory)
    if publisher is not None:
        publisher.submit(checkpoint, metadata=metadata)
        publisher.wait()
    return time.perf_counter() - started


class CheckpointWorker:
    """Keep one independent snapshot until its write and publication finish."""

    def __init__(
        self,
        directory: Path,
        provenance: dict[str, str],
        publisher: self_play_publication.CheckpointPublisher | None = None,
    ) -> None:
        self.directory = directory
        self.provenance = dict(provenance)
        self.publisher = publisher
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-write")
        self.pending: Future[float] | None = None
        self.failure: BaseException | None = None
        self.update = 0
        self.capture_seconds = 0.0

    def wait(self) -> None:
        if self.pending is None:
            if self.failure is not None:
                raise self.failure
            return
        waiting = not self.pending.done()
        started = time.perf_counter()
        if waiting:
            print(f"checkpoint_wait update={self.update}", flush=True)
        try:
            worker_seconds = self.pending.result()
        except BaseException as error:
            if self.failure is None:
                self.failure = error
            raise
        finally:
            self.pending = None
        wait_seconds = time.perf_counter() - started if waiting else 0.0
        print(
            f"checkpoint update={self.update} training_seconds={self.capture_seconds:.3f} "
            f"worker_seconds={worker_seconds:.3f} wait_seconds={wait_seconds:.3f}",
            flush=True,
        )

    def check(self) -> None:
        if self.pending is not None and self.pending.done():
            self.wait()
        elif self.failure is not None:
            raise self.failure

    def submit(self, trainer: Trainer) -> None:
        self.wait()
        started = time.perf_counter()
        snapshot = capture_checkpoint(trainer, self.provenance)
        metadata = self.publisher.capture_metadata() if self.publisher is not None else None
        self.capture_seconds = time.perf_counter() - started
        self.update = snapshot.update
        self.pending = self.executor.submit(
            _write_and_publish_checkpoint, snapshot, self.directory, self.publisher, metadata
        )

    def close(self) -> None:
        try:
            self.wait()
        finally:
            self.executor.shutdown(wait=True)


def restore_league(trainer: Trainer, saved: dict[str, object], paths: dict[str, Path]) -> list[LeagueEntry]:
    """Validate league metadata against hash-verified shards before loading any weights."""
    rows = saved.get("league")
    if (
        not isinstance(rows, list)
        or not 1 <= len(rows) <= trainer.config.max_league_size
        or any(not isinstance(row, dict) or set(row) != {"entry_id", "update", "sha256"} for row in rows)
    ):
        raise ValueError("invalid checkpoint league metadata")
    rows = cast(list[dict[str, object]], rows)
    update = saved["update"]
    ids = [row["entry_id"] for row in rows]
    updates = [row["update"] for row in rows]
    hashes = [row["sha256"] for row in rows]
    if (
        type(update) is not int
        or not all(type(entry_id) is int for entry_id in ids)
        or not all(type(value) is int for value in updates)
        or not all(isinstance(digest, str) for digest in hashes)
    ):
        raise ValueError("invalid checkpoint league metadata")
    ids, updates, hashes = cast(list[int], ids), cast(list[int], updates), cast(list[str], hashes)
    if (
        ids != sorted(set(ids))
        or ids[0] != 0
        or updates[0] != 0
        or any(not 0 <= value <= update for value in updates)
        or {role for role in paths if role.startswith("league_")} != {f"league_{entry_id}" for entry_id in ids}
        or any(
            paths[f"league_{entry_id}"].name != f"{digest}.league.pt"
            for entry_id, digest in zip(ids, hashes, strict=True)
        )
    ):
        raise ValueError("checkpoint league entries disagree with their shards")
    shares, slots = saved.get("league_stock_shares"), saved.get("slot_entries")
    if (
        not isinstance(shares, dict)
        or set(shares) != set(ids)
        or any(type(share) is not float or not 0 <= share <= 1 for share in shares.values())
        or not isinstance(slots, dict)
        or set(slots) != {0, 1, 2, 3}
        or cast(dict[int, object], slots)[0] != 0
        or any(entry_id not in ids for entry_id in slots.values())
    ):
        raise ValueError("invalid checkpoint league state")
    names = set(trainer.policy.model.state_dict())
    league = [
        load_league_entry(paths[f"league_{entry_id}"], entry_id, value, digest, names)
        for entry_id, value, digest in zip(ids, updates, hashes, strict=True)
    ]
    reference = cast(dict[str, Tensor], saved["reference"])
    if any(not torch.equal(value, reference[name]) for name, value in league[0].weights.items()):
        raise ValueError("checkpoint league entry zero is not pi_ref")
    return league


def restore_exploiters(trainer: Trainer, saved: dict[str, object]) -> None:
    state = saved.get("exploiters")
    if not trainer.exploiters:
        if state is not None:
            raise ValueError("unexpected checkpoint exploiter state")
        return
    if not isinstance(state, dict):
        raise ValueError("invalid checkpoint exploiter identity")
    state = cast(dict[str, object], state)
    if set(state) != {"format", "warmup_slot_histograms", "learners"} or state["format"] != "hal.o65.exploiters.v1":
        raise ValueError("invalid checkpoint exploiter identity")
    rows, histograms = state["learners"], state["warmup_slot_histograms"]
    if (
        not isinstance(rows, list)
        or len(rows) != len(trainer.exploiters)
        or not isinstance(histograms, Tensor)
        or histograms.shape != (4, ACTION_STATE_COUNT)
        or histograms.dtype != torch.int64
        or bool((histograms < 0).any())
    ):
        raise ValueError("invalid checkpoint exploiter schema")
    for learner, row in zip(trainer.exploiters, rows, strict=True):
        if not isinstance(row, ExploiterState) or row.owner != learner.owner:
            raise ValueError("checkpoint exploiter slot mismatch")
        if (
            any(
                type(value) is not int or value < 0
                for value in (row.age, row.training_updates, row.actor_steps, row.retires, row.banks)
            )
            or row.training_updates > row.age
            or not 0 <= row.stock_share <= 1
            or type(row.warming) is not bool
            or type(row.started) is not bool
        ):
            raise ValueError("invalid checkpoint exploiter progress")
        learner.policy.model.load_state_dict(row.model, strict=True)
        learner.actor_optimizer.load_state_dict(row.actor_optimizer)
        learner.critic_optimizer.load_state_dict(row.critic_optimizer)
        learner.scheduler.load_state_dict(row.scheduler)
        learner.warming = row.warming
        learner.warmup_moments = row.warmup_moments
        learner.actor_steps = row.actor_steps
        learner.started = row.started
        learner.age = row.age
        learner.training_updates = row.training_updates
        learner.stock_share = row.stock_share
        learner.retires = row.retires
        learner.banks = row.banks
    trainer.warmup_slot_histograms.copy_(histograms)


def restore_checkpoint(
    trainer: Trainer, manifest_path: Path, provenance: dict[str, str], *, ledge_parent_sha: str | None = None
) -> None:
    manifest = read_training_manifest(manifest_path)
    if manifest["version"] != CHECKPOINT_VERSION:
        raise ValueError(f"exact resume requires training checkpoint version {CHECKPOINT_VERSION}")
    # A reward branch must still match the exact parent recipe and binaries.
    branch = ledge_parent_sha is not None
    expected = provenance
    if ledge_parent_sha is not None:
        if (
            not trainer.config.ledge_penalty
            or len(ledge_parent_sha) != 40
            or any(c not in "0123456789abcdef" for c in ledge_parent_sha)
        ):
            raise ValueError("expected a ledge treatment and pinned parent SHA")
        expected = dict(provenance, git_sha=ledge_parent_sha)
    if manifest["configuration_sha256"] != _configuration_digest(trainer, before_ledge=branch):
        raise ValueError("resume configuration mismatch")
    if manifest["environment"] != _environment() or manifest["provenance"] != expected:
        raise ValueError("resume environment or checkpoint mismatch")
    paths: dict[str, Path] = {}
    for shard in manifest["shards"]:
        path = manifest_path.parent / shard["name"]
        if sha256(path) != shard["sha256"]:
            raise ValueError("checkpoint shard hash mismatch")
        paths[shard["role"]] = path
    expected_roles = {"training"} | {
        f"simulator_{g}_{s}" for g, group in enumerate(trainer.engine.groups) for s in range(len(group))
    }
    if isinstance(trainer.policy, TransformerPolicy):
        expected_roles.add("actor")
        evaluation_actor_path(manifest_path)
    if {role for role in paths if not role.startswith("league_")} != expected_roles:
        raise ValueError("checkpoint simulator topology mismatch")
    saved = torch.load(paths["training"], map_location="cpu", weights_only=False)
    if (
        type(saved["version"]) is not int
        or type(saved["update"]) is not int
        or saved["version"] != manifest["version"]
        or saved["update"] != manifest["update"]
    ):
        raise ValueError("checkpoint shard identity mismatch")
    history = saved.get("ledge_history_v1")
    if trainer.ledge_history and not branch:
        if (
            not isinstance(history, list)
            or len(history) != len(trainer.ledge_history)
            or any(
                not isinstance(value, Tensor) or value.shape != template.shape or value.dtype != torch.bool
                for value, template in zip(history, trainer.ledge_history, strict=True)
            )
        ):
            raise ValueError("invalid ledge history")
    elif "ledge_history_v1" in saved:
        raise ValueError("unexpected ledge history")
    histogram = saved.get("warmup_action_histogram")
    if (
        not isinstance(histogram, Tensor)
        or histogram.shape != (ACTION_STATE_COUNT,)
        or histogram.dtype != torch.int64
        or bool((histogram < 0).any())
    ):
        raise ValueError("invalid checkpoint warmup action histogram")
    if saved.get("critic") != critic_metadata(trainer):
        raise ValueError("resume critic metadata mismatch")
    league = restore_league(trainer, saved, paths)
    groups = len(trainer.engine.groups)
    frames = trainer.engine.sampler.schedule.rollout_frames
    initial_clock = math.ceil(trainer.config.head_start_frames / frames) * frames
    expected_clocks = [
        initial_clock + ((saved["update"] + groups - 1 - group) // groups) * frames for group in range(groups)
    ]
    if (
        not isinstance(saved["clocks"], list)
        or any(type(clock) is not int for clock in saved["clocks"])
        or saved["clocks"] != expected_clocks
        or type(saved["cursor"]) is not int
        or saved["cursor"] != saved["update"] % groups
    ):
        raise ValueError("checkpoint pool progress mismatch")
    for field in ("actor_steps", "sampler_cursor"):
        if type(saved[field]) is not int or saved[field] < 0:
            raise ValueError("checkpoint progress counters must be nonnegative integers")
    partial = saved.get("partial_episodes")
    streams = {2 * match + side for matches in trainer.engine.group_matches for match in matches for side in (0, 1)}
    if (
        not isinstance(partial, list)
        or any(
            not isinstance(pair, tuple)
            or len(pair) != 2
            or any(type(value) is not int or value < 0 for value in pair)
            or pair[0] not in streams
            or pair in saved["episode_metrics"]
            for pair in partial
        )
        or len(set(partial)) != len(partial)
        or (partial and not trainer.config.head_start_frames and not trainer.config.ledge_penalty)
    ):
        raise ValueError("invalid checkpoint partial episodes")
    counter = saved.get("counter_rng")
    if (
        not isinstance(counter, dict)
        or set(counter) != {"seed", "key"}
        or any(type(counter[name]) is not int for name in ("seed", "key"))
        or counter != {"seed": trainer.engine.sampler.rng.seed, "key": trainer.engine.sampler.rng.key}
    ):
        raise ValueError("checkpoint counter RNG key mismatch")
    execution = saved.get("execution")
    if (
        not isinstance(execution, dict)
        or set(execution) != {"deterministic", "cublas_workspace_config"}
        or type(execution["deterministic"]) is not bool
        or (
            execution["cublas_workspace_config"] is not None
            and not isinstance(execution["cublas_workspace_config"], str)
        )
    ):
        raise ValueError("invalid checkpoint execution mode")
    if "actor" in paths:
        published = torch.load(paths["actor"], map_location="cpu", weights_only=False)
        if (
            published.get("format") != EVALUATION_FORMAT
            or published.get("decoder_precision") != trainer.policy.model.decoder_precision
        ):
            raise ValueError("checkpoint evaluation actor precision or format mismatch")
        if isinstance(trainer.policy, TransformerPolicy):
            model = trainer.policy.model
            if (published.get("critic_kind"), published.get("critic_hidden_dim"), published.get("critic_depth")) != (
                model.critic_kind,
                model.critic.hidden_dim,
                model.critic.depth,
            ):
                raise ValueError("checkpoint evaluation actor critic mismatch")
        actor = published["model"]
        if actor.keys() != saved["model"].keys() or any(
            not torch.equal(value, saved["model"][name]) for name, value in actor.items()
        ):
            raise ValueError("checkpoint training state and evaluation actor disagree")
    if trainer.policy.device.type == "cuda":
        torch.cuda.synchronize(trainer.policy.device)
    trainer.updating = True
    trainer.policy.model.load_state_dict(saved["model"], strict=True)
    if isinstance(trainer.policy, TransformerPolicy):
        trainer.policy._prepare_wire_tables()
    trainer.actor_optimizer.load_state_dict(saved["actor_optimizer"])
    trainer.critic_optimizer.load_state_dict(saved["critic_optimizer"])
    trainer.scheduler.load_state_dict(saved["scheduler"])
    engine = trainer.engine
    weights = {entry.entry_id: entry.weights for entry in league}
    reference = trainer.reference
    engine.anchors.clear()
    for key, policy in enumerate((reference, *trainer.snapshot_slots)):
        policy.model.load_state_dict(weights[saved["slot_entries"][key]], strict=True)
        engine.anchors[key] = policy
    restore_exploiters(trainer, saved)
    engine.layout_anchors = [() for _ in engine.groups]
    trainer.reference = engine.anchors[0]
    for group_id, group in enumerate(engine.groups):
        for shard_id, shard in enumerate(group):
            shard.restore(zlib.decompress(paths[f"simulator_{group_id}_{shard_id}"].read_bytes()))
    engine.restore_pool(saved["pool"])
    engine.clocks = saved["clocks"]
    engine.cursor = saved["cursor"]
    engine.staggering = False
    trainer.league = league
    trainer.league_stock_shares = saved["league_stock_shares"]
    trainer.slot_entries = saved["slot_entries"]
    engine.sampler.cursor = saved["sampler_cursor"]
    engine.sampler.lambda_max = saved["lambda_max"]
    engine._initialized = True
    trainer.update = saved["update"]
    trainer.updating = False
    engine.completed_update = trainer.update - 1
    trainer.actor_steps = saved["actor_steps"]
    trainer.warming = saved["warming"]
    trainer.warmup_moments = saved["warmup_moments"]
    trainer.warmup_action_histogram.copy_(histogram)
    trainer.episode_metrics = saved["episode_metrics"]
    trainer.partial_episodes = set(cast(list[tuple[int, int]], partial))
    if branch:
        # A partial game spans two reward definitions. Exclude it from return diagnostics.
        trainer.partial_episodes.update(trainer.episode_metrics)
        trainer.episode_metrics.clear()
        for tensor in trainer.ledge_history:
            tensor.zero_()
    elif trainer.ledge_history:
        for dst, src in zip(trainer.ledge_history, history, strict=True):
            dst.copy_(src)
    trainer.anchor_win_history = saved["anchor_win_history"]
    trainer.memory.first_checked, trainer.memory.actor_checked, trainer.memory.peaks = saved["memory_guard"]
    trainer.policy.clear_caches()
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"])
    if torch.cuda.is_available():
        if sync.world_size() > 1:
            (state,) = saved["cuda_rng"]
            torch.cuda.set_rng_state(state)
        else:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])


def _state_hash(value: object) -> str:
    digest = hashlib.sha256()

    def visit(item: object) -> None:
        if isinstance(item, Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype, item.shape)).encode())
            digest.update(item.tobytes())
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            visit(type(item).__name__)
            visit(tuple((field.name, getattr(item, field.name)) for field in dataclasses.fields(item)))
        elif isinstance(item, bytes):
            digest.update(item)
        elif isinstance(item, dict):
            for key, child in item.items():
                visit(key)
                visit(child)
        elif isinstance(item, tuple | list):
            digest.update(str(len(item)).encode())
            for child in item:
                visit(child)
        elif item is None or isinstance(item, str | int | float | bool):
            digest.update(json.dumps(item).encode() + b"\x00")
        else:
            raise TypeError(f"unsupported resume diagnostic value: {type(item)}")

    visit(value)
    return digest.hexdigest()


def _batch_hash(batch: PreparedUpdate) -> str:
    table = batch.rollout.table
    store = table.store
    frames = torch.arange(len(store.records), device=table.device)[:, None] < store.lengths[None]
    states = table.valid | table.bootstrap
    return _state_hash(
        {
            "decisions": {
                field.name: getattr(batch.decisions, field.name) for field in dataclasses.fields(batch.decisions)
            },
            "selected": batch.selected,
            "steps": batch.steps,
            "placement_positions": batch.placement.positions,
            "values": batch.values,
            "advantages": batch.advantages,
            "targets": batch.targets,
            "behavior": batch.old.log_probs,
            "reference": None if batch.reference is None else batch.reference.log_probs,
            "state_mask": states,
            "metadata": table.integers[states],
            "conditions": table.conditions[states],
            "prefix": table.prefix[states],
            "opponent": table.opponent[states],
            "frames": (
                store.lengths,
                store.records[frames],
                store.actions[frames],
                store.rewards[frames],
                store.flags[frames],
            ),
            "episodes": tuple(dataclasses.asdict(result) for result in batch.rollout.results),
            "opponent_weights": batch.opponent_weights,
        }
    )


def _rng_hash() -> str:
    return _state_hash(
        (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            _cuda_rng(),
        )
    )


def _resume_state_hashes(trainer: Trainer) -> dict[str, str]:
    engine = trainer.engine
    result = {
        "model": _state_hash(trainer.policy.model.state_dict()),
        "actor_optimizer": _state_hash(trainer.actor_optimizer.state_dict()),
        "critic_optimizer": _state_hash(trainer.critic_optimizer.state_dict()),
        "scheduler": _state_hash(trainer.scheduler.state_dict()),
        "pool": _state_hash(engine.snapshot()),
        "simulators": _state_hash(tuple(shard.save() for group in engine.groups for shard in group)),
        "sampler": _state_hash((engine.sampler.cursor, engine.sampler.lambda_max, engine.sampler.rng)),
        "rng": _rng_hash(),
        "anchors": _state_hash({key: policy.model.state_dict() for key, policy in engine.anchors.items()}),
        "league": _state_hash(
            (
                [(entry.entry_id, entry.update, entry.sha256) for entry in trainer.league],
                trainer.league_stock_shares,
                trainer.slot_entries,
            )
        ),
        "progress": _state_hash(
            (
                engine.clocks,
                engine.cursor,
                engine.completed_update,
                engine.staggering,
                trainer.update,
                trainer.actor_steps,
                trainer.warming,
                trainer.warmup_moments,
                trainer.warmup_action_histogram,
                trainer.episode_metrics,
                trainer.ledge_history,
                sorted(trainer.partial_episodes),
                trainer.anchor_win_history,
                trainer.memory.first_checked,
                trainer.memory.actor_checked,
                trainer.memory.peaks,
            )
        ),
    }
    if trainer.exploiters:
        result["exploiters"] = _state_hash(
            (
                [
                    (
                        learner.actor_optimizer.state_dict(),
                        learner.critic_optimizer.state_dict(),
                        learner.scheduler.state_dict(),
                        learner.warming,
                        learner.warmup_moments,
                        learner.actor_steps,
                        learner.started,
                        learner.age,
                        learner.training_updates,
                        learner.stock_share,
                        learner.retires,
                        learner.banks,
                    )
                    for learner in trainer.exploiters
                ],
                trainer.warmup_slot_histograms,
            )
        )
    return result


def _update_tensors(trainer: Trainer) -> dict[str, Tensor]:
    tensors: dict[str, Tensor] = {}

    def visit(path: str, value: object) -> None:
        if isinstance(value, Tensor):
            _check_finite(path, value)
            tensors[path] = value.detach().to(device="cpu", copy=True)
        elif isinstance(value, dict):
            for key, child in value.items():
                visit(f"{path}/{key}", child)
        elif isinstance(value, tuple | list):
            for index, child in enumerate(value):
                visit(f"{path}/{index}", child)

    visit("model", trainer.policy.model.state_dict())
    visit("actor_optimizer", trainer.actor_optimizer.state_dict())
    visit("critic_optimizer", trainer.critic_optimizer.state_dict())
    for learner in trainer.exploiters:
        visit(f"exploiter{learner.owner}_model", learner.policy.model.state_dict())
        visit(f"exploiter{learner.owner}_actor_optimizer", learner.actor_optimizer.state_dict())
        visit(f"exploiter{learner.owner}_critic_optimizer", learner.critic_optimizer.state_dict())
    return tensors


@dataclasses.dataclass(frozen=True, slots=True)
class ResumeComparison:
    tensors: dict[str, dict[str, float | bool]]
    groups: dict[str, dict[str, float | bool]]

    @property
    def passed(self) -> bool:
        return all(row["passed"] for row in self.groups.values())


def _compare_resume_updates(
    first: dict[str, Tensor], second: dict[str, Tensor], resumed: dict[str, Tensor]
) -> ResumeComparison:
    """Compare a candidate update against two repeated controls from the same state.

    RMS error may reach twice the two-control spread plus eight dtype rounding
    units. Integer state must match exactly.
    """
    if first.keys() != second.keys() or first.keys() != resumed.keys():
        raise ValueError("next update tensor identities differ")
    tensors: dict[str, dict[str, float | bool]] = {}
    accumulated: dict[str, dict[str, float]] = {}
    for name, a in first.items():
        b, c = second[name], resumed[name]
        if a.shape != b.shape or a.shape != c.shape or a.dtype != b.dtype or a.dtype != c.dtype:
            raise ValueError(f"next update tensor schema differs: {name}")
        for value in (a, b, c):
            _check_finite(name, value)
        if not a.numel():
            continue
        root = name.split("/", 1)[0]
        group = f"{root}/{name.rsplit('/', 1)[-1]}" if root.endswith("_optimizer") else root
        totals = accumulated.setdefault(
            group,
            dict.fromkeys(
                (
                    "count",
                    "control_square",
                    "first_square",
                    "second_square",
                    "floor_square",
                    "control_max",
                    "error_max",
                    "floor_max",
                    "integer_mismatch",
                ),
                0.0,
            ),
        )
        if not a.is_floating_point():
            exact = torch.equal(a, b) and torch.equal(a, c)
            totals["integer_mismatch"] += float(not exact)
            tensors[name] = {"exact": exact}
            continue
        a, b, c = a.double(), b.double(), c.double()
        control = a - b
        first_error, second_error = a - c, b - c
        spread = float(control.abs().max())
        error = max(float(first_error.abs().max()), float(second_error.abs().max()))
        floor = 8 * torch.finfo(first[name].dtype).eps * max(float(a.abs().max()), float(b.abs().max()), 1e-3)
        control_square = float(control.square().sum())
        first_square, second_square = float(first_error.square().sum()), float(second_error.square().sum())
        if not all(
            math.isfinite(value) for value in (spread, error, floor, control_square, first_square, second_square)
        ):
            raise ValueError("resume comparison errors must be finite")
        tensors[name] = {
            "control_spread": spread,
            "error": error,
            "control_rms": math.sqrt(control_square / a.numel()),
            "error_rms": math.sqrt(max(first_square, second_square) / a.numel()),
        }
        totals["count"] += a.numel()
        totals["control_square"] += control_square
        totals["first_square"] += first_square
        totals["second_square"] += second_square
        totals["floor_square"] += a.numel() * floor**2
        totals["control_max"] = max(totals["control_max"], spread)
        totals["error_max"] = max(totals["error_max"], error)
        totals["floor_max"] = max(totals["floor_max"], floor)
    groups: dict[str, dict[str, float | bool]] = {}
    for name, totals in accumulated.items():
        if not all(math.isfinite(value) for value in totals.values()):
            raise ValueError("resume comparison totals must be finite")
        count = max(1.0, totals["count"])
        control_rms = math.sqrt(totals["control_square"] / count)
        error_rms = math.sqrt(max(totals["first_square"], totals["second_square"]) / count)
        tolerance_rms = 2 * control_rms + math.sqrt(totals["floor_square"] / count)
        tolerance_max = 2 * totals["control_max"] + totals["floor_max"]
        integer_equal = totals["integer_mismatch"] == 0
        groups[name] = {
            "control_rms": control_rms,
            "error_rms": error_rms,
            "tolerance_rms": tolerance_rms,
            "control_max": totals["control_max"],
            "error_max": totals["error_max"],
            "tolerance_max": tolerance_max,
            "integer_equal": integer_equal,
            "passed": integer_equal and error_rms <= tolerance_rms,
        }
    return ResumeComparison(tensors, groups)


def _clear_execution_caches(trainer: Trainer) -> None:
    for policy in (trainer.policy, *trainer.engine.anchors.values(), *trainer.snapshot_slots):
        policy.clear_caches()


def _schedule_hash(trainer: Trainer) -> str:
    return _state_hash(
        (
            trainer.scheduler.state_dict(),
            trainer.update,
            trainer.actor_steps,
            [
                (learner.scheduler.state_dict(), learner.actor_steps, learner.age, learner.training_updates)
                for learner in trainer.exploiters
            ],
        )
    )


def verify_checkpoint_resume(trainer: Trainer, output: Path, provenance: dict[str, str]) -> None:
    """Compare one live update against two repeated restored updates from the same boundary.

    Running two identical post-restore updates calibrates floating-point noise
    (control = resumed_1 - resumed_2) independently of any deterministic
    difference between live and restored state (error = live - resumed).
    """
    manifest = save_checkpoint(trainer, output / "checkpoints", provenance)
    boundary = _resume_state_hashes(trainer)
    started = time.perf_counter()
    runs: list[dict[str, Tensor]] = []
    batches: list[str] = []
    metrics: list[dict[str, float]] = []
    restored: list[dict[str, str]] = []
    schedules: list[str] = []
    try:
        # Run 0: uninterrupted live update (keeps active execution caches/graphs).
        batch, measured = trainer.run_update()
        batches.append(_batch_hash(batch))
        metrics.append(measured)
        runs.append(_update_tensors(trainer))
        schedules.append(_schedule_hash(trainer))
        del batch
        # Runs 1 & 2: two independent cold restores from the saved checkpoint.
        for _ in range(2):
            restore_checkpoint(trainer, manifest, provenance)
            restored.append(_resume_state_hashes(trainer))
            if restored[-1] != boundary:
                changed = [name for name in boundary if restored[-1][name] != boundary[name]]
                raise ValueError(f"checkpoint did not restore exact state: {changed}")
            _clear_execution_caches(trainer)
            trainer.capture_startup()
            batch, measured = trainer.run_update()
            batches.append(_batch_hash(batch))
            metrics.append(measured)
            runs.append(_update_tensors(trainer))
            schedules.append(_schedule_hash(trainer))
            del batch
        # Calibrate noise between the two restored runs, then check live vs restored.
        comparisons = _compare_resume_updates(runs[1], runs[2], runs[0])
        passed = comparisons.passed and len(set(schedules)) == 1
        model_errors = [
            float(row.get("error", 0.0))
            for name, row in comparisons.tensors.items()
            if name.startswith("model/") or "_model/" in name
        ]
        report = {
            "format": "hal.o65.resume-check.v6",
            "manifest": str(manifest),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "boundary": boundary,
            "restored": restored,
            "next_batch_sha256": batches,
            "next_scheduler_sha256": schedules,
            "tolerance": "RMS per model/optimizer-state family: 2 * two-restored-control spread + 8 dtype rounding units",
            "comparisons": comparisons.tensors,
            "groups": comparisons.groups,
            "maximum_parameter_error": max(model_errors, default=0.0),
            "live_metrics": metrics[0],
            "resumed_metrics": metrics[1:],
            "passed": passed,
            "elapsed_seconds": time.perf_counter() - started,
        }
        (output / "resume-check.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        if not passed:
            raise ValueError(f"native resume exceeded measured update noise; see {output / 'resume-check.json'}")
    finally:
        restore_checkpoint(trainer, manifest, provenance)
        _clear_execution_caches(trainer)
