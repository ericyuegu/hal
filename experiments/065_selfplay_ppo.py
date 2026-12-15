"""Train a self-play actor with delayed actions and KL-regularized PPO."""

# Experiments stay source-only; insert the repo root before importing experiments.o65.*.
# ruff: noqa: E402

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from experiments.o65 import sync
from experiments.o65.checkpoint import CHECKPOINT_VERSION
from experiments.o65.checkpoint import CheckpointSnapshot
from experiments.o65.checkpoint import CheckpointWorker
from experiments.o65.checkpoint import ResumeComparison
from experiments.o65.checkpoint import _batch_hash
from experiments.o65.checkpoint import _compare_resume_updates
from experiments.o65.checkpoint import _configuration_digest
from experiments.o65.checkpoint import _configuration_identity
from experiments.o65.checkpoint import _durable_file
from experiments.o65.checkpoint import _environment
from experiments.o65.checkpoint import _resume_state_hashes
from experiments.o65.checkpoint import _state_hash
from experiments.o65.checkpoint import _update_tensors
from experiments.o65.checkpoint import capture_checkpoint
from experiments.o65.checkpoint import critic_metadata
from experiments.o65.checkpoint import rank_checkpoint
from experiments.o65.checkpoint import restore_checkpoint
from experiments.o65.checkpoint import restore_exploiters
from experiments.o65.checkpoint import restore_league
from experiments.o65.checkpoint import save_checkpoint
from experiments.o65.checkpoint import verify_checkpoint_resume
from experiments.o65.checkpoint import write_checkpoint
from experiments.o65.league import LEAGUE_FORMAT
from experiments.o65.league import ExploiterState
from experiments.o65.league import LeagueEntry
from experiments.o65.league import Learner
from experiments.o65.league import league_entry
from experiments.o65.league import league_payload
from experiments.o65.league import load_league_entry
from experiments.o65.math import ACTION_STATE_COUNT
from experiments.o65.math import CODEC_FACTOR_INDICES
from experiments.o65.math import DECODE_GROUP_INDICES
from experiments.o65.math import FACTOR_ORDER
from experiments.o65.math import GAE_LAMBDA
from experiments.o65.math import MAX_REPLAN
from experiments.o65.math import SMASH_ACTION_STATES
from experiments.o65.math import AdvantageStatistics
from experiments.o65.math import AdvantageTargets
from experiments.o65.math import CounterRng
from experiments.o65.math import DecisionBatch
from experiments.o65.math import DecisionReduction
from experiments.o65.math import DelayReplan
from experiments.o65.math import ScheduleConfig
from experiments.o65.math import _decision_mean
from experiments.o65.math import advantage_moments
from experiments.o65.math import advantage_statistics
from experiments.o65.math import categorical_kl
from experiments.o65.math import critic_loss
from experiments.o65.math import dense_advantages
from experiments.o65.math import development_config
from experiments.o65.math import executed_factor_mask
from experiments.o65.math import explained_variance
from experiments.o65.math import production_config
from experiments.o65.math import regularized_reward
from experiments.o65.policy import BLOCK
from experiments.o65.policy import CHARACTER
from experiments.o65.policy import CLOCK
from experiments.o65.policy import CRITIC_FEATURE_NAMES
from experiments.o65.policy import DELAY
from experiments.o65.policy import EPISODE
from experiments.o65.policy import IDENTITY
from experiments.o65.policy import LANE
from experiments.o65.policy import LENGTH
from experiments.o65.policy import MATCH
from experiments.o65.policy import NATIVE_COLUMN_LAYOUT
from experiments.o65.policy import OPP_DELAY
from experiments.o65.policy import OPP_LENGTH
from experiments.o65.policy import OPP_REPLAN
from experiments.o65.policy import REPLAN
from experiments.o65.policy import REPLAY_SLOT_NAMES
from experiments.o65.policy import SIDE
from experiments.o65.policy import STAGE
from experiments.o65.policy import START
from experiments.o65.policy import STREAM
from experiments.o65.policy import UPDATE
from experiments.o65.policy import ActionRing
from experiments.o65.policy import CriticFeatures
from experiments.o65.policy import DenseRollout
from experiments.o65.policy import DeviceFrameBlock
from experiments.o65.policy import FrameStore
from experiments.o65.policy import LoopPolicy
from experiments.o65.policy import PolicyEvaluation
from experiments.o65.policy import ReplayBatch
from experiments.o65.policy import ShardFrames
from experiments.o65.policy import TickInputs
from experiments.o65.policy import TickLayout
from experiments.o65.policy import TransformerPolicy
from experiments.o65.policy import _take_features
from experiments.o65.policy import concatenate_replays
from experiments.o65.policy import decision_batch as _table_decision_batch
from experiments.o65.policy import factor_kl
from experiments.o65.policy import replay_batch
from experiments.o65.policy import take_replay_windows
from experiments.o65.policy import window_evaluation
from experiments.o65.policy import window_indices
from experiments.o65.rollout import BufferStaging
from experiments.o65.rollout import BufferTiming
from experiments.o65.rollout import EpisodeResult
from experiments.o65.rollout import MatchState
from experiments.o65.rollout import NativePoolSnapshot
from experiments.o65.rollout import NativeSimulatorShard
from experiments.o65.rollout import PoolGroupSnapshot
from experiments.o65.rollout import PoolMatchSnapshot
from experiments.o65.rollout import PoolSnapshot
from experiments.o65.rollout import Rollout
from experiments.o65.rollout import RolloutBuffer
from experiments.o65.rollout import RolloutEngine
from experiments.o65.rollout import ShardTiming
from experiments.o65.rollout import SimulatorShard
from experiments.o65.rollout import concatenate_shard_frames
from experiments.o65.rollout import encode_native_pool
from experiments.o65.rollout import group_opponents
from experiments.o65.rollout import opponent_slots
from experiments.o65.rollout import self_play_heavy_opponent_slots
from experiments.o65.sampling import Episode
from experiments.o65.sampling import EpisodeSampler
from experiments.o65.sampling import IdentityCount
from experiments.o65.sampling import Matchup
from experiments.o65.sampling import PlayerEpisode
from experiments.o65.sampling import SamplerConfig
from experiments.o65.sampling import percentile_bin
from experiments.o65.sampling import read_native_sampler
from experiments.o65.tracing import MatchTracer
from experiments.o65.trainer import ActorStaging
from experiments.o65.trainer import GradientNoise
from experiments.o65.trainer import HeadStart
from experiments.o65.trainer import PhaseMemory
from experiments.o65.trainer import PreparedUpdate
from experiments.o65.trainer import TrainConfig
from experiments.o65.trainer import Trainer
from experiments.o65.trainer import WindowPlacement
from experiments.o65.trainer import action_state_histogram
from experiments.o65.trainer import action_statistics
from experiments.o65.trainer import collapse_statistics
from experiments.o65.trainer import frame_components
from experiments.o65.trainer import gradient_metrics
from experiments.o65.trainer import make_actor_optimizer
from experiments.o65.trainer import parameter_metrics
from experiments.o65.trainer import place_windows
from experiments.o65.trainer import reward_component_metrics
from experiments.o65.trainer import training_frame_rewards
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint
from hal.eval.self_play_checkpoint import sha256
from hal.inference import compile_cache
from hal.inference.cuda_graph import CapturedCall
from hal.inference.cuda_graph import CapturePool
from hal.inference.cuda_graph import count_compilation_starts
from hal.models.replay_actor import ActorLoss
from hal.models.replay_actor import ActorTargets
from hal.models.replay_actor import actor_loss
from hal.models.self_play import ConditioningRanges
from hal.models.self_play import DecoderPrecision
from hal.models.self_play import validate_decoder_precision
from hal.models.window_replay import ReplayCriticFeatures
from hal.models.window_replay import ReplayOutput
from hal.sim import native
from hal.sim import native_bridge
from hal.training import self_play_publication

__all__ = [
    "ACTION_STATE_COUNT",
    "BLOCK",
    "CHARACTER",
    "CHECKPOINT_VERSION",
    "CLOCK",
    "CODEC_FACTOR_INDICES",
    "CRITIC_FEATURE_NAMES",
    "DECODE_GROUP_INDICES",
    "DELAY",
    "EPISODE",
    "FACTOR_ORDER",
    "GAE_LAMBDA",
    "IDENTITY",
    "LANE",
    "LEAGUE_FORMAT",
    "LENGTH",
    "MATCH",
    "MAX_REPLAN",
    "NATIVE_COLUMN_LAYOUT",
    "OPP_DELAY",
    "OPP_LENGTH",
    "OPP_REPLAN",
    "REPLAN",
    "REPLAY_SLOT_NAMES",
    "SIDE",
    "SMASH_ACTION_STATES",
    "STAGE",
    "START",
    "STREAM",
    "UPDATE",
    "ActionRing",
    "ActorLoss",
    "ActorStaging",
    "ActorTargets",
    "AdvantageStatistics",
    "AdvantageTargets",
    "BufferStaging",
    "BufferTiming",
    "CapturePool",
    "CapturedCall",
    "CheckpointSnapshot",
    "CheckpointWorker",
    "ConditioningRanges",
    "CounterRng",
    "CriticFeatures",
    "DecisionBatch",
    "DecisionReduction",
    "DelayReplan",
    "DenseRollout",
    "DeviceFrameBlock",
    "Episode",
    "EpisodeResult",
    "EpisodeSampler",
    "ExploiterState",
    "FrameStore",
    "GradientNoise",
    "HeadStart",
    "IdentityCount",
    "LeagueEntry",
    "Learner",
    "LoopPolicy",
    "MatchState",
    "MatchTracer",
    "Matchup",
    "NativeCli",
    "NativePoolSnapshot",
    "NativeSimulatorShard",
    "PhaseMemory",
    "PlayerEpisode",
    "PolicyEvaluation",
    "PoolGroupSnapshot",
    "PoolMatchSnapshot",
    "PoolSnapshot",
    "PreparedUpdate",
    "ReplayBatch",
    "ReplayCriticFeatures",
    "ReplayOutput",
    "ResumeComparison",
    "Rollout",
    "RolloutBuffer",
    "RolloutEngine",
    "SamplerConfig",
    "ScheduleConfig",
    "ShardFrames",
    "ShardTiming",
    "SimulatorShard",
    "TickInputs",
    "TickLayout",
    "TrainConfig",
    "Trainer",
    "TransformerPolicy",
    "WindowPlacement",
    "_batch_hash",
    "_compare_resume_updates",
    "_configuration_digest",
    "_configuration_identity",
    "_decision_mean",
    "_durable_file",
    "_environment",
    "_resume_state_hashes",
    "_state_hash",
    "_take_features",
    "_update_tensors",
    "action_state_histogram",
    "action_statistics",
    "actor_loss",
    "advantage_moments",
    "advantage_statistics",
    "capture_checkpoint",
    "categorical_kl",
    "collapse_statistics",
    "concatenate_replays",
    "concatenate_shard_frames",
    "critic_loss",
    "critic_metadata",
    "decision_batch",
    "dense_advantages",
    "development_config",
    "encode_native_pool",
    "executed_factor_mask",
    "explained_variance",
    "factor_kl",
    "frame_components",
    "gradient_metrics",
    "league_entry",
    "league_payload",
    "load_league_entry",
    "main",
    "make_actor_optimizer",
    "native",
    "opponent_slots",
    "parameter_metrics",
    "percentile_bin",
    "place_windows",
    "print_progress",
    "production_config",
    "read_native_sampler",
    "regularized_reward",
    "replay_batch",
    "restore_checkpoint",
    "restore_exploiters",
    "restore_league",
    "reward_component_metrics",
    "run_training",
    "save_checkpoint",
    "self_play_heavy_opponent_slots",
    "take_replay_windows",
    "train_native",
    "training_frame_rewards",
    "verify_checkpoint_resume",
    "window_evaluation",
    "window_indices",
    "write_checkpoint",
]


def decision_batch(rollout: Rollout) -> DecisionBatch:
    return _table_decision_batch(rollout.table, rollout.ids)


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def print_progress(metrics: dict[str, float], *, warming: bool) -> None:
    games = int(metrics.get("gameplay/pi_ref_count_32_updates", 0))
    win_rate = f"{metrics['gameplay/pi_ref_win_rate_32_updates']:.3f}" if games else "n/a"
    gib = 1024**3
    print(
        f"update={int(metrics['global_step'])} warming={int(warming)} "
        f"seconds={metrics['systems/update_seconds']:.3f} "
        f"compiles={int(metrics['systems/post_startup_compiles'])} "
        f"captures={int(metrics['systems/post_startup_captures'])} "
        f"rollout={metrics['systems/rollout_seconds']:.3f} "
        f"preparation={metrics['systems/preparation_seconds']:.3f} "
        f"actor={metrics.get('systems/actor_seconds', 0):.3f} "
        f"critic={metrics['systems/critic_seconds']:.3f} "
        f"match_frames/s={metrics['systems/match_frames_per_second']:.1f} "
        f"kl/frame={metrics['policy/kl_per_frame']:.6g} "
        f"ev={metrics['critic/explained_variance']:.4f} "
        f"pi_ref_win32={win_rate} games={games} "
        f"peak_allocated_gib={metrics.get('systems/peak_allocated_bytes', 0) / gib:.3f} "
        f"peak_reserved_gib={metrics.get('systems/peak_reserved_bytes', 0) / gib:.3f}",
        flush=True,
    )


def run_training(
    trainer: Trainer,
    updates: int,
    output: Path,
    provenance: dict[str, str],
    *,
    wandb_project: str | None = None,
    run_configuration: dict[str, object] | None = None,
    publisher: self_play_publication.CheckpointPublisher | None = None,
    head_start: HeadStart | None = None,
    trace_matches: int = 0,
) -> None:
    import wandb

    if type(trace_matches) is not int or trace_matches < 0:
        raise ValueError("trace matches must be a nonnegative integer")
    if updates <= trainer.update:
        raise ValueError("updates must exceed the restored update cursor")
    output.mkdir(parents=True, exist_ok=True)
    trainer.memory.output = output
    sampler = trainer.engine.sampler.config
    prior = (
        f"fixed u={sampler.fixed_percentile}"
        if sampler.fixed_percentile is not None
        else f"independent per-player clipped Beta({sampler.percentile_alpha:g},{sampler.percentile_beta:g}) u"
    )
    league = (
        "fixed reference opponent"
        if trainer.config.lane_layout == "reference_only"
        else f"{trainer.config.league_selection} league rotation every {trainer.config.snapshot_interval} updates "
        f"with opponent weight power {trainer.config.opponent_weight_power:g}"
    )
    resolved: dict[str, object] = {
        "configuration_sha256": _configuration_digest(trainer),
        "environment": _environment(),
        "provenance": provenance,
        "train": dataclasses.asdict(trainer.config),
        "sampler": dataclasses.asdict(trainer.engine.sampler.config),
        "schedule": dataclasses.asdict(trainer.engine.sampler.schedule),
        "returns": {
            "reward": (
                "120 per stock and 50 more on the deciding stock; "
                f"damage weight {trainer.config.damage_reward:g} times (percent dealt minus percent taken)"
            ),
            "kl_in_return": not trainer.config.actor_only_kl,
            "gamma_per_frame": trainer.config.gamma,
            "gae_lambda_per_frame": GAE_LAMBDA,
            "critic": critic_metadata(trainer),
        },
        "treatment": (
            "KL-regularized joint PPO with "
            f"{trainer.config.advantage_scale} advantage sigma; "
            f"{trainer.config.lane_layout} lanes; {league}; {prior}"
        ),
        "control": "frozen pi_ref with matched sampling, starts, episode u, and schedules",
        "invariants": "BC checkpoint, representation, data, simulator, adapter, reward, evaluation seeds",
        "run": run_configuration,
        "trace_matches": trace_matches,
    }
    if trace_matches:
        trainer.engine.match_tracer = MatchTracer(trainer.engine, trace_matches, output / "traces", resolved)
    if isinstance(trainer.policy, TransformerPolicy):
        resolved["decoder_precision"] = trainer.policy.model.decoder_precision
    resolved["warmup_action_histogram"] = trainer.warmup_action_histogram.tolist()
    resolved["calibrated_lambda_max"] = trainer.engine.sampler.lambda_max
    _write_json_atomic(output / "resolved.json", resolved)
    with wandb.init(project=wandb_project, mode="disabled" if wandb_project is None else "online", config=resolved):
        wandb.define_metric("global_step")
        wandb.define_metric("*", step_metric="global_step")
        if head_start is not None:
            metrics = head_start.metrics()
            _write_json_atomic(output / "head-start.json", {**dataclasses.asdict(head_start), "metrics": metrics})
            wandb.log({"global_step": trainer.update, **metrics})
            print(f"head_start_ended seconds={head_start.seconds:.3f}", flush=True)
        with (
            contextlib.closing(CheckpointWorker(output / "checkpoints", provenance, publisher)) as checkpoints,
            (output / "metrics.jsonl").open("a") as log,
        ):
            while trainer.update < updates:
                checkpoints.check()
                warming = trainer.warming
                batch, metrics = trainer.run_update()
                del batch
                print_progress(metrics, warming=warming)
                if warming or metrics.get("train/warmup_ended"):
                    resolved["warmup_action_histogram"] = trainer.warmup_action_histogram.tolist()
                    resolved["calibrated_lambda_max"] = trainer.engine.sampler.lambda_max
                    _write_json_atomic(output / "resolved.json", resolved)
                if metrics.get("train/warmup_ended"):
                    print(
                        f"critic_warmup_ended update={trainer.update} "
                        f"lambda_max={trainer.engine.sampler.lambda_max:.6g}",
                        flush=True,
                    )
                wandb.log(metrics)
                log.write(json.dumps(metrics, sort_keys=True) + "\n")
                log.flush()
                if trainer.update % trainer.config.checkpoint_interval == 0 or trainer.update == updates:
                    sync.verify_replicas(trainer.policy.model, trainer.update, trainer.actor_steps)
                    checkpoints.submit(trainer)
    trainer.engine.match_tracer = None


@dataclasses.dataclass(frozen=True, slots=True)
class NativeCli:
    checkpoint: Path
    sampler: Path
    output: Path
    data_dir: Path
    cpus: tuple[int, ...]
    updates: int
    groups: int = 4
    matches_per_shard: int = 16
    trace_matches: int = 0
    device: str = "cuda"
    max_frame: int = 28800
    resume: Path | None = None
    ledge_parent_sha: str | None = None
    training: TrainConfig = TrainConfig()
    verify_resume: bool = False
    verify_only: bool = False
    wandb_project: str | None = None
    decoder_precision: DecoderPrecision = "bf16"
    compile_cache: Path | None = None
    publication: self_play_publication.Args | None = None
    fixed_percentile: float | None = None
    fixed_lambda: float | None = None
    grouped_opponents: bool = False
    profile_update: int | None = None
    fixed_delay: int | None = None
    matchup: tuple[int, int] | None = None
    percentile_alpha: float = 15.0
    percentile_beta: float = 1.2

    def __post_init__(self) -> None:
        if any(not math.isfinite(value) or value <= 0 for value in (self.percentile_alpha, self.percentile_beta)):
            raise ValueError("percentile Beta parameters must be finite and positive")
        validate_decoder_precision(self.decoder_precision)
        if type(self.trace_matches) is not int or self.trace_matches < 0:
            raise ValueError("trace matches must be a nonnegative integer")
        if self.grouped_opponents and self.training.lane_layout != "self_play_heavy":
            raise ValueError("opponent grouping requires self-play-heavy lanes")
        if self.profile_update is not None and (
            not 1 <= self.profile_update <= self.updates or torch.device(self.device).type != "cuda"
        ):
            raise ValueError("profiling requires a CUDA training update")
        if self.trace_matches and self.verify_only:
            raise ValueError("match tracing requires a training run")
        if self.publication is not None:
            self_play_publication.validate_args(self.publication)
            if self.output.resolve() != (self.publication.source / "train").resolve():
                raise ValueError("publication source must contain this run's train directory")
            if self.verify_only:
                raise ValueError("verify-only does not publish checkpoints")
        if self.ledge_parent_sha is not None and (self.resume is None or not self.training.ledge_penalty):
            raise ValueError("a ledge branch requires a parent checkpoint and penalty")
        if self.verify_only and (not self.verify_resume or self.resume is None):
            raise ValueError("verify-only needs a resume checkpoint and verify-resume")
        available = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set(range(os.cpu_count() or 1))
        if not self.cpus or len(set(self.cpus)) != len(self.cpus) or any(cpu not in available for cpu in self.cpus):
            raise ValueError("native runs need distinct available CPUs")
        if any(value < 1 for value in (self.groups, self.matches_per_shard, self.updates)):
            raise ValueError("groups, matches per shard, and updates must be positive integers")
        if self.matches_per_shard < 4:
            raise ValueError("native fixed-slot shards require at least four matches")
        if self.max_frame != -1 and self.max_frame < 0:
            raise ValueError("max frame must be -1 or nonnegative")


def train_native(config: NativeCli) -> None:
    size = int(os.environ.get("WORLD_SIZE", "1"))
    if size == 1:
        _train_rank(config)
        return
    rank = int(os.environ["LOCAL_RANK"])
    if size != int(os.environ["LOCAL_WORLD_SIZE"]) or rank != int(os.environ["RANK"]) or config.device != "cuda":
        raise ValueError("use one torchrun worker per GPU on a single CUDA host")
    if config.publication is not None or config.wandb_project is not None:
        raise ValueError("distributed runs write separate local rank directories")
    local = sync.shard_range(len(config.cpus), rank, size)
    training = config.training
    if training.actor_microbatches % size or training.windows_per_step % size:
        raise ValueError("global microbatch count and windows must be divisible by world size")
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        subdir = f"rank-{rank}"
        per_rank = dataclasses.replace(
            config,
            cpus=tuple(config.cpus[i] for i in local),
            output=config.output / subdir,
            resume=None if config.resume is None else rank_checkpoint(config.resume, rank, size),
            compile_cache=None if config.compile_cache is None else config.compile_cache / subdir,
            training=dataclasses.replace(
                training,
                windows_per_step=training.windows_per_step // size,
                actor_microbatches=training.actor_microbatches // size,
            ),
        )
        _train_rank(per_rank)
        torch.distributed.barrier()
        if not config.verify_only:
            rank_checkpoint(config.output / f"update-{config.updates:08d}.json", rank, size)
    finally:
        torch.distributed.destroy_process_group()


def _train_rank(config: NativeCli) -> None:
    startup_started = time.perf_counter()
    torch.set_num_threads(2)
    if config.training.deterministic:
        workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if workspace not in (None, ":4096:8"):
            raise ValueError("deterministic native runs require CUBLAS_WORKSPACE_CONFIG=:4096:8")
        if torch.cuda.is_initialized() and workspace is None:
            raise ValueError("configure deterministic execution before CUDA initialization")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(config.training.deterministic)
    cache_started = time.perf_counter()
    source_root = Path(__file__).resolve().parents[1]
    cache_sources = (
        *source_root.joinpath("hal").rglob("*.py"),
        *source_root.joinpath("experiments/o65").glob("*.py"),
        Path(__file__).resolve(),
        source_root / "pyproject.toml",
        source_root / "uv.lock",
    )
    cache = (
        compile_cache.CompileCache(
            config.compile_cache,
            compile_cache.current_identity(
                compile_cache.source_hash(source_root, cache_sources), torch.device(config.device)
            ),
        )
        if config.compile_cache is not None
        else None
    )
    cache_load_seconds = time.perf_counter() - cache_started
    torch.manual_seed(config.training.seed)
    checkpoint = load_evaluation_checkpoint(
        config.checkpoint,
        device=torch.device(config.device),
        decoder_precision=config.decoder_precision,
        critic_kind=config.training.critic,
        critic_hidden_dim=config.training.critic_hidden_dim,
        critic_depth=config.training.critic_depth,
    )
    checkpoint.model.requires_grad_(True)
    checkpoint.model.percentile_head.requires_grad_(False)
    checkpoint.model.value_head.requires_grad_(checkpoint.model.critic_kind == "residual_scalar")
    offsets = checkpoint.model.head_offsets
    schedule = (
        development_config(offsets)
        if config.fixed_delay is None
        else ScheduleConfig((DelayReplan(config.fixed_delay, 4),), offsets)
    )
    policy = TransformerPolicy(checkpoint.model, schedule, checkpoint.statistics)
    sampling = read_native_sampler(
        config.sampler, percentile_alpha=config.percentile_alpha, percentile_beta=config.percentile_beta
    )
    if config.fixed_percentile is not None:
        sampling = dataclasses.replace(sampling, fixed_percentile=config.fixed_percentile)
    if config.fixed_lambda is not None:
        if not sampling.lambda_min <= config.fixed_lambda <= sampling.lambda_max:
            raise ValueError("fixed lambda outside the model range")
        sampling = dataclasses.replace(sampling, lambda_min=config.fixed_lambda, lambda_max=config.fixed_lambda)
    if config.matchup is not None:
        sampling = dataclasses.replace(
            sampling, matchups=tuple(row for row in sampling.matchups if row.characters == config.matchup)
        )
    for row in sampling.identities:
        if row.identity >= policy.model.cfg.player_vocab_size:
            raise ValueError("sampler identity is outside the checkpoint vocabulary")
    manifests = cast(dict[str, str], checkpoint.provenance["data_manifests"])
    if set(manifests) == {"training"}:
        manifest = manifests["training"]
    elif set(manifests) == {"ranked-anonymized-1-policy-world-v8"}:
        manifest = manifests["ranked-anonymized-1-policy-world-v8"]
    else:
        raise ValueError("expected exactly one O65 training manifest")
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if config.output.exists() and config.resume is None:
        raise FileExistsError(config.output)
    with contextlib.ExitStack() as resources:
        if cache is not None:
            resources.callback(cache.save)
        groups = []
        matches = len(config.cpus) * config.matches_per_shard
        total = matches * sync.world_size()
        layout = (
            group_opponents(len(config.cpus) * sync.world_size(), config.matches_per_shard)
            if config.grouped_opponents
            else tuple(range(total))
        )
        for group in range(config.groups):
            next_match = sync.rank() * matches
            shards: list[NativeSimulatorShard] = []
            for cpu in config.cpus:
                ids = tuple(group * total + i for i in layout[next_match : next_match + config.matches_per_shard])
                shard = NativeSimulatorShard(
                    config.data_dir, ids, cpu=cpu, device=policy.device, max_frame=config.max_frame
                )
                resources.callback(shard.close)
                shards.append(shard)
                next_match += config.matches_per_shard
            groups.append(tuple(shards))
        provenance = {
            "git_sha": git_sha,
            "checkpoint_sha256": checkpoint.checkpoint_sha256,
            "data_manifest_sha256": manifest,
            "simulator_sha256": groups[0][0].shard.library_sha256,
            "adapter_sha256": native_bridge.library_sha256(),
        }
        engine = RolloutEngine(
            tuple(groups),
            policy,
            EpisodeSampler(sampling, schedule, CounterRng(config.training.seed)),
            {0: policy.frozen_copy()},
            lane_layout=config.training.lane_layout,
            grouped_opponents=config.grouped_opponents,
        )
        trainer = Trainer(engine, config.training)
        head_start = None
        trainer.compilation_counter = resources.enter_context(count_compilation_starts())
        if config.resume is None:
            engine.initialize()
            trainer.capture_startup()
            if config.training.head_start_frames:
                head_start = trainer.head_start()
        else:
            restore_checkpoint(trainer, config.resume, provenance, ledge_parent_sha=config.ledge_parent_sha)
            trainer.capture_startup()
        sync.verify_replicas(trainer.policy.model, trainer.update, trainer.actor_steps)
        engine.profile_update = config.profile_update
        if config.verify_only:
            verify_checkpoint_resume(trainer, config.output, provenance)
            return
        publisher = (
            resources.enter_context(contextlib.closing(self_play_publication.CheckpointPublisher(config.publication)))
            if config.publication is not None
            else None
        )
        native_config = json.loads(json.dumps(dataclasses.asdict(config), default=str))
        if sync.world_size() > 1:
            native_config["rank"] = sync.rank()
            native_config["global_windows_per_step"] = config.training.windows_per_step * sync.world_size()
            native_config["global_actor_microbatches"] = config.training.actor_microbatches * sync.world_size()
        native_config["simulator_manifest_sha256"] = sha256(config.data_dir / "raw" / "manifest.json")
        native_config["sampler_sha256"] = sha256(config.sampler)
        native_config["startup_capture_seconds"] = trainer.startup_seconds
        native_config["startup_seconds"] = time.perf_counter() - startup_started
        native_config["compile_cache_status"] = {
            "directory": str(cache.directory) if cache is not None else None,
            "loaded_artifacts": cache.loaded if cache is not None else False,
            "loaded_counts": cache.loaded_counts if cache is not None else {},
            "load_seconds": cache_load_seconds,
        }
        run_training(
            trainer,
            config.updates,
            config.output,
            provenance,
            wandb_project=config.wandb_project,
            run_configuration=native_config,
            publisher=publisher,
            head_start=head_start,
            trace_matches=config.trace_matches,
        )
        if config.verify_resume:
            verify_checkpoint_resume(trainer, config.output, provenance)


def main() -> None:
    import argparse

    import tyro

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", add_help=False)
    args, remaining = parser.parse_known_args()
    if args.command == "train":
        train_native(tyro.cli(NativeCli, args=remaining))


if __name__ == "__main__":
    main()
