# %%
"""Teacher-forced pi_ref return percentiles over complete held-out human games.

Run from the repository root:
    TMPDIR=$HOME/data/scratch/o65-tmp uv run notebooks/o65_percentile_traces.py

Each of 24 games produces two traces. Rows include the unscored first 128
frames, with NaN predictions. The exact O63 bootstrap30 mask also excludes
the last 30 positions of each window: do not interpolate across these gaps.
Frame indices are zero-based stored replay rows, as in the O63 loader.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import importlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from hal.data import feature_stats
from hal.data import player_identity
from hal.data import policy_world_schema
from hal.data import schema
from hal.representation import features
from hal.training import replay_windows
from hal.training import returns as returns_lib
from hal.training import validation_replay_loader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Numeric experiment filenames require importlib; this notebook uses public APIs.
o63 = importlib.import_module("experiments.063_percentile_conditioning")
SCRATCH = Path.home() / "data/scratch/o65-tmp"
CHECKPOINT = ROOT / "runs/proxy/final.pt"


@dataclass(frozen=True, slots=True)
class Game:
    replay_id: str
    cohort_index: int
    sample: dict[str, np.ndarray]


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# %% Load the same ordered validation population, before random window selection.
def make_validation_loader(
    cfg: o63.TrainConfig, stats: dict[str, feature_stats.FeatureStats], corpus: o63.Corpus
) -> torch.utils.data.DataLoader[o63.ReturnBatch]:
    sidecar = o63.load_identity_sidecar(cfg, corpus)
    labels = o63.ReturnLabels(
        returns_lib.PolicyReturnLabels(
            player_identity.ReplayPlayerLookup(sidecar.by_replay),
            cfg.awr.gamma,
            cfg.awr.damage_shaping,
            cfg.awr.win_reward,
            cfg.awr.stock_value,
            cfg.awr.return_suffix,
        )
    )
    projection = features.FeatureProjection(
        columns=features.ITEM_PLAYER_PROJECTION.columns
        | {cfg.awr.ego_return_column, cfg.awr.ego_return_valid_column, "ego_return60", "ego_return60_valid"}
    )
    return validation_replay_loader.make_validation_replay_loader(
        sources=corpus.sources,
        stats=stats,
        context_length=cfg.arch.L_ctx,
        chunk_length=cfg.arch.sample_chunk_length,
        batch_size=cfg.val_batch_size,
        seed=cfg.seed,
        cache_limit="1792gb",
        schema_version=cfg.mds_schema_version,
        extra=features.ITEM_PLAYER_COLUMNS,
        projection=projection,
        replay_labels=labels,
        batch_transform=functools.partial(o63.collate_awr_batch, L_ctx=cfg.arch.L_ctx),
    )


def select_games(
    cfg: o63.TrainConfig, loader: torch.utils.data.DataLoader[o63.ReturnBatch], count: int
) -> tuple[list[Game], dict[str, object]]:
    games: list[Game] = []
    skipped = []
    seen = set()
    # mds is the same shuffled epoch-zero iterator consumed by validation.
    with contextlib.closing(iter(loader.dataset.mds)) as rows:
        for cohort_index, compact in enumerate(itertools.islice(rows, cfg.val_n_samples)):
            replay_id = str(compact["replay_id"])
            if replay_id in seen:
                raise ValueError(f"duplicate validation replay: {replay_id}")
            seen.add(replay_id)
            sample = policy_world_schema.decode_policy_world_replay(compact)
            schema.check_schema_version(sample, expected=cfg.mds_schema_version)
            if not returns_lib.infer_terminal_replay(sample):
                skipped.append({"game_id": replay_id, "cohort_index": cohort_index, "reason": "incomplete game"})
                continue
            if len(sample["frame"]) < cfg.minimum_replay_frames:
                raise ValueError(f"validation replay is shorter than O63 permits: {replay_id}")
            sample.update(loader.dataset.replay_labels(compact))
            games.append(Game(replay_id, cohort_index, sample))
            if len(games) == count:
                break
    if len(games) != count:
        raise ValueError(f"found only {len(games)} complete games in the O63 validation cohort")
    characters = {int(game.sample[f"p{port}_character"][0]) for game in games for port in (1, 2)}
    if len(characters) < 2:
        raise ValueError("selected games do not mix characters")
    return games, {
        "skipped": skipped,
        "character_ids": sorted(characters),
        "selection": "first complete games in O63 cohort order",
    }


def game_windows(game: Game, cfg: o63.TrainConfig) -> Iterator[tuple[int, int, replay_windows.Window]]:
    length = cfg.arch.L_ctx + cfg.arch.sample_chunk_length
    frames = len(game.sample["frame"])
    for port in (1, 2):
        for start in range(0, frames - cfg.arch.direct_loss_start, cfg.arch.direct_loss_start):
            window = replay_windows.make_window(
                game.sample, ego_prefix=f"p{port}", start=start, pad=0, length=length, projection=None
            )
            # Causal attention makes right padding invisible to real positions.
            for name, values in window.items():
                missing = length - len(values)
                if missing:
                    window[name] = np.pad(values, ((0, missing), *((0, 0) for _ in values.shape[1:])))
            window["ctx_pad"] = np.int64(0)
            yield port, start, window


# %% Match val_metrics: BF16 trunk, then FP32 normalized features and heads.
@torch.inference_mode()
def score_game(
    game: Game,
    model: o63.PercentileActionSequenceTransformer,
    cfg: o63.TrainConfig,
    stats: dict[str, feature_stats.FeatureStats],
    labeler: o63.PercentileLabeler,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], float]:
    frames = len(game.sample["frame"])
    suffix = cfg.arch.direct_loss_start
    values = {name: np.full((2, frames), np.nan, dtype=np.float32) for name in ("value", "target", "u_mid", "u_label")}
    available = np.zeros((2, frames), dtype=np.bool_)
    starts = np.full((2, frames), -1, dtype=np.int32)
    reward = returns_lib.frame_reward(
        game.sample,
        ego="p1",
        opp="p2",
        damage_shaping=cfg.awr.damage_shaping,
        win_reward=cfg.awr.win_reward,
        stock_value=cfg.awr.stock_value,
    )
    reward30 = np.zeros(frames, dtype=np.float64)
    for offset in range(1, o63.BOOTSTRAP_FRAMES + 1):
        reward30[:-offset] += cfg.awr.gamma ** (offset - 1) * reward[offset:]
    max_target_error = 0.0
    for entries in itertools.batched(game_windows(game, cfg), batch_size, strict=False):
        windows = [entry[2] for entry in entries]
        context = replay_windows.train_batch_from_columns(
            replay_windows.collate_windows(windows),
            stats=stats,
            L_ctx=cfg.arch.L_ctx,
            extra=features.ITEM_PLAYER_COLUMNS,
            projection=features.ITEM_PLAYER_PROJECTION,
        )
        cpu_batch = o63.collate_awr_batch(windows, context, L_ctx=cfg.arch.L_ctx)
        batch = cpu_batch.to("cuda")
        with o63.amp_context(cfg, "cuda"):
            hidden = model.forward_dense(batch.context.features, batch.context.ctx_pad, None)
        normalized = o63.decoder_rmsnorm(hidden[:, suffix:]).detach().float()
        value = model.value_head(normalized).squeeze(-1)
        logits = model.percentile_head(normalized)
        target, valid = o63.percentile_target(cfg.arm, batch, value)
        safe_target = torch.where(valid, target, 0.0)
        rng_state = labeler.generator.get_state()
        u_label = labeler(logits, safe_target)
        reference_rng = torch.Generator(device="cuda").set_state(rng_state)
        torch.testing.assert_close(u_label, o63.percentile_label(logits, safe_target, reference_rng), rtol=0, atol=0)
        probs = logits.detach().float().softmax(-1)
        bins = torch.bucketize(
            o63.symlog(safe_target.float().clamp(-o63.PERCENTILE_RANGE, o63.PERCENTILE_RANGE)),
            o63.EDGES.to("cuda")[1:-1],
        )[..., None]
        p_bin = probs.gather(-1, bins).squeeze(-1)
        f_lo = probs.cumsum(-1).gather(-1, bins).squeeze(-1) - p_bin
        u_mid = (f_lo + 0.5 * p_bin).clamp(0, 1)
        if not bool(torch.isfinite(value).all()) or not bool(torch.isfinite(u_label[valid]).all()):
            raise ValueError("nonfinite model output")
        outputs = {
            "value": value.cpu().numpy(),
            "target": target.cpu().numpy(),
            "u_mid": u_mid.cpu().numpy(),
            "u_label": u_label.cpu().numpy(),
        }
        masks = valid.cpu().numpy()
        for row, (port, start, _) in enumerate(entries):
            stop = min(start + cfg.arch.L_ctx, frames)
            indices = np.arange(start + suffix, stop)
            count = len(indices)
            mask = masks[row, :count]
            real_returns = min(cfg.arch.L_ctx, frames - start - 1)
            np.testing.assert_array_equal(
                cpu_batch.returns[row, :real_returns].numpy(),
                game.sample[f"p{port}_{cfg.awr.return_suffix}"][start + 1 : start + 1 + real_returns],
            )
            if mask.any():
                scored = np.flatnonzero(mask)
                expected = (1 if port == 1 else -1) * reward30[indices[mask]]
                expected += cfg.awr.gamma**o63.BOOTSTRAP_FRAMES * outputs["value"][row, scored + o63.BOOTSTRAP_FRAMES]
                actual = outputs["target"][row, :count][mask]
                np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)
                max_target_error = max(max_target_error, float(np.max(np.abs(actual - expected))))
            for name, output in outputs.items():
                values[name][port - 1, indices] = (
                    output[row, :count] if name == "value" else np.where(mask, output[row, :count], np.nan)
                )
            available[port - 1, indices] = mask
            starts[port - 1, indices] = start
    if not np.isfinite(values["value"][:, suffix:]).all():
        raise ValueError("window coverage has a gap")
    columns = {
        "game_id": np.full(2 * frames, game.replay_id),
        "ego_port": np.repeat(np.array([1, 2], dtype=np.int8), frames),
        "frame_index": np.tile(game.sample["frame"], 2),
        "window_start": starts.ravel(),
        "available": available.ravel(),
    }
    columns.update({name: output.ravel() for name, output in values.items()})
    return columns, max_target_error


# %% Statistics use actual frame lags and never join the ends of traces.
def pooled_autocorrelation(traces: list[dict[str, np.ndarray]], name: str, lag: int) -> dict[str, float | int | None]:
    pairs = []
    for trace in traces:
        frames = len(trace[name]) // 2
        for port in (0, 1):
            values = trace[name][port * frames : (port + 1) * frames]
            mask = trace["available"][port * frames : (port + 1) * frames]
            selected = mask[:-lag] & mask[lag:]
            pairs.append((values[:-lag][selected], values[lag:][selected]))
    left = np.concatenate([pair[0] for pair in pairs]).astype(np.float64)
    right = np.concatenate([pair[1] for pair in pairs]).astype(np.float64)
    corr = float(np.corrcoef(left, right)[0, 1]) if len(left) > 1 and left.std() > 0 and right.std() > 0 else None
    return {"correlation": corr, "pairs": len(left)}


@torch.inference_mode()
def calibration_control(
    loader: torch.utils.data.DataLoader[o63.ReturnBatch],
    model: o63.PercentileActionSequenceTransformer,
    cfg: o63.TrainConfig,
    games: list[Game],
) -> dict[str, object]:
    """Check the original one-window-per-game validation path if PIT drifts."""
    loader.dataset.mds.next_epoch = 0
    labeler = o63.PercentileLabeler(cfg.seed, "cuda")
    labels = []
    observed = torch.zeros(o63.N_PERCENTILE_BINS, dtype=torch.float64, device="cuda")
    predicted = torch.zeros_like(observed)
    smoothed = torch.zeros_like(observed)
    samples = 0
    for cpu_batch in itertools.islice(loader, (cfg.val_n_samples + cfg.val_batch_size - 1) // cfg.val_batch_size):
        cpu_batch = cpu_batch.slice(min(cpu_batch.returns.shape[0], cfg.val_n_samples - samples))
        samples += cpu_batch.returns.shape[0]
        batch = cpu_batch.to("cuda")
        with o63.amp_context(cfg, "cuda"):
            hidden = model.forward_dense(batch.context.features, batch.context.ctx_pad, None)
        normalized = o63.decoder_rmsnorm(hidden[:, cfg.arch.direct_loss_start :]).detach().float()
        value = model.value_head(normalized).squeeze(-1)
        target, available = o63.percentile_target(cfg.arm, batch, value)
        logits = model.percentile_head(normalized)
        u = labeler(logits, torch.where(available, target, 0.0))
        labels.append(u[available].cpu().numpy())
        bins = torch.bucketize(
            o63.symlog(target[available].clamp(-o63.PERCENTILE_RANGE, o63.PERCENTILE_RANGE)),
            o63.EDGES.to("cuda")[1:-1],
        )
        observed += torch.bincount(bins, minlength=o63.N_PERCENTILE_BINS)
        predicted += logits[available].float().softmax(-1).double().sum(0)
        smoothed += o63.hl_gauss_target(target[available]).double().sum(0)
    if samples != cfg.val_n_samples:
        raise ValueError("calibration control did not cover the original validation cohort")
    for game in games:
        if loader.dataset.identities[game.cohort_index].replay_id != game.replay_id:
            raise ValueError("whole-game selection differs from the original validation cohort")
    values = np.concatenate(labels)
    deciles = np.quantile(values, np.arange(1, 10) / 10)
    predicted /= len(values)
    observed /= len(values)
    smoothed /= len(values)
    return {
        "samples": samples,
        "selected_games_match_original_cohort": True,
        "available_frames": len(values),
        "u_label_mean": float(values.mean()),
        "u_label_deciles": deciles.tolist(),
        "max_decile_drift": float(np.max(np.abs(deciles - np.arange(1, 10) / 10))),
        "raw_target_bin_frequency": observed.cpu().tolist(),
        "mean_predicted_bin_probability": predicted.cpu().tolist(),
        "mean_hl_gauss_target_probability": smoothed.cpu().tolist(),
        "predicted_vs_hl_gauss_max_cdf_gap": float((predicted.cumsum(0) - smoothed.cumsum(0)).abs().max()),
        "predicted_vs_raw_target_max_cdf_gap": float((predicted.cumsum(0) - observed.cumsum(0)).abs().max()),
        "interpretation": "Original O63 validation windows and randomly selected ego ports; excludes unavailable targets. HL-Gauss smoothing prevents exact PIT uniformity even for a perfectly fitted head. Any predicted-versus-HL-Gauss aggregate CDF gap also shows residual head calibration error on held-out data.",
        "smoothing_evidence": "experiments/o63/treatment.md: Calibration limitation found before training",
    }


def summarize(traces: list[dict[str, np.ndarray]], games: list[Game]) -> dict[str, object]:
    labels = np.concatenate([trace["u_label"][trace["available"]] for trace in traces])
    if not len(labels):
        raise ValueError("no available percentile labels")
    levels = np.arange(1, 10) / 10
    deciles = np.quantile(labels, levels)
    means = []
    for game, trace in zip(games, traces, strict=True):
        per_port = []
        for port in (1, 2):
            mask = trace["available"] & (trace["ego_port"] == port)
            per_port.append(float(trace["u_mid"][mask].mean()))
        means.append(
            {
                "game_id": game.replay_id,
                "cohort_index": game.cohort_index,
                "frames": len(game.sample["frame"]),
                "characters": [int(game.sample[f"p{port}_character"][0]) for port in (1, 2)],
                "u_mid_mean_by_port": per_port,
                "u_mid_mean": float(np.mean(per_port)),
            }
        )
    trace_means = np.array([mean for game in means for mean in game["u_mid_mean_by_port"]])
    game_means = np.array([game["u_mid_mean"] for game in means])
    return {
        "games": len(games),
        "traces": 2 * len(games),
        "rows": sum(len(trace["available"]) for trace in traces),
        "available_frames": len(labels),
        "u_label_mean": float(labels.mean()),
        "decile_levels": levels.tolist(),
        "u_label_deciles": deciles.tolist(),
        "u_label_cdf_at_deciles": [float(np.mean(labels <= level)) for level in levels],
        "u_label_max_decile_drift": float(np.max(np.abs(deciles - levels))),
        "u_label_histogram_deciles": np.histogram(labels, bins=np.linspace(0, 1, 11))[0].tolist(),
        "autocorrelation": {
            name: {str(lag): pooled_autocorrelation(traces, name, lag) for lag in (1, 30, 120, 600)}
            for name in ("u_mid", "u_label")
        },
        "per_game": means,
        "trace_mean_u_mid_spread": {
            "mean": float(trace_means.mean()),
            "std": float(trace_means.std()),
            "min": float(trace_means.min()),
            "max": float(trace_means.max()),
        },
        "game_mean_u_mid_spread": {
            "mean": float(game_means.mean()),
            "std": float(game_means.std()),
            "min": float(game_means.min()),
            "max": float(game_means.max()),
        },
        "character_counts": dict(Counter(str(character) for game in means for character in game["characters"])),
    }


# %% Reproducible local inference only; no optimizer or policy decoder is run.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output", type=Path, default=SCRATCH / "percentile-traces")
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.games < 1 or args.batch_size < 1:
        raise ValueError("games and batch size must be positive")
    os.environ["TMPDIR"] = str(SCRATCH)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("this analysis requires the local CUDA GPU")
    torch.set_num_threads(4)
    started = time.monotonic()
    model, cfg, stats, state = o63.load_checkpoint(str(args.checkpoint), device="cuda")
    if cfg.arm != "bootstrap30" or cfg.arch.L_ctx != 256 or cfg.arch.direct_loss_start != 128:
        raise ValueError("expected an O63 bootstrap30 checkpoint with 256-frame context")
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    corpus = o63.r2_corpus(cfg)
    for source in corpus.sources:
        if not (source.local_root / "val/index.json").is_file():
            raise FileNotFoundError(f"missing O63 local validation index: {source.local_root}")
        if sha256(source.local_root / "stats.json") != state["provenance"]["source_statistics_sha256"][source.name]:
            raise ValueError(f"feature statistics differ from the checkpoint: {source.name}")
    loader = make_validation_loader(cfg, stats, corpus)
    games, selection = select_games(cfg, loader, args.games)
    print(f"Selected {len(games)} games, {2 * len(games)} traces, characters {selection['character_ids']}", flush=True)
    labeler = o63.PercentileLabeler(cfg.seed, "cuda")
    traces = []
    max_target_error = 0.0
    for index, game in enumerate(games, start=1):
        trace, error = score_game(game, model, cfg, stats, labeler, args.batch_size)
        traces.append(trace)
        max_target_error = max(max_target_error, error)
        print(
            f"{index}/{len(games)}: {game.replay_id}, {len(game.sample['frame'])} frames, {int(trace['available'].sum())} available rows",
            flush=True,
        )
    summary = summarize(traces, games)
    if summary["u_label_max_decile_drift"] > 0.05:
        print("Checking percentile calibration on the original O63 validation cohort", flush=True)
        summary["calibration_control"] = calibration_control(loader, model, cfg, games)
        print(
            json.dumps(
                {
                    key: summary["calibration_control"][key]
                    for key in ("u_label_mean", "u_label_deciles", "predicted_vs_hl_gauss_max_cdf_gap")
                }
            ),
            flush=True,
        )
    summary.update(
        {
            "format_version": 1,
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": sha256(args.checkpoint),
            "checkpoint_step": state["step"],
            "checkpoint_provenance": state["provenance"],
            "config": asdict(cfg),
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
            "script_sha256": sha256(Path(__file__)),
            "o63_source_sha256": sha256(Path(o63.__file__)),
            "environment": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
            },
            "seed": cfg.seed,
            "batch_size": args.batch_size,
            "selection": selection,
            "data": [
                {
                    "source": source.name,
                    "local_root": str(source.local_root.resolve()),
                    "validation_index_sha256": sha256(source.local_root / "val/index.json"),
                    "stats_sha256": sha256(source.local_root / "stats.json"),
                }
                for source in corpus.sources
            ],
            "checks": {
                "target_vs_direct_30_frame_reward_max_abs_error": max_target_error,
                "return_alignment": "G[t+1]",
                "random_label_parity": "exact equality to percentile_label with cloned CUDA RNG",
                "coverage": "every stored row >=128 has a scored value",
            },
            "availability": "First 128 frames unscored. Exact O63 target excludes positions 226:256 of each stride-128 window and any missing t+31 return row. Unavailable target/u fields are NaN; values remain available at scored positions.",
            "autocorrelation_method": "Pearson correlation pooled over valid endpoint pairs at exact stored frame lag, within each game and ego port; no compressed-time indexing or cross-trace pairs.",
            "elapsed_seconds": time.monotonic() - started,
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "traces.npz", **{name: np.concatenate([trace[name] for trace in traces]) for name in traces[0]}
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "available_frames",
                    "u_label_deciles",
                    "u_label_max_decile_drift",
                    "autocorrelation",
                    "trace_mean_u_mid_spread",
                    "game_mean_u_mid_spread",
                    "elapsed_seconds",
                )
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"Wrote {args.output / 'traces.npz'} and {args.output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
