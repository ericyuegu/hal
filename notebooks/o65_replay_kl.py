"""Measure O65 KL(student || reference) on executed replay decisions.

Run with ``uv run python notebooks/o65_replay_kl.py --help``. Observations use
Slippi's logical controller readback; forced queues and targets recover the
submitted codebook actions from raw stick bytes, before Melee's deadzone.
"""

import argparse
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import NotRequired
from typing import TypedDict

import numpy as np
import peppi_py
import torch
from torch import Tensor

from hal.data.extract import extract_policy_world_replay
from hal.data.schema import MDS_PER_FRAME_DTYPES
from hal.eval.self_play_checkpoint import EvaluationCheckpoint
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint
from hal.eval.self_play_checkpoint import sha256
from hal.eval.self_play_policy import PlayerCondition
from hal.inference.column_context import ColumnContextBuilder
from hal.models.controller_codec import CONTROLLER_DECODE_ORDER
from hal.models.replay_actor import ActorTargets
from hal.models.replay_actor import actor_loss
from hal.models.replay_actor import validate_actor_targets
from hal.models.self_play import SelfPlayTransformer
from hal.models.window_replay import ReplayOutput
from hal.models.window_replay import ReplaySlots
from hal.models.window_replay import replay_windows
from hal.models.window_replay import validate_replay_inputs
from hal.wire import ACTION_CHANNELS
from hal.wire import GAME_START_FRAME
from hal.wire import dedupe_keep_idx

ROOT = Path(__file__).resolve().parents[1]


class ConditionRecord(TypedDict):
    lambda_value: float
    delay: int
    replan: int
    player_id: int
    percentile: NotRequired[float]
    percentile_process: NotRequired[dict[str, float] | None]


class RunRecord(TypedDict):
    format: str
    condition_grid: list[list[ConditionRecord]]
    u_star: NotRequired[float]
    history_mode: str
    checkpoint_sha256: str
    policy_sha256: str
    decoder_precision: str
    inference_dtype: str


class MatchRecord(TypedDict):
    replay: str | None
    focal_port: int
    pair: str
    simulator: str


def read_replay(path: Path, port: int, model: SelfPlayTransformer) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """Keep observed readback separate from submitted controller factors."""
    rows = extract_policy_world_replay(str(path))
    if rows is None:
        raise ValueError(f"cannot extract replay: {path}")
    frames = rows["frame"]
    if frames[0] != GAME_START_FRAME or not np.all(np.diff(frames) == 1):
        raise ValueError("replay must contain the complete consecutive countdown and game")
    game = peppi_py.read_slippi(str(path), skip_frames=False)
    if game.frames is None:
        raise ValueError("replay has no raw frames")
    if [int(player.port) for player in game.start.players] != [0, 1]:
        raise ValueError("evaluation replays must use ports 1 and 2")
    keep = dedupe_keep_idx(game.frames.id.to_pylist())
    keep = keep[np.asarray(game.frames.id)[keep] >= GAME_START_FRAME]
    if not np.array_equal(np.asarray(game.frames.id)[keep], frames):
        raise ValueError("raw controller frames disagree with extracted observations")
    actions = torch.from_numpy(np.stack([rows[f"p{port}_{name}"] for name in ACTION_CHANNELS], -1).astype(np.float32))
    if not bool(torch.isfinite(actions).all()):
        raise ValueError("replay has missing controller values")
    submitted = actions.clone()
    pre = game.frames.ports[port - 1].leader.pre
    raw_sticks = (pre.raw_analog_x, pre.raw_analog_y, pre.raw_analog_cstick_x, pre.raw_analog_cstick_y)
    for axis, raw in enumerate(raw_sticks):
        if raw is None or raw.null_count:
            raise ValueError("raw stick bytes are required to recover submitted factors")
        submitted[:, axis] = torch.from_numpy(np.asarray(raw)[keep].astype(np.float32)) / 80
    codec = model.codec
    factors = codec.quantize(submitted.to(next(model.parameters()).device))
    recovered = codec.dequantize(factors).cpu()
    if not torch.equal((recovered[:, :4] * 80).round(), (submitted[:, :4] * 80).round()):
        raise ValueError("replay raw sticks are outside the checkpoint codebook")
    if not torch.allclose(recovered[:, 4:], submitted[:, 4:], atol=1 / 140 + 1e-6, rtol=0):
        raise ValueError("replay buttons or triggers are outside the checkpoint codebook")
    columns = {
        name: torch.from_numpy(
            value.astype(np.int64 if np.dtype(MDS_PER_FRAME_DTYPES[name]).kind == "i" else np.float32)
        )
        for name, value in rows.items()
        if name in MDS_PER_FRAME_DTYPES
    }
    return columns, actions, factors


def block_slots(model: SelfPlayTransformer, commands: Tensor, condition: PlayerCondition, block: int) -> ReplaySlots:
    """Score new decisions in a block, with the previous 128 frames as history."""
    device = commands.device
    length = commands.shape[0]
    start = max(0, block - 128)
    end = min(length, block + 128)
    decisions = torch.arange(block, min(end, length - condition.delay - 1), condition.replan, device=device)
    positions = (decisions - start)[None]
    delay = torch.full_like(positions, condition.delay)
    replan = torch.full_like(positions, condition.replan)
    normalized = model.ranges.normalize(
        torch.full_like(delay, math.log(condition.lambda_value), dtype=torch.float32),
        delay,
        replan,
        percentile=torch.full_like(delay, condition.percentile, dtype=torch.float32),
    )
    queued = decisions[:, None] + torch.arange(1, condition.delay + 1, device=device)
    target = decisions[:, None] + condition.delay + torch.arange(1, 5, device=device)
    executed = (target < length) & (torch.arange(4, device=device) < condition.replan)
    sampled = torch.where(executed[..., None], commands[target.clamp(max=length - 1)], 0)
    return ReplaySlots(
        positions,
        torch.ones_like(positions, dtype=torch.bool),
        torch.zeros(1, end - start, dtype=torch.long, device=device),
        commands[queued][None],
        delay,
        replan,
        normalized,
        normalized.clone(),
        torch.zeros(1, decisions.numel(), model.critic.max_queue, 4, dtype=torch.long, device=device),
        torch.zeros_like(positions),
        sampled[None],
        executed[None, ..., None].expand(-1, -1, -1, 4).flatten(-2),
    )


def replay_block(
    model: SelfPlayTransformer, features: dict[str, Tensor], observed: Tensor, slots: ReplaySlots
) -> ReplayOutput:
    hidden = model.trunk.forward_dense(
        model.context_tokens(features), torch.zeros(1, dtype=torch.long, device=observed.device), force_dense=True
    )
    validate_replay_inputs(model, hidden, observed, slots)
    return replay_windows(model, hidden, observed, slots, grad=False)


def factor_kl(student: ReplayOutput, reference: ReplayOutput) -> Tensor:
    """Use the trainer's exact masked categorical KL implementation."""
    if not torch.equal(student.factor_mask_WKF, reference.factor_mask_WKF):
        raise ValueError("student and reference execution masks differ")
    shape = student.log_probs_WKF.shape[:2]
    zeros = student.log_probs_WKF.new_zeros(shape)
    one = zeros.new_tensor(1)
    targets = ActorTargets(
        student.log_probs_WKF,
        zeros,
        student.factor_mask_WKF.any(-1),
        torch.ones_like(zeros),
        reference.distributions,
        zeros.new_tensor(0),
        one,
        one,
        zeros,
        zeros.new_tensor(0),
    )
    validate_actor_targets(student, targets)
    return actor_loss(student, None, targets).factor_kl_WKF


def summary(decisions: int, frames: int, head_sums: Tensor) -> dict[str, object]:
    if frames <= 0:
        raise ValueError("no executed frames to score")
    heads = dict(zip(CONTROLLER_DECODE_ORDER, (head_sums / frames).tolist(), strict=True))
    return {
        "decisions": decisions,
        "executed_frames": frames,
        "kl_per_frame": float(head_sums.sum() / frames),
        "kl_per_head": heads,
    }


@torch.inference_mode()
def score_game(
    student: EvaluationCheckpoint,
    reference: EvaluationCheckpoint,
    path: Path,
    port: int,
    condition: PlayerCondition,
    *,
    sanity: bool,
) -> tuple[int, int, Tensor, float]:
    model = student.model
    device = next(model.parameters()).device
    columns, actions, commands = read_replay(path, port, model)
    length = actions.shape[0]
    builder = ColumnContextBuilder(student.statistics, port)
    applied = torch.zeros(1, length, 2, len(ACTION_CHANNELS), device=device)
    applied[0, :, port - 1] = actions.to(device)
    starts = torch.zeros(1, length, dtype=torch.bool, device=device)
    starts[0, 0] = True
    context = builder(
        {name: value[None].to(device) for name, value in columns.items()},
        applied,
        torch.zeros(1, length, dtype=torch.long, device=device),
        starts,
        torch.tensor([condition.player_id], device=device),
    )
    observed = model.codec.quantize(torch.where(starts[..., None], 0, applied[:, :, port - 1]))
    decisions, frames, sanity_max = 0, 0, 0.0
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    for block in range(0, length - condition.delay - 1, 128):
        start, end = max(0, block - 128), min(length, block + 128)
        slots = block_slots(model, commands, condition, block)
        features = {name: value[:, start:end] for name, value in context.features.items()}
        observed_block = observed[:, start:end]
        output = replay_block(model, features, observed_block, slots)
        control = replay_block(reference.model, features, observed_block, slots)
        kl = factor_kl(output, control).reshape(1, -1, 4, 4)
        sums += kl.double().sum((0, 1, 2))
        decisions += int(output.factor_mask_WKF.any(-1).sum())
        frames += int(output.factor_mask_WKF[..., ::4].sum())
        if sanity:
            repeated = replay_block(reference.model, features, observed_block, slots)
            sanity_max = max(sanity_max, float(factor_kl(control, repeated).abs().max()))
    if sanity and sanity_max > 1e-7:
        raise ValueError(f"reference self-KL exceeds tolerance: {sanity_max}")
    return decisions, frames, sums.cpu(), sanity_max


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--simulator", choices=("dolphin", "msl"), default="dolphin")
    parser.add_argument(
        "--sanity", action="store_true", help="independently replay the reference twice on the first game"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-games", type=int, help="score a prefix of the match list; recorded in output")
    args = parser.parse_args()
    if args.max_games is not None and args.max_games < 1:
        parser.error("--max-games must be positive")
    torch.set_num_threads(2)
    started = time.monotonic()
    metadata_path = args.run / "results.json"
    if not metadata_path.exists():
        metadata_path = args.run / "protocol.json"
        print("results.json is not available; reading the eval's recorded protocol.json", flush=True)
    metadata: RunRecord = json.loads(metadata_path.read_text())
    if metadata["format"] != "hal.o65.evaluation-results.v2" or metadata["history_mode"] != "block":
        raise ValueError("only O65 v2 evaluation with block history is supported")
    if metadata["inference_dtype"] != "torch.float32":
        raise ValueError("this replay path requires the evaluation's FP32 trunk")
    device = torch.device(args.device)
    student = load_evaluation_checkpoint(args.student, device=device)
    reference = load_evaluation_checkpoint(
        args.reference, device=device, decoder_precision=student.model.decoder_precision
    )
    if (student.checkpoint_sha256, student.policy_sha256, student.model.decoder_precision) != (
        metadata["checkpoint_sha256"],
        metadata["policy_sha256"],
        metadata["decoder_precision"],
    ):
        raise ValueError("student identity or precision differs from the evaluated actor")
    if reference.checkpoint_sha256 != student.provenance["reference_sha256"]:
        raise ValueError("reference differs from the student's recorded reference")
    if student.statistics != reference.statistics or student.model.ranges != reference.model.ranges:
        raise ValueError("student and reference observation statistics or conditioning ranges differ")
    for model in (student.model, reference.model):
        if model.cfg.L_ctx != 256 or model.cfg.attn_window or model.cfg.player_vocab_size <= 0:
            raise ValueError("block replay requires full causal attention and 256-frame capacity")
    if not torch.equal(student.model.get_buffer("player_code_bytes"), reference.model.get_buffer("player_code_bytes")):
        raise ValueError("student and reference player vocabularies differ")
    for name in ("main_centers", "c_centers", "trigger_centers", "button_valid_for_trigger"):
        if not torch.equal(getattr(student.model.codec, name), getattr(reference.model.codec, name)):
            raise ValueError("student and reference controller codebooks differ")
    games: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    manifests: dict[str, str] = {}
    all_decisions, all_frames = 0, 0
    all_sums = torch.zeros(4, dtype=torch.float64)
    for cell, conditions in enumerate(metadata["condition_grid"]):
        raw = conditions[0]
        if raw.get("percentile_process") is not None:
            raise ValueError("time-varying percentile reconstruction is not supported")
        percentile = raw.get("percentile", metadata.get("u_star"))
        if percentile is None:
            raise ValueError("evaluation did not record a return percentile")
        condition = PlayerCondition(raw["lambda_value"], raw["delay"], raw["replan"], raw["player_id"], percentile)
        if condition.player_id >= student.model.cfg.player_vocab_size:
            raise ValueError("player identity is outside the checkpoint vocabulary")
        paths = sorted(args.run.glob(f"matches-{cell}-*-{args.simulator}.json"))
        if not paths:
            raise FileNotFoundError(f"no {args.simulator} match manifests for cell {cell}")
        for manifest in paths:
            manifests[str(manifest.resolve())] = sha256(manifest)
            matches: list[MatchRecord] = json.loads(manifest.read_text())
            for match in matches:
                if match["simulator"] != args.simulator or match["focal_port"] not in (1, 2):
                    raise ValueError("match simulator or focal port is invalid")
                if match["replay"] is None:
                    skipped.append(
                        {"pair": match["pair"], "reason": "eval stored no replay or per-frame action trace"}
                    )
                    continue
                if args.max_games is not None and len(games) >= args.max_games:
                    continue
                path = Path(match["replay"])
                if not path.is_absolute():
                    path = ROOT / path
                decisions, frames, sums, sanity_max = score_game(
                    student, reference, path, match["focal_port"], condition, sanity=args.sanity and not games
                )
                game: dict[str, object] = {
                    "replay": str(path.resolve()),
                    "replay_sha256": sha256(path),
                    "focal_port": match["focal_port"],
                    "pair": match["pair"],
                    "condition": asdict(condition),
                    **summary(decisions, frames, sums),
                }
                if args.sanity and not games:
                    game["reference_self_kl_max_abs"] = sanity_max
                games.append(game)
                all_decisions += decisions
                all_frames += frames
                all_sums += sums
                print(json.dumps(game), flush=True)
    if not games:
        raise ValueError(f"no games with replays; skipped {len(skipped)} {args.simulator} matches")
    pooled = summary(all_decisions, all_frames, all_sums)
    output = {
        "format": "hal.o65.replay-kl.v1",
        "direction": "student || reference",
        "units": "nats per executed frame",
        "student": str(args.student.resolve()),
        "student_sha256": student.checkpoint_sha256,
        "reference": str(args.reference.resolve()),
        "reference_sha256": reference.checkpoint_sha256,
        "student_provenance": student.provenance,
        "simulator": args.simulator,
        "metadata": str(metadata_path.resolve()),
        "metadata_sha256": sha256(metadata_path),
        "match_manifests": manifests,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        "script_sha256": sha256(Path(__file__)),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "device": str(device),
        "decoder_precision": student.model.decoder_precision,
        "max_games": args.max_games,
        "method": "128-frame block handoff; logical observed actions; raw-byte recovered forced queues and targets; actor_loss categorical KL; partial final chunks masked; countdown included",
        "sanity": args.sanity,
        "games": games,
        "pooled": pooled,
        "skipped": skipped,
        "elapsed_seconds": time.monotonic() - started,
    }
    suffix = "" if args.max_games is None else f"-first{args.max_games}"
    destination = args.run / f"replay-kl-{args.simulator}{suffix}.json"
    destination.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "pooled": pooled,
                "games": len(games),
                "skipped": len(skipped),
                "output": str(destination),
                "elapsed_seconds": output["elapsed_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
