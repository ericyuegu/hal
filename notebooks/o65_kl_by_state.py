# %% [markdown]
# # O65 KL by game state
#
# Score KL(student || pi_ref) per decision on two replay sets and pool it by the
# focal player's situation at the decision frame:
#
# 1. Dolphin eval games of the student against pi_ref, with the student's port focal.
# 2. Ranked human games, with each port focal in turn.
#
# A student that drifts mostly on states self-play rarely visits would show much
# larger KL on human states, especially offstage.

# %%
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from o65_replay_kl import block_slots  # noqa: E402
from o65_replay_kl import factor_kl  # noqa: E402
from o65_replay_kl import read_replay  # noqa: E402
from o65_replay_kl import replay_block  # noqa: E402

from hal.data.extract import extract_policy_world_replay  # noqa: E402
from hal.data.schema import MDS_PER_FRAME_DTYPES  # noqa: E402
from hal.eval.self_play_checkpoint import EvaluationCheckpoint  # noqa: E402
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint  # noqa: E402
from hal.eval.self_play_policy import PlayerCondition  # noqa: E402
from hal.inference.column_context import ColumnContextBuilder  # noqa: E402
from hal.wire import ACTION_CHANNELS  # noqa: E402

# Ledge x for the legal stages, keyed by the libmelee stage id.
EDGE_X = {6: 56.0, 8: 63.35, 18: 87.75, 24: 68.4, 25: 85.57, 26: 77.27}
CATEGORIES = ("ground", "air_onstage", "offstage", "opponent_offstage")


def categories(columns: dict[str, torch.Tensor], port: int) -> torch.Tensor:
    stage = int(columns["stage"][0])
    if stage not in EDGE_X:
        raise ValueError(f"unknown stage {stage}")
    edge = EDGE_X[stage]
    other = 3 - port

    def off(p: int) -> torch.Tensor:
        x, y = columns[f"p{p}_position_x"], columns[f"p{p}_position_y"]
        return (x.abs() > edge + 2) | (y < -5)

    air = columns[f"p{port}_airborne"].bool()
    label = torch.where(air, 1, 0)
    label = torch.where(off(other) & ~off(port), 3, label)
    return torch.where(off(port), 2, label)


def read_logical(path: Path, port: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Ranked replays from 2023 lack raw stick bytes; use the logical readback as actions."""
    rows = extract_policy_world_replay(str(path))
    if rows is None:
        raise ValueError("cannot extract replay")
    if not np.all(np.diff(rows["frame"]) == 1):
        raise ValueError("replay frames are not consecutive")
    columns = {
        name: torch.from_numpy(
            value.astype(np.int64 if np.dtype(MDS_PER_FRAME_DTYPES[name]).kind == "i" else np.float32)
        )
        for name, value in rows.items()
        if name in MDS_PER_FRAME_DTYPES
    }
    actions = torch.from_numpy(np.stack([rows[f"p{port}_{name}"] for name in ACTION_CHANNELS], -1).astype(np.float32))
    if not bool(torch.isfinite(actions).all()):
        raise ValueError("replay has missing controller values")
    return columns, actions


@torch.inference_mode()
def score(
    student: EvaluationCheckpoint,
    reference: EvaluationCheckpoint,
    path: Path,
    port: int,
    condition: PlayerCondition,
    *,
    logical: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return KL summed per category and executed frames per category."""
    model = student.model
    device = next(model.parameters()).device
    if logical:
        columns, actions = read_logical(path, port)
        commands = model.codec.quantize(actions.to(device))
    else:
        columns, actions, commands = read_replay(path, port, model)
    labels = categories(columns, port).to(device)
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
    kl_sums = torch.zeros(len(CATEGORIES), dtype=torch.float64, device=device)
    frame_sums = torch.zeros(len(CATEGORIES), dtype=torch.float64, device=device)
    for block in range(0, length - condition.delay - 1, 128):
        start, end = max(0, block - 128), min(length, block + 128)
        slots = block_slots(model, commands, condition, block)
        features = {name: value[:, start:end] for name, value in context.features.items()}
        output = replay_block(model, features, observed[:, start:end], slots)
        control = replay_block(reference.model, features, observed[:, start:end], slots)
        kl = factor_kl(output, control).reshape(-1, 4, 4).sum((1, 2))
        frames = output.factor_mask_WKF[..., ::4].reshape(-1, 4).sum(-1)
        decisions = torch.arange(block, block + condition.replan * kl.numel(), condition.replan, device=device)
        label = labels[decisions]
        kl_sums.index_add_(0, label, kl.double())
        frame_sums.index_add_(0, label, frames.double())
    return kl_sums.cpu(), frame_sums.cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--eval-run", type=Path, required=True)
    parser.add_argument("--human-dir", type=Path, required=True)
    parser.add_argument("--max-human", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    student = load_evaluation_checkpoint(args.student, device=device)
    reference = load_evaluation_checkpoint(
        args.reference, device=device, decoder_precision=student.model.decoder_precision
    )
    condition = PlayerCondition(1.0, 8, 4, 0, 0.95)
    jobs: dict[str, list[tuple[Path, int]]] = {"bot": [], "human": []}
    for manifest in sorted(args.eval_run.glob("matches-*-dolphin.json")):
        for match in json.loads(manifest.read_text()):
            if match["replay"] is not None:
                jobs["bot"].append((Path(match["replay"]), match["focal_port"]))
    for path in sorted(args.human_dir.glob("*.slp")):
        jobs["human"].extend((path, port) for port in (1, 2))
    report: dict[str, object] = {}
    for name, items in jobs.items():
        kl_total = torch.zeros(len(CATEGORIES), dtype=torch.float64)
        frame_total = torch.zeros(len(CATEGORIES), dtype=torch.float64)
        scored, skipped = 0, 0
        for path, port in items:
            if name == "human" and scored >= args.max_human:
                break
            try:
                kl, frames = score(student, reference, path, port, condition, logical=name == "human")
            except ValueError as error:
                skipped += 1
                print(f"skip {path.name} p{port}: {error}", flush=True)
                continue
            kl_total += kl
            frame_total += frames
            scored += 1
        report[name] = {
            "games": scored,
            "skipped": skipped,
            "kl_per_frame": float(kl_total.sum() / frame_total.sum()),
            "by_state": {
                category: {
                    "kl_per_frame": float(kl_total[i] / frame_total[i]) if frame_total[i] else None,
                    "frame_share": float(frame_total[i] / frame_total.sum()),
                }
                for i, category in enumerate(CATEGORIES)
            },
        }
        print(json.dumps({name: report[name]}, indent=2), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
