# %% [markdown]
# # O65 KL between a delayed student and a time-aligned zero-delay teacher
#
# At decision frame t, a student with delay D samples frames t+D+1 through t+D+R.
# I score those frames with the teacher's decision at frame t+D, where the teacher has
# seen the D frames the student has not. The student's own delayed queue goes into its
# forced prefix, and both models condition on the same recorded target actions.
#
# The per-frame KL has a floor above zero, because the student lacks those D frames.
# Running this before training shows the floor and its size relative to the current
# KL(u2000 || pi_ref at the same delay).

# %%
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from o65_kl_by_state import CATEGORIES  # noqa: E402
from o65_kl_by_state import categories  # noqa: E402
from o65_kl_by_state import read_logical  # noqa: E402
from o65_replay_kl import block_slots  # noqa: E402
from o65_replay_kl import read_replay  # noqa: E402
from o65_replay_kl import replay_block  # noqa: E402

from hal.eval.self_play_checkpoint import EvaluationCheckpoint  # noqa: E402
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint  # noqa: E402
from hal.eval.self_play_policy import PlayerCondition  # noqa: E402
from hal.inference.column_context import ColumnContextBuilder  # noqa: E402
from hal.models.controller_codec import CONTROLLER_DECODE_ORDER  # noqa: E402
from hal.wire import ACTION_CHANNELS  # noqa: E402


def decisions(
    checkpoint: EvaluationCheckpoint,
    features: dict[str, Tensor],
    observed: Tensor,
    commands: Tensor,
    condition: PlayerCondition,
) -> dict[int, tuple[list[Tensor], Tensor]]:
    """Return distributions and execution masks keyed by decision frame."""
    model = checkpoint.model
    length = commands.shape[0]
    device = commands.device
    scored: dict[int, tuple[list[Tensor], Tensor]] = {}
    for block in range(0, length - condition.delay - 1, 128):
        start, end = max(0, block - 128), min(length, block + 128)
        slots = block_slots(model, commands, condition, block)
        window = {name: value[:, start:end] for name, value in features.items()}
        output = replay_block(model, window, observed[:, start:end], slots)
        frames = torch.arange(block, block + condition.replan * slots.positions_WK.numel(), condition.replan)
        mask = output.factor_mask_WKF[0].reshape(-1, 4, 4).to(device)
        for index, frame in enumerate(frames.tolist()):
            scored[frame] = ([group[0, index] for group in output.distributions], mask[index])
    return scored


def kl_terms(p: list[Tensor], q: list[Tensor], mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return per-group KL(p || q), KL(q || p) and the entropy of p over executed frames."""
    forward, reverse, entropy = [], [], []
    for group, (student, teacher) in enumerate(zip(p, q, strict=True)):
        active = mask[:, group, None]
        a = torch.where(active, student, 0)
        b = torch.where(active, teacher, 0)
        log_a = torch.where(a > 0, a, 1).log()
        log_b = torch.where(b > 0, b, 1).log()
        forward.append((a * (log_a - log_b)).sum((-1, -2)))
        reverse.append((b * (log_b - log_a)).sum((-1, -2)))
        entropy.append(-(a * log_a).sum((-1, -2)))
    return torch.stack(forward), torch.stack(reverse), torch.stack(entropy)


@torch.inference_mode()
def score_game(
    students: dict[str, EvaluationCheckpoint],
    teacher: EvaluationCheckpoint,
    path: Path,
    port: int,
    delay: int,
    replan: int,
    percentile: float,
    *,
    logical: bool,
) -> dict[str, dict[str, Tensor]]:
    model = teacher.model
    device = next(model.parameters()).device
    if logical:
        columns, actions = read_logical(path, port)
        commands = model.codec.quantize(actions.to(device))
    else:
        columns, actions, commands = read_replay(path, port, model)
    labels = categories(columns, port)
    length = actions.shape[0]
    applied = torch.zeros(1, length, 2, len(ACTION_CHANNELS), device=device)
    applied[0, :, port - 1] = actions.to(device)
    starts = torch.zeros(1, length, dtype=torch.bool, device=device)
    starts[0, 0] = True
    features = (
        ColumnContextBuilder(teacher.statistics, port)(
            {name: value[None].to(device) for name, value in columns.items()},
            applied,
            torch.zeros(1, length, dtype=torch.long, device=device),
            starts,
            torch.tensor([0], device=device),
        )
    ).features
    observed = model.codec.quantize(torch.where(starts[..., None], 0, applied[:, :, port - 1]))
    condition = PlayerCondition(1.0, delay, replan, 0, percentile)
    teacher_now = decisions(teacher, features, observed, commands, condition)
    teacher_aligned = decisions(
        teacher, features, observed, commands, dataclasses.replace(condition, delay=0, replan=replan)
    )
    result: dict[str, dict[str, Tensor]] = {}
    for name, student in students.items():
        ours = decisions(student, features, observed, commands, condition)
        totals = {
            "forward": torch.zeros(4, dtype=torch.float64),
            "reverse": torch.zeros(4, dtype=torch.float64),
            "same_delay": torch.zeros(4, dtype=torch.float64),
            "entropy": torch.zeros(4, dtype=torch.float64),
            "frames": torch.zeros(1, dtype=torch.float64),
            "by_state": torch.zeros(len(CATEGORIES), dtype=torch.float64),
            "state_frames": torch.zeros(len(CATEGORIES), dtype=torch.float64),
        }
        for frame, (p, mask) in ours.items():
            aligned = teacher_aligned.get(frame + delay)
            if aligned is None or not torch.equal(aligned[1], mask):
                continue
            forward, reverse, entropy = kl_terms(p, aligned[0], mask)
            same, _, _ = kl_terms(p, teacher_now[frame][0], mask)
            if not all(bool(torch.isfinite(value).all()) for value in (forward, reverse, entropy, same)):
                raise ValueError(f"non-finite KL at frame {frame} of {path}")
            executed = float(mask[:, 0].sum())
            totals["forward"] += forward.double().cpu()
            totals["reverse"] += reverse.double().cpu()
            totals["same_delay"] += same.double().cpu()
            totals["entropy"] += entropy.double().cpu()
            totals["frames"] += executed
            label = int(labels[frame])
            totals["by_state"][label] += float(forward.sum())
            totals["state_frames"][label] += executed
        result[name] = totals
    return result


def pooled(games: list[dict[str, Tensor]]) -> dict[str, object]:
    total = {key: sum(game[key] for game in games) for key in games[0]}
    frames = float(total["frames"][0])
    per_frame = {key: float(total[key].sum() / frames) for key in ("forward", "reverse", "same_delay", "entropy")}
    return {
        "games": len(games),
        "frames": frames,
        "kl_student_to_aligned_teacher": per_frame["forward"],
        "kl_aligned_teacher_to_student": per_frame["reverse"],
        "kl_student_to_teacher_same_delay": per_frame["same_delay"],
        "student_entropy": per_frame["entropy"],
        "forward_by_head": {
            head: float(total["forward"][index] / frames) for index, head in enumerate(CONTROLLER_DECODE_ORDER)
        },
        "forward_by_state": {
            state: float(total["by_state"][index] / total["state_frames"][index])
            for index, state in enumerate(CATEGORIES)
            if total["state_frames"][index]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--bot-run", type=Path, action="append", default=[])
    parser.add_argument("--human-dir", type=Path)
    parser.add_argument("--max-human", type=int, default=32)
    parser.add_argument("--delay", type=int, default=8)
    parser.add_argument("--replan", type=int, default=4)
    parser.add_argument("--percentile", type=float, default=0.95)
    parser.add_argument("--max-games", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda")
    teacher = load_evaluation_checkpoint(args.teacher, device=device)
    # The delay conditioner column of a BC checkpoint is zero, so widening its range leaves its outputs unchanged.
    teacher.model.ranges = dataclasses.replace(teacher.model.ranges, delay=(0, 24))
    student = load_evaluation_checkpoint(
        args.student, device=device, decoder_precision=teacher.model.decoder_precision
    )
    students = {"bc": teacher, "rl": student}
    jobs: dict[str, list[tuple[Path, int, bool]]] = {}
    for run in args.bot_run:
        matches = json.loads((run / "matches-0-0-dolphin.json").read_text())
        jobs[run.parent.name] = [
            (Path(match["replay"]), match["focal_port"], False) for match in matches if match["replay"] is not None
        ][: args.max_games]
    if args.human_dir is not None:
        paths = sorted(args.human_dir.glob("*.slp"))[: args.max_human]
        jobs["human"] = [(path, port, True) for path in paths for port in (1, 2)]
    report: dict[str, object] = {}
    for dataset, items in jobs.items():
        games: dict[str, list[dict[str, Tensor]]] = {name: [] for name in students}
        for path, port, logical in items:
            try:
                scored = score_game(
                    students, teacher, path, port, args.delay, args.replan, args.percentile, logical=logical
                )
            except ValueError as error:
                print(f"skip {path.name} p{port}: {error}", flush=True)
                continue
            for name, totals in scored.items():
                games[name].append(totals)
        report[dataset] = {name: pooled(values) for name, values in games.items() if values}
        print(json.dumps({dataset: report[dataset]}, indent=1), flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
