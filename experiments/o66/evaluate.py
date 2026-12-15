"""O66 port-swapped Fox mirrors in Dolphin."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path

import melee
import numpy as np
import torch

from hal import r2
from hal.eval.conditioned_matchups import dolphin_stop_reason
from hal.eval.harness import default_session_cfg
from hal.eval.harness import run_matches_vec
from hal.eval.policy import PolicyBatchAdapter
from hal.eval.scheduling import FrameTiming
from hal.inference.action_sequence_artifact import ActionSequenceArtifact
from hal.inference.action_sequence_artifact import build_action_sequence_model
from hal.inference.action_sequence_artifact import read_action_sequence_artifact
from hal.inference.action_sequence_policy import ActionSequencePolicy
from hal.inference.api import ActionPlan
from hal.inference.api import PredictionRequest
from hal.inference.api import RuntimeConfig
from hal.inference.engine import configure_inference_process
from hal.models.action_sequence import ActionSequenceConfig
from hal.models.action_sequence import ActionSequenceTransformer
from hal.policy import INCLUDED_STAGES
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import PolicyRuntimeSpec
from hal.sim.rollout import Slot
from hal.sim.rollout import VecMatch
from hal.sim.session import Matchup
from hal.sim.session import PlayerSetup
from hal.sim.trajectory import Trajectory
from hal.training.checkpoints import checkpoint_sha256

TEACHER = "0ff1daf80caa36a94a713c4ccba9223db8d7ba7c1379b5865bbc40b8a8c2f3ec"
STUDENT = ActionSequenceConfig(
    d_model=896,
    n_layers=5,
    n_heads=14,
    temporal_d_model=896,
    temporal_layers=4,
    temporal_heads=14,
    temporal_ff_dim=3584,
    group_head_dim=896,
)
TIMING = FrameTiming(2, 1, 3, 4, 8)
MAX_FRAMES = 28924


@dataclass(frozen=True, slots=True)
class Game:
    stage: melee.Stage
    target: int
    seed: int
    port: int


def schedule(pairs: int, first_pair: int = 0) -> list[Game]:
    if first_pair < 0 or pairs < 1 or first_pair + pairs > 16:
        raise ValueError("pair indices must be within 0..15 per stage and return")
    return [
        Game(stage, target, 120647 + 2 * (96 * r + 16 * s + i), port)
        for i in range(first_pair, first_pair + pairs)
        for port in (1, 2)
        for r, target in enumerate((20, 120))
        for s, stage in enumerate(INCLUDED_STAGES)
    ]


class MirrorPolicy(ActionSequencePolicy):
    """Key each sampling stream by model and pair, independently of the physical port."""

    seeds: dict[int, int]
    durations: list[float]

    def predict(self, requests: Sequence[PredictionRequest]) -> Sequence[ActionPlan]:
        start = time.perf_counter()
        mapped = []
        for req in requests:
            seed = self.seeds[req.stream_id]
            mapped.append(
                replace(
                    req, stream_id=seed, observations=tuple(replace(item, stream_id=seed) for item in req.observations)
                )
            )
        plans = super().predict(mapped)
        self.durations.append((time.perf_counter() - start) * 1000)
        original = {key.stream_id: req.stream_id for req, key in zip(requests, mapped, strict=True)}
        return [replace(plan, stream_id=original[plan.stream_id]) for plan in plans]


def prepare(a: ActionSequenceArtifact, runtime: RuntimeConfig) -> MirrorPolicy:
    policy = MirrorPolicy(
        build_action_sequence_model(a, device="cuda"),
        a.statistics,
        a.vocabulary.codes,
        spec=a.spec,
        checkpoint_sha256=a.checkpoint_sha256,
        return_p90=a.return_p90,
        capability_version=a.capability_version,
        device=torch.device("cuda"),
        seed=0,
        compiled=True,
        history_mode="kv_cache",
        kv_update_frames=4,
        kv_cuda_graphs=True,
    )
    policy.prepare_prediction(runtime, 8, 3)
    return policy


class Duel:
    def __init__(self, models: tuple[MirrorPolicy, MirrorPolicy], runtime: RuntimeConfig, games: list[Game]) -> None:
        self.games = games
        self.players = []
        for index, model in enumerate(models):
            model.reset_prediction(seed=0)
            model.durations = []
            model.seeds = {i * 8 + (g.port if index == 0 else 3 - g.port): g.seed + index for i, g in enumerate(games)}
            self.players.append(
                PolicyBatchAdapter(model, runtime, TIMING, player_identity="IBDW#0", desired_return=games[0].target)
            )

    @property
    def runtime_spec(self) -> PolicyRuntimeSpec:
        return self.players[0].runtime_spec

    def plan_rows(self, rows: Mapping[Slot, Sequence[ObservationRow]]) -> Mapping[Slot, np.ndarray]:
        result = {}
        for index, player in enumerate(self.players):
            result.update(
                player.plan_rows(
                    {
                        slot: obs
                        for slot, obs in rows.items()
                        if (slot.port != self.games[slot.match].port) == bool(index)
                    }
                )
            )
        return result


def score(t: Trajectory, game: Game, reason: str) -> dict[str, object]:
    a, b = t.post[game.port], t.post[3 - game.port]
    valid = (t.frame_id >= 0) & np.isfinite(a["stock"]) & np.isfinite(b["stock"])
    indices = np.flatnonzero(valid)
    if not len(indices) or a["stock"][indices[0]] != 4 or b["stock"][indices[0]] != 4:
        raise ValueError("expected four-stock match")
    i = indices[-1]
    left, right = int(a["stock"][i]), int(b["stock"][i])
    if reason == "terminal" and min(left, right) > 0:
        raise ValueError("premature termination")
    if reason == "frame_budget" and t.frame_id[i] < 28799:
        raise ValueError("short game")
    diff = left - right
    lead = float(diff)
    if diff == 0 and left:
        lead = float(b["percent"][i]) - float(a["percent"][i])
    if not np.isfinite(lead):
        raise ValueError("unknown percent")
    return dict(
        stage=game.stage.name,
        target=game.target,
        seed=game.seed,
        port=game.port,
        stocks=diff,
        score=0.5 + 0.5 * float(np.sign(lead)),
        frames=int(t.frame_id[i]) + 1,
        reason=reason,
        initial_rng=int(t.random_seed[0]),
    )


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    rng = np.random.default_rng(0)
    report = {}
    for target in (20, 120, None):
        subset = [r for r in rows if target is None or r["target"] == target]
        strata = []
        for setting, stage in sorted({(int(str(r["target"])), str(r["stage"])) for r in subset}):
            group = [r for r in subset if r["target"] == setting and r["stage"] == stage]
            pairs = []
            for seed in sorted({int(str(r["seed"])) for r in group}):
                matches = [r for r in group if r["seed"] == seed]
                if len(matches) != 2 or {m["port"] for m in matches} != {1, 2}:
                    raise ValueError("incomplete pair")
                pairs.append(np.mean([m["score"] for m in matches]))
            strata.append(rng.choice(pairs, (10000, len(pairs))).mean(1))
        report[str(target) if target else "pooled"] = dict(
            games=len(subset),
            wins=sum(r["score"] == 1 for r in subset),
            ties=sum(r["score"] == 0.5 for r in subset),
            score=float(np.mean([r["score"] for r in subset])),
            stocks=float(np.mean([r["stocks"] for r in subset])),
            ci95=np.percentile(np.mean(strata, 0), [2.5, 97.5]).tolist() if len(subset) > 2 * len(strata) else None,
        )
    return report


def evaluate(
    models: tuple[MirrorPolicy, MirrorPolicy], runtime: RuntimeConfig, out: Path, games: list[Game], smoke: bool
) -> None:
    from hal.eval.replays import read_new_replay_end
    from hal.sim.process_vec import ProcessVecTelemetry

    rows: list[dict[str, object]] = []
    telemetry: dict[int, list[float]] = {20: [], 120: []}
    batch = runtime.max_batch_size
    for wave, begin in enumerate(range(0, len(games), batch)):
        group = games[begin : begin + batch]
        if len({(g.target, g.port) for g in group}) != 1:
            raise ValueError("mixed wave")
        folder = out / f"wave-{wave:03d}"
        ps = tuple(PlayerSetup(port=p, character=melee.Character.FOX, cpu_level=0) for p in (1, 2))
        matches = [VecMatch(Matchup(g.stage, ps), (1, 2)) for g in group]
        meter = ProcessVecTelemetry()

        def factory(group: list[Game] = group) -> Duel:
            return Duel(models, runtime, group)

        boots = run_matches_vec(
            default_session_cfg(folder),
            matches,
            factory,
            max_frames=180 if smoke else MAX_FRAMES,
            max_parallel=batch,
            start_retries=0,
            process_telemetry=meter,
            base_slippi_port=53441,
        )
        if any(len(boot) != 1 for boot in boots):
            raise RuntimeError("Dolphin did not return every game")
        if smoke:
            if any(len(boot[0]) != 180 for boot in boots):
                raise RuntimeError("short smoke test")
            print("Dolphin smoke passed", flush=True)
            return
        telemetry[group[0].target].extend(meter.inference_latency_ms)
        for i, (game, boot) in enumerate(zip(group, boots, strict=True)):
            end = read_new_replay_end(folder / f"boot_{i:03d}", ())
            if game.stage == melee.Stage.POKEMON_STADIUM and end.is_frozen_ps is not True:
                raise ValueError("expected frozen Stadium")
            reason = dolphin_stop_reason(end.method, captured_frames=len(boot[0]), max_frames=MAX_FRAMES)
            row = score(boot[0], game, reason)
            row["replay_sha256"] = checkpoint_sha256(end.path)
            rows.append(row)
            print(json.dumps(row), flush=True)
        (out / "games.json").write_text(json.dumps(rows, indent=2))
        if len(rows) % 24 == 0:
            results = summarize(rows)
            for target, values in telemetry.items():
                results[str(target) + "_batch_ms"] = np.percentile(values, [50, 95, 99]).tolist()
            results["pooled_batch_ms"] = np.percentile(telemetry[20] + telemetry[120], [50, 95, 99]).tolist()
            (out / "summary.json").write_text(json.dumps(results, indent=2))
            print(json.dumps(results), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--teacher", type=Path, default=Path("runs/refactor-059/o59-capability-v2.hal"))
    parser.add_argument("--run")
    parser.add_argument("--update", type=int, default=32768)
    parser.add_argument("--pairs", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--first-pair", type=int, default=0)
    parser.add_argument("--local-student", type=Path)
    parser.add_argument("--parallel", type=int, choices=(1, 2, 3, 6), default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    games = schedule(args.pairs, args.first_pair)
    args.out.mkdir(parents=True, exist_ok=False)
    configure_inference_process()
    if checkpoint_sha256(args.teacher) != TEACHER:
        raise ValueError("teacher mismatch")
    teacher = read_action_sequence_artifact(args.teacher)
    if args.smoke:
        torch.manual_seed(0)
        state = ActionSequenceTransformer(STUDENT, teacher.vocabulary).state_dict()
        digest = "0" * 64
    else:
        if not args.run:
            raise ValueError("supply a run")
        key = f"runs/{args.run}/step-{args.update:07d}.pt"
        client = r2.client(timeout_seconds=120, attempts=4)
        digest = client.head_object(Bucket=r2.bucket(), Key=key)["Metadata"]["sha256"]
        path = args.local_student
        if path is None:
            path = args.out / "student.pt"
            client.download_file(r2.bucket(), key, str(path))
        if checkpoint_sha256(path) != digest:
            raise ValueError("student checkpoint hash mismatch")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        meta = saved["metadata"]
        if (
            meta["teacher"],
            meta["format"],
            meta["experiment"],
            meta["run"],
            meta["qualification"],
            saved["update"],
        ) != (TEACHER, 1, "066_distillation_v1", args.run, False, args.update):
            raise ValueError("wrong student")
        if any(getattr(STUDENT, k) != v for k, v in meta["config"]["arch"].items()):
            raise ValueError("architecture changed")
        state = saved["model"]
        del saved
    (args.out / "inputs.json").write_text(
        json.dumps(
            dict(
                args=vars(args),
                teacher=TEACHER,
                student=digest,
                source=checkpoint_sha256(Path(__file__)),
                gpu=torch.cuda.get_device_name(),
            ),
            default=str,
            indent=2,
        )
    )
    student = replace(
        teacher,
        model_config=STUDENT,
        model_tensors=state,
        checkpoint_sha256=digest,
        spec=replace(teacher.spec, name="O66"),
    )
    runtime = RuntimeConfig(args.parallel, (2,), replan_interval_frames=4)
    models = (prepare(student, runtime), prepare(teacher, runtime))
    evaluate(models, runtime, args.out, games, args.smoke)


if __name__ == "__main__":
    main()
