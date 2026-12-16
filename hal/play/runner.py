"""Run the bundled actor in a cancellable local Dolphin match."""

import json
import platform
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import melee
import numpy as np
import torch

from hal.controller import ControllerInputs
from hal.controller import action_vec_to_controller
from hal.controller import controller_to_action_vec
from hal.eval.observations import flatten_live_frame
from hal.play.build_info import source_revision
from hal.play.checkpoint import checkpoint_kind
from hal.play.checkpoint import verified_checkpoint
from hal.play.conditioning import U3584_CONDITION
from hal.play.conditioning import Conditioning
from hal.play.conditioning import LiveConditioning
from hal.play.conditioning import plan_length
from hal.play.handicap import StockHandicap
from hal.play.identity import resolve_identity
from hal.play.inference import Backend
from hal.play.inference import LocalPolicy
from hal.play.o59_checkpoint import O59Checkpoint
from hal.play.o59_checkpoint import load_o59
from hal.play.o59_inference import O59Policy
from hal.play.settings import CHARACTERS
from hal.play.settings import Settings
from hal.play.slippi import local_dolphin_version
from hal.play.slippi import resolve_slippi
from hal.sim.inputs import canonical_pre_to_action
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import Slot
from hal.sim.session import DolphinGraphicsBackend
from hal.sim.session import Matchup
from hal.sim.session import PlayerSetup
from hal.sim.session import Session
from hal.sim.session import SessionCanceled


@dataclass(frozen=True, slots=True)
class MatchMetrics:
    frames: int
    wall_seconds: float
    fps: float
    policy_seconds: float
    step_seconds: float
    update: int
    actor_sha256: str
    mode: str
    backend: str
    frame_ms_p95: float
    frame_ms_p99: float
    minimum_60_frame_fps: float
    graphics_backend: str


def match_setup(settings: Settings) -> tuple[Matchup, tuple[int, ...]]:
    character = melee.Character[settings.character]
    first = (
        PlayerSetup(1, character, controller_type=melee.ControllerType.GCN_ADAPTER)
        if settings.mode == "play"
        else PlayerSetup(1, melee.Character[settings.player1_character], cpu_level=9 if settings.mode == "cpu" else 0)
    )
    return Matchup(melee.Stage[settings.stage], (first, PlayerSetup(2, character))), (
        2,
    ) if settings.mode != "watch" else (1, 2)


def practice_character(path: Path) -> melee.Character | None:
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    if (
        not isinstance(raw, dict)
        or set(raw) != {"version", "character"}
        or type(raw["version"]) is not int
        or raw["version"] != 1
        or raw["character"] not in CHARACTERS
    ):
        raise ValueError("invalid practice character selection")
    return melee.Character[raw["character"]]


def create_session(
    settings: Settings,
    output: Path,
    canceled: Callable[[], bool],
    on_dolphin_started: Callable[[int], None],
    graphics_backend: DolphinGraphicsBackend = "OGL",
) -> Session:
    executable = resolve_slippi(Path(settings.slippi))
    version = local_dolphin_version(executable)
    iso = Path(settings.iso).expanduser().resolve(strict=True)
    replay_dir = output / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)
    # Slippi 3.6.4 resets its limiter after falling 8 ms behind. Allow recovery
    # from local controller and graphics stalls before discarding elapsed time.
    timing_variance = 100 if sys.platform == "darwin" else None
    return Session(
        iso,
        dolphin_path=executable,
        replay_dir=replay_dir,
        blocking_input=True,
        polling_mode=True,
        step_timeout_seconds=600,
        start_timeout_seconds=600,
        wait_for_player_start=settings.mode == "play",
        practice_character=(lambda: practice_character(output / "character.json"))
        if settings.mode == "play"
        else None,
        emulation_speed=0.0 if settings.uncapped else 1.0,
        disable_audio=settings.uncapped,
        dolphin_version=version,
        dolphin_batch=True,
        canceled=canceled,
        on_dolphin_started=on_dolphin_started,
        fullscreen=False,
        internal_resolution_scale=1 if settings.uncapped else 2,
        gfx_backend=graphics_backend,
        timing_variance_ms=timing_variance,
    )


class PreparedSession:
    """Keep the verified model and traced program until Dolphin exits."""

    def __init__(self, manifest: Path) -> None:
        self.manifest = manifest
        self.checkpoint = load_o59(manifest) if checkpoint_kind(manifest) == "o59" else verified_checkpoint(manifest)
        self.policy: O59Policy | None = None

    def close(self) -> None:
        if self.policy is not None:
            self.policy.close()


def run_match(
    settings: Settings,
    manifest: Path,
    output: Path,
    canceled: Callable[[], bool],
    on_dolphin_started: Callable[[int], None],
    *,
    seed: int,
    max_frames: int = 60 * 60 * 12,
    backend: Backend = "mps",
    graphics_backend: DolphinGraphicsBackend = "OGL",
    control_path: Path | None = None,
    session: Session | None = None,
    resume: bool = False,
    prepared_session: PreparedSession | None = None,
) -> MatchMetrics:
    iso = Path(settings.iso).expanduser().resolve(strict=True)
    if not iso.is_file() or iso.suffix.lower() not in (".iso", ".ciso", ".gcm"):
        raise ValueError("select a Melee ISO, CISO, or GCM file")
    kind = checkpoint_kind(manifest)
    if settings.model != kind:
        raise ValueError("selected model and checkpoint disagree")
    if prepared_session is not None:
        if kind not in ("o59", "u3584") or manifest != prepared_session.manifest:
            raise ValueError("practice session checkpoint mismatch")
        checkpoint = prepared_session.checkpoint
    else:
        checkpoint = load_o59(manifest) if kind == "o59" else verified_checkpoint(manifest)
    delay, replan = settings.timing
    runtime = "mlx" if kind in ("o59", "u3584") and backend == "mps" else backend
    precision = "fp32" if isinstance(checkpoint, O59Checkpoint) else checkpoint.model.decoder_precision
    if kind == "u3584":
        if backend != "mps":
            raise ValueError("U3584 practice requires Metal")
        precision = "fp32"
    revision = source_revision()
    matchup, ports = match_setup(settings)
    selections = {1: settings.player1_identity, 2: settings.player2_identity}
    player_ids = tuple(resolve_identity(checkpoint.model, selections[port]) for port in ports)
    output.mkdir(parents=True, exist_ok=True)
    replay_dir = output / "replays"
    replay_dir.mkdir(exist_ok=True)
    owns_session = session is None
    if session is None:
        session = create_session(settings, output, canceled, on_dolphin_started, graphics_backend)
    timing_variance = 100 if sys.platform == "darwin" else None
    # U3584 used fixed inputs throughout training and evaluation. Keep the
    # saved slider values for the other models and record only applied values.
    initial_conditioning = (
        U3584_CONDITION if kind == "u3584" else Conditioning(settings.lambda_value, settings.percentile)
    )
    live = LiveConditioning(None if kind == "u3584" else control_path, initial_conditioning)
    recorded_settings = asdict(settings) | asdict(initial_conditioning)
    run_path = output / "run.json"
    run = {
        "format": "hal.play.run.v2",
        "source_revision": revision,
        "started_at_unix": time.time(),
        "model_kind": kind,
        "actor_sha256": checkpoint.checkpoint_sha256,
        "policy_sha256": checkpoint.policy_sha256,
        "provenance": checkpoint.provenance,
        "settings": recorded_settings,
        "seed": seed,
        "backend": runtime,
        "graphics_backend": graphics_backend,
        "delay": delay,
        "replan": replan,
        "conditioned_replan": plan_length(replan) if kind == "u3584" else replan,
        "player_ids": dict(zip(ports, player_ids, strict=True)),
        "decoder_precision": precision,
        "conditioning_history": "conditioning-history.jsonl",
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": sys.platform,
            "machine": platform.machine(),
        },
    }
    run_path.write_text(json.dumps(run, indent=2) + "\n")
    frames, policy_seconds, step_seconds = 0, 0.0, 0.0
    frame_seconds: list[float] = []
    with torch.inference_mode(), ExitStack() as cleanup:
        torch.set_num_threads(1)
        policy: O59Policy | LocalPolicy
        if prepared_session is not None and prepared_session.policy is not None:
            policy = prepared_session.policy
            if (policy.ports, policy.backend, policy.delay, policy.replan) != (ports, backend, delay, replan):
                raise ValueError("practice session inference configuration changed")
            policy.restart(seed, player_ids)
            policy.set_conditioning(initial_conditioning)
        else:
            if isinstance(checkpoint, O59Checkpoint) or kind == "u3584":
                policy = O59Policy(
                    checkpoint, ports, seed=seed, backend=backend, delay=delay, replan=replan, player_ids=player_ids
                )
                if prepared_session is not None:
                    prepared_session.policy = policy
            else:
                policy = LocalPolicy(checkpoint, ports, seed=seed, backend=backend, player_ids=player_ids, delay=delay)
            if prepared_session is None:
                cleanup.callback(policy.close)
            policy.set_conditioning(initial_conditioning)
            policy.warmup()
        if prepared_session is not None and prepared_session.policy is not None:
            cleanup.callback(prepared_session.policy.finish_game)
        history = cleanup.enter_context((output / "conditioning-history.jsonl").open("w", buffering=1))
        if owns_session:
            cleanup.callback(session.__exit__, None, None, None)
            session.__enter__()
        frame = session.resume_match(matchup) if resume else session.start_match(matchup)
        if settings.mode == "play":
            recorded_settings["stage"] = melee.Stage(frame["stage"]).name
            recorded_settings["character"] = melee.Character(frame["ports"][2]["leader"]["post"]["character"]).name
            run_path.write_text(json.dumps(run, indent=2) + "\n")
        characters = {port: int(frame["ports"][port]["leader"]["post"]["character"]) for port in (1, 2)}
        losses = {1: settings.player1_sd_stocks, 2: settings.player2_sd_stocks}
        handicap = StockHandicap(
            ports,
            tuple(max(0, int(frame["ports"][port]["leader"]["post"]["stock"]) - losses[port]) for port in ports),
        )
        giving_stocks = any(losses[port] for port in ports)
        started = time.perf_counter()
        while frames < max_frames and not canceled():
            frame_started = time.perf_counter()
            if giving_stocks:
                forced = handicap.inputs(
                    tuple(int(frame["ports"][port]["leader"]["post"]["stock"]) for port in ports),
                    tuple(bool(frame["ports"][port]["leader"]["post"]["airborne"]) for port in ports),
                )
                if forced is not None:
                    before = time.perf_counter()
                    try:
                        frame, playing = session.step(dict(forced))
                    except SessionCanceled:
                        if not canceled():
                            raise
                        break
                    step_seconds += time.perf_counter() - before
                    frames += 1
                    frame_seconds.append(time.perf_counter() - frame_started)
                    if not playing:
                        break
                    continue
                giving_stocks = False
            if policy.frame % replan == 0:
                update = live.read()
                if update is not None:
                    policy.set_conditioning(update.values)
                    history.write(
                        json.dumps(
                            {
                                "format": "hal.play.conditioning-change.v1",
                                "revision": update.revision,
                                "decision_index": policy.frame,
                                "observation_frame": int(frame["id"]),
                                "elapsed_seconds": time.perf_counter() - started,
                                **asdict(update.values),
                            }
                        )
                        + "\n"
                    )
            before = time.perf_counter()
            flat = flatten_live_frame(frame, characters)
            rows = {
                Slot(0, port): [
                    ObservationRow(
                        int(frame["id"]),
                        flat,
                        controller_to_action_vec(canonical_pre_to_action(frame["ports"][port]["leader"]["pre"])),
                        reset=policy.last_frame is None,
                    )
                ]
                for port in ports
            }
            actions = policy.due_actions()
            inputs: dict[int, ControllerInputs] = {
                port: action_vec_to_controller(actions[Slot(0, port)][0]) for port in ports
            }
            policy_seconds += time.perf_counter() - before
            policy_before = policy_seconds

            def infer_after_flush(frame_rows: dict[Slot, list[ObservationRow]] = rows) -> None:
                nonlocal policy_seconds
                inference_started = time.perf_counter()
                policy.plan_rows(frame_rows)
                policy_seconds += time.perf_counter() - inference_started

            before = time.perf_counter()
            try:
                frame, playing = session.step(inputs, on_inputs_flushed=infer_after_flush)
            except SessionCanceled:
                if not canceled():
                    raise
                break
            step_seconds += time.perf_counter() - before - (policy_seconds - policy_before)
            frames += 1
            frame_seconds.append(time.perf_counter() - frame_started)
            if not playing:
                break
        elapsed = time.perf_counter() - started
    metrics = MatchMetrics(
        frames,
        elapsed,
        frames / elapsed,
        policy_seconds,
        step_seconds,
        cast(int, checkpoint.provenance["update"]),
        checkpoint.checkpoint_sha256,
        settings.mode,
        runtime,
        float(np.quantile(frame_seconds, 0.95) * 1000) if frame_seconds else 0.0,
        float(np.quantile(frame_seconds, 0.99) * 1000) if frame_seconds else 0.0,
        float(60 / np.convolve(frame_seconds, np.ones(60), mode="valid").max()) if len(frame_seconds) >= 60 else 0.0,
        graphics_backend,
    )
    np.save(output / "frame_seconds.npy", np.asarray(frame_seconds, dtype=np.float64))
    (output / "metrics.json").write_text(
        json.dumps(
            {
                **asdict(metrics),
                "seed": seed,
                "settings": recorded_settings,
                "delay": delay,
                "replan": replan,
                "conditioned_replan": plan_length(replan) if kind == "u3584" else replan,
                "lambda": initial_conditioning.lambda_value,
                "percentile": initial_conditioning.percentile,
                "final_conditioning": asdict(policy.conditioning),
                "conditioning_history": "conditioning-history.jsonl",
                "player_ids": dict(zip(ports, player_ids, strict=True)),
                "decoder_precision": precision,
                "model_kind": kind,
                "source_revision": revision,
                "timing_variance_ms": timing_variance,
                "format": "hal.play.match.v2",
                "inference_ms": (
                    {
                        "mean": float(np.mean(policy.inference_seconds) * 1000),
                        "p95": float(np.quantile(policy.inference_seconds, 0.95) * 1000),
                        "p99": float(np.quantile(policy.inference_seconds, 0.99) * 1000),
                    }
                    if kind == "o59" and isinstance(policy, O59Policy) and policy.inference_seconds
                    else None
                ),
            },
            indent=2,
        )
        + "\n"
    )
    return metrics
