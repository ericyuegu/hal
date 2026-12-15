"""Compare delayed 059 controller outputs on the same recorded frames across machines."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from hal.play.conditioning import Conditioning
from hal.play.inference import Backend
from hal.play.o59_checkpoint import load_o59
from hal.play.o59_inference import O59Policy
from hal.sim.native import OBSERVATION_FIELDS
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import Slot

ACTOR = "4888840dbf66304e9d62b3c00ca62cd4060beb6aff9f6407ae6db51280b4ef18"


def check_policy(manifest: Path, fixture: Path, backend: Backend = "ort") -> dict[str, str | float | int]:
    torch.set_num_threads(4)
    with np.load(fixture, allow_pickle=False) as archive:
        data = dict(archive)
        frames = [
            ObservationRow(i, {name: data[name][i].item() for name in OBSERVATION_FIELDS}, action, i == 0)
            for i, action in enumerate(data["input"])
        ]
    checkpoint = load_o59(manifest)
    if checkpoint.checkpoint_sha256 != ACTOR or len(frames) != 384:
        raise ValueError("Wrong checkpoint or replay length")
    policy = O59Policy(checkpoint, (2,), seed=42, backend=backend, delay=8, replan=4)
    slot = Slot(0, 2)
    try:
        policy.warmup()
        policy.set_conditioning(Conditioning(percentile=0.95))
        digests = []
        for game in range(2):
            if game:
                policy.restart(42, (0,))
            actions = []
            started = time.perf_counter()
            for row in frames:
                actions.append(policy.due_actions()[slot][0].copy())
                policy.plan_rows({slot: [row]})
            policy.finish_game()
            elapsed = time.perf_counter() - started
            outputs = np.stack(actions).astype("<f4")
            if not np.isfinite(outputs).all() or not outputs[256:].any() or outputs[:11].any():
                raise ValueError("Invalid controller stream")
            digests.append(hashlib.sha256(outputs.tobytes()).hexdigest())
        if digests[0] != digests[1]:
            raise ValueError("Rematch differs from first game")
        if digests[0] != "6088ea6277482856115739402b3446a20736aa109c4403921942d9f71b36a6f7":
            raise ValueError(f"Planner disagrees with the CPU reference: {digests[0]}")
        return {
            "actor": ACTOR,
            "backend": backend,
            "frames_per_game": len(frames),
            "digest": digests[0],
            "replay_fps": len(frames) / elapsed,
            "inference_ms_p95": float(np.percentile(policy.inference_seconds, 95) * 1000),
        }
    finally:
        policy.close()


def check_package(slippi: Path, folder: Path, backend: Backend = "ort") -> dict[str, str | float | int]:
    import melee

    from hal.play.app import bundled_manifest
    from hal.play.build_info import source_revision
    from hal.play.slippi import local_dolphin_version
    from hal.sim.session import Session

    damaged = folder / "wrong.exe"
    damaged.write_bytes(b"invalid")
    try:
        local_dolphin_version(damaged)
    except ValueError:
        pass
    else:
        raise ValueError("Invalid emulator accepted")
    version = local_dolphin_version(slippi)
    with Session(
        "unused.iso", dolphin_path=slippi, dolphin_version=version, blocking_input=True, wait_for_player_start=True
    ) as session:
        console = session._console
        console.setup_dolphin_controller(1, melee.ControllerType.GCN_ADAPTER)
        controller = melee.Controller(console=console, port=2, fix_analog_inputs=False)
        if sys.platform == "win32":
            import win32file
            import win32pipe

            server = win32pipe.CreateNamedPipe(
                console.get_dolphin_pipes_path(2),
                win32pipe.PIPE_ACCESS_INBOUND,
                win32pipe.PIPE_TYPE_BYTE | win32pipe.PIPE_WAIT,
                1,
                4096,
                4096,
                5000,
                None,
            )
            try:
                if not controller.connect():
                    raise RuntimeError("Controller failed to connect")
                controller.press_button(melee.Button.BUTTON_A)
                controller.flush()
                _, commands = win32file.ReadFile(server, 4096)
                if b"PRESS A" not in commands or b"FLUSH" not in commands:
                    raise RuntimeError(f"Unexpected commands: {commands!r}")
            finally:
                win32file.CloseHandle(server)
        else:
            fd = os.open(console.get_dolphin_pipes_path(2), os.O_RDONLY | os.O_NONBLOCK)
            try:
                if not controller.connect():
                    raise RuntimeError("Cannot open controller pipe")
                controller.press_button(melee.Button.BUTTON_A)
                controller.flush()
                commands = os.read(fd, 4096)
                if b"PRESS A" not in commands or b"FLUSH" not in commands:
                    raise RuntimeError("Bad controller commands")
            finally:
                os.close(fd)
    result = check_policy(bundled_manifest("o59"), Path(__file__).with_name("frames.npz"), backend)
    import onnxruntime as ort

    providers = ort.get_available_providers()
    if sys.platform == "win32" and "DmlExecutionProvider" not in providers:
        raise RuntimeError("Packaged DirectML runtime missing")
    result.update(
        providers=",".join(providers),
        source_revision=source_revision(),
        controller="pipe passed",
        slippi=version.version,
    )
    return result


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(
            json.dumps(
                check_package(
                    (
                        Path("Slippi")
                        / ("Slippi Dolphin.exe" if sys.platform == "win32" else "Slippi_Online-x86_64.AppImage")
                    ).resolve(strict=True),
                    Path(directory),
                )
            )
        )
