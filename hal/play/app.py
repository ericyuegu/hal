"""Run the packaged match worker while the native Mac window owns its lifecycle."""

import json
import multiprocessing
import os
import secrets
import signal
import sys
import threading
from pathlib import Path
from typing import cast

from hal.play.conditioning import Conditioning
from hal.play.conditioning import write_conditioning
from hal.play.settings import Model
from hal.play.settings import load_settings


def bundled_manifest(model: Model = "o65") -> Path:
    root = Path(__file__).resolve().parent
    if model == "u3584":
        return root / "u3584/actor.pt"
    if model == "o59":
        return root / "o59/o59.json"
    if model == "pi_ref":
        manifest = root / "reference/reference.json"
        if not manifest.is_file():
            raise FileNotFoundError("the pretrained model is missing from this build")
        return manifest
    if model != "o65":
        raise ValueError("unsupported model selection")
    manifests = list((root / "checkpoint").glob("update-*.json"))
    if len(manifests) != 1:
        raise ValueError("HAL needs a single bundled O65 checkpoint manifest")
    return manifests[0]


def watch_parent(parent_pid: int, canceled: threading.Event, finished: threading.Event) -> None:
    while not finished.wait(0.1):
        if os.getppid() != parent_pid:
            canceled.set()
            return


def run_worker(settings_path: Path, manifest: Path, output: Path, *, tournament: bool = False) -> None:
    parent_pid = os.getppid()
    if os.getpgrp() != os.getpid():
        os.setsid()
    canceled = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _sig, _frame: canceled.set())
    from hal.play.games import run_games
    from hal.sim.session import SessionCanceled

    def dolphin_started(pid: int) -> None:
        temporary = output / "dolphin.partial"
        temporary.write_text(str(pid))
        temporary.replace(output / "dolphin.pid")

    finished = threading.Event()
    watcher = threading.Thread(target=watch_parent, args=(parent_pid, canceled, finished), daemon=True)
    watcher.start()
    try:
        settings = load_settings(settings_path)
        output.mkdir(parents=True, exist_ok=True)
        control = output / "conditioning.json"
        if not control.exists():
            write_conditioning(control, Conditioning(settings.lambda_value, settings.percentile), 0)
        run_games(
            settings,
            manifest,
            output,
            canceled.is_set,
            dolphin_started,
            seed=secrets.randbits(32),
            tournament=tournament,
        )
    except SessionCanceled:
        if not canceled.is_set():
            raise
    finally:
        finished.set()
        watcher.join(timeout=0.25)


def main() -> None:
    multiprocessing.freeze_support()
    if sys.argv[1:] == ["--verify-metal"]:
        import mlx.core as mx

        if mx.add(mx.array([1, 2]), 1, stream=mx.gpu).tolist() != [2, 3]:
            raise RuntimeError("MLX Metal computation failed")
        return
    if len(sys.argv) == 5 and sys.argv[1] in ("--worker", "--set-worker"):
        run_worker(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), tournament=sys.argv[1] == "--set-worker")
        return
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--verify-bundle":
        from hal.play.build_info import source_revision
        from hal.play.checkpoint import verified_checkpoint

        model = sys.argv[2] if len(sys.argv) == 4 else "o65"
        if model not in ("o65", "pi_ref", "o59", "u3584"):
            raise ValueError("unsupported model selection")
        from hal.play.o59_checkpoint import O59Checkpoint
        from hal.play.o59_checkpoint import load_o59

        checkpoint = (
            load_o59(bundled_manifest("o59"))
            if model == "o59"
            else verified_checkpoint(bundled_manifest(cast(Model, model)))
        )
        Path(sys.argv[-1]).write_text(
            json.dumps(
                {
                    "model": model,
                    "update": checkpoint.provenance["update"],
                    "sha256": checkpoint.checkpoint_sha256,
                    "decoder_precision": "fp32"
                    if isinstance(checkpoint, O59Checkpoint)
                    else checkpoint.model.decoder_precision,
                    "source_revision": source_revision(),
                }
            )
        )
        return
    if getattr(sys, "frozen", False):
        frontend = Path(sys.executable).with_name("HAL")
        os.execv(frontend, [str(frontend), *sys.argv[1:]])
    raise SystemExit("Open HAL.app to use the native window, or run scripts/play_o65.py for the CLI.")


if __name__ == "__main__":
    main()
