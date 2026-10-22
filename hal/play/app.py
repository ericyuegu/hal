"""Display local match settings, then launch matches in a separate process."""

import json
import multiprocessing
import os
import secrets
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import cast

from hal.play.process import MatchProcess
from hal.play.settings import CHARACTERS
from hal.play.settings import STAGES
from hal.play.settings import Mode
from hal.play.settings import Settings
from hal.play.settings import application_directory
from hal.play.settings import load_settings
from hal.play.settings import save_settings


def bundled_manifest() -> Path:
    directory = Path(__file__).resolve().parent / "checkpoint"
    manifests = list(directory.glob("update-*.json"))
    if len(manifests) != 1:
        raise ValueError("HAL Play needs a single bundled checkpoint manifest")
    return manifests[0]


def watch_parent(parent_pid: int, canceled: threading.Event, finished: threading.Event) -> None:
    while not finished.wait(0.1):
        if os.getppid() != parent_pid:
            canceled.set()
            return


def run_worker(settings_path: Path, manifest: Path, output: Path) -> None:
    parent_pid = os.getppid()
    canceled = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _sig, _frame: canceled.set())
    from hal.play.runner import run_match
    from hal.sim.session import SessionCanceled

    def dolphin_started(pid: int) -> None:
        temporary = output / "dolphin.partial"
        temporary.write_text(str(pid))
        temporary.replace(output / "dolphin.pid")

    finished = threading.Event()
    watcher = threading.Thread(target=watch_parent, args=(parent_pid, canceled, finished), daemon=True)
    watcher.start()
    try:
        run_match(
            load_settings(settings_path), manifest, output, canceled.is_set, dolphin_started, seed=secrets.randbits(32)
        )
    except SessionCanceled:
        if not canceled.is_set():
            raise
    finally:
        finished.set()
        watcher.join(timeout=0.25)


def main() -> None:
    multiprocessing.freeze_support()
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        run_worker(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--verify-bundle":
        from hal.play.build_info import source_revision
        from hal.play.checkpoint import verified_checkpoint

        checkpoint = verified_checkpoint(bundled_manifest())
        Path(sys.argv[2]).write_text(
            json.dumps(
                {
                    "update": checkpoint.provenance["update"],
                    "sha256": checkpoint.checkpoint_sha256,
                    "decoder_precision": checkpoint.model.decoder_precision,
                    "source_revision": source_revision(),
                }
            )
        )
        return
    import tkinter as tk
    from tkinter import filedialog
    from tkinter import messagebox
    from tkinter import ttk

    root = tk.Tk()
    root.title("HAL Play")
    root.resizable(False, False)
    directory = (
        Path(sys.argv[2]).parent / "gui-settings"
        if len(sys.argv) == 3 and sys.argv[1] == "--gui-check"
        else application_directory()
    )
    settings_path = directory / "settings.json"
    try:
        saved = load_settings(settings_path)
        installed = Path.home() / "Library/Application Support/Slippi Launcher/netplay/Slippi Dolphin.app"
        if not saved.slippi and installed.is_dir():
            saved = replace(saved, slippi=str(installed))
        manifest = bundled_manifest()
        metadata = json.loads(manifest.read_text())
    except (OSError, ValueError) as error:
        messagebox.showerror("HAL Play", str(error), parent=root)
        root.destroy()
        return
    process = MatchProcess()
    closing, restarting = False, False
    values = {
        name: tk.StringVar(value=getattr(saved, name)) for name in ("slippi", "iso", "mode", "character", "stage")
    }
    panel = ttk.Frame(root, padding=16)
    panel.grid()
    ttk.Label(panel, text=f"O65 update {metadata['update']}  |  MPS inference").grid(
        row=0, column=0, columnspan=3, sticky="w", pady=(0, 12)
    )

    def pick_slippi() -> None:
        selected = filedialog.askopenfilename(
            parent=root, title="Select Slippi Dolphin.app", filetypes=[("Slippi Dolphin", "*.app"), ("All files", "*")]
        )
        if selected:
            values["slippi"].set(selected)

    def pick_iso() -> None:
        selected = filedialog.askopenfilename(
            parent=root, title="Select Melee ISO", filetypes=[("Melee disc", "*.iso *.ciso *.gcm"), ("All files", "*")]
        )
        if selected:
            values["iso"].set(selected)

    for row, (name, label, picker) in enumerate(
        (("slippi", "Slippi app", pick_slippi), ("iso", "Melee ISO", pick_iso)), start=1
    ):
        ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(panel, textvariable=values[name], width=46).grid(row=row, column=1, padx=8)
        ttk.Button(panel, text="Choose...", command=picker).grid(row=row, column=2)
    modes = ttk.Frame(panel)
    modes.grid(row=3, column=0, columnspan=3, sticky="w", pady=10)
    ttk.Radiobutton(modes, text="Play against bot", variable=values["mode"], value="play").pack(side="left")
    ttk.Radiobutton(modes, text="Watch bots", variable=values["mode"], value="watch").pack(side="left", padx=16)
    for row, name, choices in ((4, "character", CHARACTERS), (5, "stage", STAGES)):
        ttk.Label(panel, text="Bot character" if name == "character" else "Stage").grid(
            row=row, column=0, sticky="w", pady=4
        )
        ttk.Combobox(panel, textvariable=values[name], values=choices, state="readonly", width=30).grid(
            row=row, column=1, columnspan=2, sticky="w", padx=8
        )
    ttk.Label(panel, text="Play: adapter on port 1. Choose your character in Dolphin.").grid(
        row=6, column=0, columnspan=3, sticky="w", pady=10
    )
    status = tk.StringVar(value="Ready")
    ttk.Label(panel, textvariable=status, wraplength=510).grid(row=8, column=0, columnspan=3, sticky="w", pady=(10, 0))

    def persist() -> None:
        mode = values["mode"].get()
        if mode not in ("play", "watch"):
            raise ValueError("unsupported match mode")
        save_settings(
            settings_path,
            Settings(
                values["slippi"].get(),
                values["iso"].get(),
                cast(Mode, mode),
                values["character"].get(),
                values["stage"].get(),
            ),
        )

    def start() -> None:
        nonlocal restarting
        try:
            persist()
            settings = load_settings(settings_path)
            if not settings.slippi or not settings.iso:
                raise ValueError("Choose the Slippi app and Melee ISO first.")
            output = directory / "matches" / f"{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}"
            process.start(settings_path, manifest, output)
            status.set("Starting match. Logs and replays are available in the folder below.")
        except (OSError, ValueError, RuntimeError) as error:
            restarting = False
            messagebox.showerror("Cannot start match", str(error), parent=root)

    def stop() -> None:
        nonlocal restarting
        restarting = False
        process.stop()
        status.set("Stopping...")

    def rematch() -> None:
        nonlocal restarting
        if process.process is None:
            start()
        else:
            restarting = True
            process.stop()
            status.set("Stopping for rematch...")

    def folder() -> None:
        import subprocess

        directory.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["/usr/bin/open", str(directory)])

    buttons = ttk.Frame(panel)
    buttons.grid(row=7, column=0, columnspan=3, sticky="w")
    start_button = ttk.Button(buttons, text="Start", command=start)
    start_button.pack(side="left")
    ttk.Button(buttons, text="Stop", command=stop).pack(side="left", padx=8)
    ttk.Button(buttons, text="Rematch", command=rematch).pack(side="left")
    ttk.Button(buttons, text="Logs and replays", command=folder).pack(side="left", padx=8)

    def quit_app() -> None:
        nonlocal closing, restarting
        try:
            persist()
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot save settings", str(error), parent=root)
        closing, restarting = True, False
        process.stop()

    def poll() -> None:
        nonlocal restarting
        result = process.poll()
        if result is not None:
            status.set(
                "Match finished. Use Rematch to play again."
                if result == 0
                else f"Match stopped (exit {result}). Details are in match.log."
            )
            if restarting:
                restarting = False
                start()
        start_button.configure(state="normal" if process.process is None else "disabled")
        if closing and process.process is None:
            root.destroy()
            return
        root.after(100, poll)

    root.protocol("WM_DELETE_WINDOW", quit_app)
    root.createcommand("::tk::mac::Quit", quit_app)
    if len(sys.argv) == 3 and sys.argv[1] == "--gui-check":
        # Exercise Tcl/Tk loading and the normal close path in the packaged app.
        root.after(500, lambda: (Path(sys.argv[2]).write_text("ok"), root.eval("::tk::mac::Quit")))
    poll()
    root.mainloop()


if __name__ == "__main__":
    main()
