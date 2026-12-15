"""Run local practice on Windows or Linux while a separate process drives Dolphin."""

import json
import os
import secrets
import subprocess
import sys
import time
import tkinter as tk
import traceback
from contextlib import redirect_stderr
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import filedialog
from tkinter import messagebox
from tkinter import ttk

if sys.platform == "win32":
    import win32api
    import win32con
    import win32job


from hal.play.settings import CHARACTERS
from hal.play.settings import Settings
from hal.play.settings import load_settings
from hal.play.settings import save_settings

ROOT = Path(sys.executable).parent
WINDOWS = sys.platform == "win32"
EMULATOR = "Slippi Dolphin.exe" if WINDOWS else "Slippi_Online-x86_64.AppImage"
APPDATA = Path(os.environ["APPDATA"]) if WINDOWS else Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
SLIPPI = APPDATA / "Slippi Launcher" / "netplay" / EMULATOR
ENGINES = {"ONNX CPU": "ort", "PyTorch CPU": "cpu"}
if WINDOWS:
    ENGINES["DirectML GPU (experimental)"] = "dml"
else:
    import onnxruntime

    if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
        ENGINES["CUDA GPU (experimental)"] = "cuda"
LABELS = {
    "CPTFALCON": "Captain Falcon",
    "POPO": "Ice Climbers",
    "DOC": "Dr. Mario",
    "YLINK": "Young Link",
    "DK": "Donkey Kong",
    "GAMEANDWATCH": "Mr. Game & Watch",
    "JIGGLYPUFF": "Jigglypuff",
    "MEWTWO": "Mewtwo",
}
NAMES = {LABELS.get(key, key.title()): key for key in CHARACTERS}
GREEN = "#096e62"
INK = "#142124"
PAPER = "#f1f4f5"


def worker(folder: Path) -> None:
    # Wait for the parent to attach this process to its job before launching Dolphin.
    for _ in range(300):
        if (folder / "ready").exists():
            break
        time.sleep(0.05)
    else:
        raise TimeoutError("HAL could not start the match worker.")
    with (
        (folder / "worker.log").open("w", encoding="utf-8", buffering=1) as log,
        redirect_stderr(log),
        redirect_stdout(log),
    ):
        if (folder / "stop").exists():
            return
        try:
            import torch

            from hal.play.app import bundled_manifest
            from hal.play.games import run_games
            from hal.sim.session import SessionCanceled

            choice = (folder / "engine.txt").read_text()
            backend = ENGINES[choice]
            torch.set_num_threads(4)
            settings = load_settings(folder / "settings.json")
            print(f"Inference: {choice}", flush=True)

            def stopped() -> bool:
                return (folder / "stop").exists()

            def started(pid: int) -> None:
                (folder / "dolphin.pid").write_text(str(pid))

            if stopped():
                return
            try:
                run_games(
                    settings,
                    bundled_manifest("o59"),
                    folder,
                    stopped,
                    started,
                    seed=secrets.randbits(32),
                    backend=backend,
                )
            except SessionCanceled:
                if not stopped():
                    raise
        except Exception as error:
            traceback.print_exc()
            (folder / "error.txt").write_text(str(error), encoding="utf-8")
            raise SystemExit(1) from error


class Practice:
    def __init__(self, root: tk.Tk, home: Path) -> None:
        self.root = root
        self.home = home
        self.file = home / "settings.json"
        self.settings = load_settings(self.file) if self.file.exists() else Settings(model="o59", o59_timing="8/4")
        if self.settings.model != "o59" or self.settings.mode != "play":
            raise ValueError("Practice requires the 059 model and play mode.")
        if not Path(self.settings.slippi).is_file():
            self.settings = replace(self.settings, slippi=str(SLIPPI))
        self.process: subprocess.Popen[bytes] | None = None
        self.job = None
        self.stop_at: float | None = None
        self.closing = False
        self.revision = 0
        self.waiting = False
        root.title("HAL")
        root.configure(bg=PAPER, padx=26, pady=22)
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.option_add("*Font", "{Segoe UI} 10")
        top = tk.Frame(root, bg=PAPER)
        top.pack(fill="x", pady=(0, 18))
        tk.Label(top, text="H", font=("Segoe UI", 18, "bold"), bg=GREEN, fg="white", width=3).pack(side="left")
        tk.Label(top, text="HAL", font=("Segoe UI", 19, "bold"), bg=PAPER, fg=INK).pack(side="left", padx=10)
        ttk.Button(top, text="Logs & replays", command=self.logs).pack(side="right")
        match = tk.Frame(root, bg="white", padx=18, pady=14)
        match.pack(fill="x", pady=(0, 12))
        tk.Label(match, text="Bot character", bg="white", fg=INK, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.character = ttk.Combobox(match, values=list(NAMES), state="readonly", width=38, font=("Segoe UI", 12))
        self.character.current(list(NAMES.values()).index(self.settings.character))
        self.character.pack(fill="x", pady=(6, 12))
        tk.Label(match, text="Inference", bg="white", fg=INK, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.engine = ttk.Combobox(match, values=list(ENGINES), state="readonly", width=38)
        self.engine.current(0)
        self.engine.pack(fill="x", pady=(6, 10))
        self.auto = tk.BooleanVar(value=True)
        tk.Checkbutton(
            match, text="Return to character select", variable=self.auto, bg="white", fg=INK, activebackground="white"
        ).pack(anchor="w")
        files = tk.Frame(root, bg="white", padx=18, pady=12)
        files.pack(fill="x")
        self.paths = []
        self.browse = []
        for i, title in enumerate(("Slippi Dolphin", "Melee disc image")):
            line = tk.Frame(files, bg="white")
            line.pack(fill="x", pady=5)
            btn = ttk.Button(line, text="Choose…", command=lambda index=i: self.choose(index))
            btn.pack(side="right")
            self.browse.append(btn)
            tk.Label(line, text=title, font=("Segoe UI", 10, "bold"), bg="white", fg=INK).pack(anchor="w")
            label = tk.Label(line, bg="white", fg=GREEN)
            label.pack(anchor="w")
            self.paths.append(label)
        self.status = tk.Label(
            root, text="Connect your controller to port 1.", bg=PAPER, fg="#485860", wraplength=386, justify="left"
        )
        self.status.pack(anchor="w", pady=12)
        footer = tk.Frame(root, bg=PAPER)
        footer.pack(fill="x")
        self.end = ttk.Button(footer, text="End session", command=self.stop)
        self.go = tk.Button(
            footer,
            text="Start practice",
            command=self.start,
            bg=GREEN,
            fg="white",
            activebackground="#075448",
            activeforeground="white",
            relief="flat",
            font=("Segoe UI", 11, "bold"),
            pady=9,
        )
        self.go.pack(fill="x", expand=True)
        self.refresh()

    def logs(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        if WINDOWS:
            os.startfile(self.home)
        else:
            subprocess.Popen(["xdg-open", str(self.home)])

    def refresh(self) -> None:
        ready = True
        for label, value in zip(self.paths, (self.settings.slippi, self.settings.iso), strict=True):
            path = Path(value)
            ready = ready and path.is_file()
            label.configure(text=path.name[-38:] if path.is_file() else "Choose a file")
        self.go.configure(state="normal" if ready else "disabled")

    def choose(self, i: int) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            filetypes=[("Melee disc image", "*.iso *.gcm *.ciso")]
            if i
            else [("Slippi Dolphin", "*.exe" if WINDOWS else "*.AppImage")],
        )
        if not path:
            return
        self.settings = replace(self.settings, iso=path) if i else replace(self.settings, slippi=path)
        save_settings(self.file, self.settings)
        self.refresh()

    def save(self) -> None:
        self.settings = replace(self.settings, character=NAMES[self.character.get()])
        save_settings(self.file, self.settings)

    def start(self) -> None:
        self.save()
        if self.process is not None:
            if not self.waiting or self.stop_at is not None:
                return
            s = self.settings
            request = {
                "version": 2,
                "revision": self.revision,
                "character": s.character,
                "player1_character": s.player1_character,
                "stage": s.stage,
                "player1_sd_stocks": 0,
                "player2_sd_stocks": 0,
                "player1_identity": s.player1_identity,
                "player2_identity": s.player2_identity,
            }
            temp = self.folder / "next.tmp"
            temp.write_text(json.dumps(request))
            temp.replace(self.folder / "next-game.json")
            self.waiting = False
            self.go.pack_forget()
            self.status.configure(text="Choose your character, press Start, then pick a stage.")
            return
        self.folder = self.home / "matches" / (time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3))
        save_settings(self.folder / "settings.json", self.settings)
        self.revision = 0
        (self.folder / "engine.txt").write_text(self.engine.get())
        try:
            if not WINDOWS:
                self.process = subprocess.Popen([sys.executable, "--worker", str(self.folder)], start_new_session=True)
            else:
                self.job = win32job.CreateJobObject(None, f"HAL-{secrets.token_hex(16)}")
                info = win32job.QueryInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation)
                info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                win32job.SetInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation, info)
                self.process = subprocess.Popen([sys.executable, "--worker", str(self.folder)])
                handle = win32api.OpenProcess(
                    win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, self.process.pid
                )
                try:
                    win32job.AssignProcessToJobObject(self.job, handle)
                finally:
                    win32api.CloseHandle(handle)
            (self.folder / "ready").touch()
        except Exception:
            if self.process is not None:
                self.process.kill()
                self.process.wait()
                self.process = None
            if self.job is not None:
                self.job.Close()
                self.job = None
            raise
        self.engine.configure(state="disabled")
        self.go.pack_forget()
        self.end.pack(fill="x")
        for b in self.browse:
            b.configure(state="disabled")
        self.status.configure(text="Loading the bot…")
        self.root.after(150, self.poll)

    def poll(self) -> None:
        assert self.process is not None
        code = self.process.poll()
        if code is not None:
            if self.job is not None:
                self.job.Close()
                self.job = None
            self.process = None
            if self.closing:
                self.root.destroy()
                return
            error = self.folder / "error.txt"
            if code and self.stop_at is None:
                message = error.read_text(encoding="utf-8") if error.exists() else "Open the match log for details."
                messagebox.showerror("Could not run practice", message)
            self.stop_at = None
            self.waiting = False
            self.status.configure(text="Session ended.")
            self.engine.configure(state="readonly")
            self.end.pack_forget()
            self.end.configure(state="normal")
            self.go.configure(text="Start practice")
            self.go.pack(fill="x")
            for b in self.browse:
                b.configure(state="normal")
            self.refresh()
            return
        self.root.after(150, self.poll)
        if self.stop_at is not None:
            if time.monotonic() - self.stop_at > 5:
                if WINDOWS:
                    win32job.TerminateJobObject(self.job, 1)
                else:
                    self.process.kill()
            return
        state = self.folder / "session-state.json"
        if not state.exists():
            return
        data = json.loads(state.read_text())
        if data["state"] == "waiting" and data["game"] > self.revision:
            self.revision = data["game"]
            self.waiting = True
            if self.auto.get():
                self.start()
            else:
                self.status.configure(text="Choose the next bot character.")
                self.go.configure(text="Character select")
                self.go.pack(fill="x", pady=(8, 0))
        elif not self.waiting and (self.folder / "dolphin.pid").exists():
            self.status.configure(text="Press Start and pick a stage in Dolphin. Bot changes apply next game.")

    def stop(self) -> None:
        if self.stop_at is None:
            self.stop_at = time.monotonic()
            (self.folder / "stop").touch()
            self.end.configure(state="disabled")
            self.go.pack_forget()
            self.status.configure(text="Ending session…")

    def close(self) -> None:
        self.save()
        if self.process is None:
            self.root.destroy()
        else:
            self.closing = True
            self.stop()


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        report = Path(sys.argv[2])
        try:
            report.write_text("Loading the model libraries")
            from check import check_package

            with TemporaryDirectory() as directory:
                report.write_text("Opening practice")
                root = tk.Tk()
                ui = Practice(root, Path(directory))
                root.update()
                ui.character.current(1)
                report.write_text("Checking worker cancellation")
                ui.start()
                ui.stop()
                if ui.process is None or ui.process.wait(timeout=45) != 0 or (ui.folder / "dolphin.pid").exists():
                    raise RuntimeError("Failed to cancel practice during startup")
                ui.poll()
                ui.close()
                if load_settings(ui.file).character != "FALCO":
                    raise ValueError("Character selection was lost")
                report.write_text("Checking controller and policy")
                fixture = ROOT / "Slippi" / EMULATOR
                result = check_package(
                    Path(os.environ.get("HAL_CHECK_SLIPPI", fixture if fixture.exists() else SLIPPI)),
                    Path(directory),
                    os.environ.get("HAL_CHECK_BACKEND", "ort"),
                )
            report.write_text(json.dumps(result))
        except Exception:
            report.write_text(traceback.format_exc())
            raise SystemExit(1) from None
        return
    root = tk.Tk()
    try:
        Practice(root, (Path(os.environ["LOCALAPPDATA"]) if WINDOWS else APPDATA) / "HAL")
        root.mainloop()
    except (ValueError, OSError) as error:
        messagebox.showerror("HAL", str(error))
