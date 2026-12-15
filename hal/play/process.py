"""Start the match process, then bound shutdown of Dolphin and its workers."""

import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import IO


def kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        if sys.platform != "darwin":
            raise
        # Darwin can report EPERM after the group's last process exits.
        # Recheck live membership before treating the group as finished.
        result = subprocess.run(["/bin/ps", "-axo", "pgid=,stat="], capture_output=True, text=True, check=True)
        for line in result.stdout.splitlines():
            group, status = line.split()
            if int(group) == pid and not status.startswith("Z"):
                raise


class MatchProcess:
    def __init__(self) -> None:
        self.process: subprocess.Popen[bytes] | None = None
        self.output: Path | None = None
        self.log: IO[bytes] | None = None
        self.stopping_at: float | None = None

    def start(self, settings: Path, manifest: Path, output: Path) -> None:
        if self.process is not None:
            raise RuntimeError("the previous match process has not finished")
        output.mkdir(parents=True, exist_ok=False)
        self.output = output
        self.log = (output / "match.log").open("wb")
        command = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "hal.play.app"]
        try:
            self.process = subprocess.Popen(
                [*command, "--worker", str(settings), str(manifest), str(output)],
                stdout=self.log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError:
            self.log.close()
            self.log = None
            raise
        self.stopping_at = None

    def stop(self) -> None:
        if self.process is not None and self.stopping_at is None:
            self.stopping_at = time.monotonic()
            with suppress(ProcessLookupError):
                self.process.send_signal(signal.SIGTERM)

    def poll(self) -> int | None:
        process = self.process
        if process is None:
            return None
        status = process.poll()
        if status is None and (self.stopping_at is None or time.monotonic() - self.stopping_at < 3):
            return None
        if self.output is not None:
            pid_file = self.output / "dolphin.pid"
            if pid_file.exists():
                pid = int(pid_file.read_text())
                if pid <= 1:
                    raise ValueError("invalid Dolphin process group")
                kill_process_group(pid)
        kill_process_group(process.pid)
        status = process.wait(timeout=2)
        if self.log is not None:
            self.log.close()
        self.log = None
        self.process = None
        self.stopping_at = None
        return status
