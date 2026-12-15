"""Freeze HAL with the staged desktop dependencies and run the offline check outside the checkout."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    build = Path("build")
    build.mkdir(exist_ok=True)
    metadata = build / "build-info.json"
    metadata.write_text(json.dumps({"format": "hal.play.build.v1", "source_revision": commit}))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--windowed",
            "--onedir",
            "--name",
            "HAL",
            "--paths",
            ".",
            # jaxtyping 0.3.11 probes the version of the setuptools-vendored typeguard alias.
            "--copy-metadata",
            "typeguard",
            "--collect-binaries",
            "onnxruntime",
            "--exclude-module",
            "onnx",
            "--collect-data",
            "melee",
            "--add-data",
            "hal/play/o59:hal/play/o59",
            "--add-data",
            "build/build-info.json:hal/play",
            "--add-data",
            "packaging/windows/frames.npz:.",
            "--exclude-module",
            "hal.play.apple",
            "--exclude-module",
            "pytest",
            "--exclude-module",
            "matplotlib",
            "--exclude-module",
            "IPython",
            "packaging/windows/entry.py",
        ],
        check=True,
    )
    folder = Path("dist/HAL")
    exe = "HAL.exe" if sys.platform == "win32" else "HAL"
    emulator = "Slippi Dolphin.exe" if sys.platform == "win32" else "Slippi_Online-x86_64.AppImage"
    shutil.copy("Notices.txt", folder)
    with TemporaryDirectory(prefix="HAL practice test ") as temp:
        copy = Path(temp) / "HAL"
        shutil.copytree(folder, copy)
        shutil.copytree("Slippi", copy / "Slippi")
        if not (copy / "Slippi" / emulator).is_file():
            raise ValueError("Missing emulator fixture")
        if sys.platform == "linux":
            subprocess.run(
                [str(copy / exe), "-m", "hal.sim.pdeathsig_exec", "/usr/bin/true"], cwd=temp, timeout=20, check=True
            )
        report = Path(temp) / "result.json"
        try:
            task = subprocess.run([str(copy / exe), "--check", str(report)], cwd=temp, timeout=360, check=False)
        finally:
            print(report.read_text() if report.exists() else "No report from HAL.exe", flush=True)
        task.check_returncode()
        result = json.loads(report.read_text())
        if result["source_revision"] != commit:
            raise ValueError("Wrong revision in Windows package")


if __name__ == "__main__":
    main()
