"""Identify local Slippi builds independently of online evaluation."""

import hashlib
import os
import platform
import plistlib
import subprocess
import sys
from pathlib import Path

import melee.console

MAC_DMG_SHA256 = "f9732bc93370f74dc4dd52194a5182018b4272b1dfbb4cb001a972b9b89ae82f"
MAC_EXECUTABLE_SHA256 = "854605a2db08be12b5300f27980772349a3107ebcc243cc82cfd71c5d48eae8b"
LOCAL_SHA256 = "83bae24e41f95574441eceef53d5879595d4c1bfa8f78a4c2ecd966e4668788b"
MAC_RELEASE = "https://github.com/project-slippi/Ishiiruka/releases/tag/v3.6.4"


def resolve_slippi(selected: Path) -> Path:
    selected = selected.expanduser().resolve(strict=True)
    if selected.suffix == ".app":
        with (selected / "Contents/Info.plist").open("rb") as source:
            info = plistlib.load(source)
        executable = info.get("CFBundleExecutable")
        if not isinstance(executable, str) or Path(executable).name != executable:
            raise ValueError("Slippi bundle has an invalid executable name")
        selected = selected / "Contents/MacOS" / executable
    if not selected.is_file():
        raise ValueError(f"Slippi executable is missing: {selected}")
    return selected


def local_dolphin_version(executable: Path) -> melee.console.DolphinVersion:
    with executable.open("rb") as source:
        magic = source.read(4)
        source.seek(0)
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if sys.platform in ("linux", "win32"):
        if sys.platform == "win32":
            valid = magic.startswith(b"MZ") and executable.name.lower() == "slippi dolphin.exe"
        else:
            valid = (
                magic == b"\x7fELF" and executable.name.startswith("Slippi_Online") and os.access(executable, os.X_OK)
            )
        if not valid:
            raise ValueError("Choose Slippi Launcher's netplay executable.")
        print(f"Local Slippi SHA-256 {digest}", flush=True)
        return melee.console.DolphinVersion(False, "sha256:" + digest, melee.console.DolphinBuild.NETPLAY)
    if sys.platform != "darwin":
        raise ValueError("Unsupported local platform")
    if digest not in (MAC_EXECUTABLE_SHA256, LOCAL_SHA256):
        raise ValueError(
            f"unsupported local Slippi executable (sha256 {digest}); select Slippi Local or official Slippi 3.6.4"
        )
    # The official 3.6.4 Mac release contains an Intel executable.
    if sys.platform == "darwin" and platform.machine() == "arm64":
        result = subprocess.run(["/usr/bin/arch", "-x86_64", "/usr/bin/true"], capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError("Slippi 3.6.4 requires Rosetta. Install Rosetta, then start the match again.")
    return melee.console.DolphinVersion(mainline=False, version="3.6.4", build=melee.console.DolphinBuild.NETPLAY)
