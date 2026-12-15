"""Validate the tested Slippi 3.6.4 executable for local matches."""

import hashlib
import platform
import plistlib
import subprocess
import sys
from pathlib import Path

import melee.console

from hal.sim.netplay import tested_dolphin_version

WINDOWS_SHA256 = "a837d9f76b68c40b213618d584bdd1d4330224c58b595446f3538ff22a2f7518"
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
    if sys.platform not in ("darwin", "win32"):
        return tested_dolphin_version(str(executable))
    with executable.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if sys.platform == "win32":
        if digest != WINDOWS_SHA256:
            raise ValueError("Choose Slippi Dolphin.exe from the official Windows 3.6.4 release.")
    elif digest not in (MAC_EXECUTABLE_SHA256, LOCAL_SHA256):
        raise ValueError(
            f"unsupported local Slippi executable (sha256 {digest}); select Slippi Local or official Slippi 3.6.4"
        )
    # The official 3.6.4 Mac release contains an Intel executable.
    if sys.platform == "darwin" and platform.machine() == "arm64":
        result = subprocess.run(["/usr/bin/arch", "-x86_64", "/usr/bin/true"], capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError("Slippi 3.6.4 requires Rosetta. Install Rosetta, then start the match again.")
    return melee.console.DolphinVersion(mainline=False, version="3.6.4", build=melee.console.DolphinBuild.NETPLAY)
