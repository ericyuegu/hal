"""Identify Slippi netplay builds for local Mac matches."""

import hashlib
import os
import plistlib
import sys
from pathlib import Path

import melee.console

from hal.sim.netplay import tested_dolphin_version


class SlippiAppError(ValueError):
    pass


def mac_slippi_build(executable: Path) -> str:
    contents = executable.parent.parent
    if executable.parent.name != "MacOS" or contents.name != "Contents" or contents.parent.suffix != ".app":
        raise SlippiAppError("Choose the Slippi Dolphin app from Slippi Launcher.")
    with (contents / "Info.plist").open("rb") as source:
        info = plistlib.load(source)
    if (
        not isinstance(info, dict)
        or info.get("CFBundleIdentifier") != "com.project-slippi.dolphin"
        or info.get("CFBundleExecutable") != executable.name
        or not executable.is_file()
        or not os.access(executable, os.X_OK)
    ):
        raise SlippiAppError("Choose the Slippi Dolphin app from Slippi Launcher.")
    # Netplay and Playback share the same bundle identifier and revision on macOS.
    profile = contents / "Resources/Sys/GameSettings/GALE01r2.ini"
    if not profile.is_file() or b"$Required: Slippi Playback" in profile.read_bytes():
        raise SlippiAppError("Choose Slippi Launcher's netplay app for local practice.")
    # The Mac plist reports Dolphin 5.0 across Slippi releases. Record the actual
    # executable without launching a second GUI process to query --version.
    with executable.open("rb") as source:
        return "sha256:" + hashlib.file_digest(source, "sha256").hexdigest()


def resolve_slippi(selected: Path) -> Path:
    selected = selected.expanduser().resolve(strict=True)
    if selected.suffix == ".app":
        with (selected / "Contents/Info.plist").open("rb") as source:
            info = plistlib.load(source)
        executable = info.get("CFBundleExecutable") if isinstance(info, dict) else None
        if not isinstance(executable, str) or Path(executable).name != executable:
            raise SlippiAppError("Slippi bundle has an invalid executable name")
        selected = selected / "Contents/MacOS" / executable
    if not selected.is_file():
        raise SlippiAppError(f"Slippi executable is missing: {selected}")
    return selected


def local_dolphin_version(executable: Path) -> melee.console.DolphinVersion:
    if sys.platform != "darwin":
        return tested_dolphin_version(str(executable))
    build = mac_slippi_build(executable)
    print(f"Slippi Dolphin for Mac ({build})", flush=True)
    return melee.console.DolphinVersion(mainline=False, version=build, build=melee.console.DolphinBuild.NETPLAY)
