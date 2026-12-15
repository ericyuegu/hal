"""Bundle the match worker, compile the native window, sign the assembled app."""

import plistlib
import subprocess
import sys
from pathlib import Path

from hal.play.catalog import write_catalog


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    write_catalog(root / "hal/play")
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", str(root / "packaging/hal_play/HAL_Play.spec")],
        cwd=root,
        check=True,
    )
    app = root / "dist/HAL.app"
    native = app / "Contents/MacOS/HAL"
    sources = sorted((root / "packaging/hal_play/native").glob("*.swift"))
    subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-parse-as-library",
            "-O",
            "-warnings-as-errors",
            "-target",
            "arm64-apple-macos14",
            "-module-cache-path",
            str(root / "build/swift-cache"),
            *map(str, sources),
            "-o",
            str(native),
        ],
        check=True,
    )
    iconset = root / "build/HALPlay.iconset"
    subprocess.run(
        [
            "xcrun",
            "swift",
            "-module-cache-path",
            str(root / "build/swift-cache"),
            str(root / "packaging/hal_play/icon.swift"),
            str(iconset),
        ],
        check=True,
    )
    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset), "-o", str(app / "Contents/Resources/HALPlay.icns")], check=True
    )
    plist_path = app / "Contents/Info.plist"
    with plist_path.open("rb") as source:
        info = plistlib.load(source)
    info["CFBundleExecutable"] = "HAL"
    info["CFBundleName"] = "HAL"
    info["CFBundleDisplayName"] = "HAL"
    info["CFBundleIconFile"] = "HALPlay.icns"
    info["NSHumanReadableCopyright"] = "HAL, Mac test build"
    with plist_path.open("wb") as target:
        plistlib.dump(info, target)
    # PyInstaller signs its entry executable with the bundle Info.plist hash.
    # Re-sign that helper after changing the bundle entry to the native window.
    for target in (app / "Contents/MacOS/HAL Runtime", native, app):
        subprocess.run(["codesign", "--force", "--sign", "-", str(target)], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    print(app)


if __name__ == "__main__":
    main()
