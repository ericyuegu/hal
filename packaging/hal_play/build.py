"""Bundle the match worker, compile the native window, sign the assembled app."""

import argparse
import hashlib
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from hal.play.build_info import verify_mlx_layout
from hal.play.catalog import write_catalog
from hal.play.slippi import LEGACY_LOCAL_SHA256
from hal.play.slippi import LOCAL_SHA256
from hal.play.slippi import resolve_slippi


def disk_image(app: Path) -> None:
    image = app.with_suffix(".dmg")
    with TemporaryDirectory(dir=app.parent) as stage:
        folder = Path(stage)
        subprocess.run(["ditto", app, folder / app.name], check=True)
        (folder / "Applications").symlink_to("/Applications")
        subprocess.run(
            [
                "hdiutil",
                "create",
                "-volname",
                "HAL",
                "-fs",
                "HFS+",
                "-srcfolder",
                folder,
                "-format",
                "UDZO",
                "-imagekey",
                "zlib-level=9",
                image,
            ],
            check=True,
        )
    subprocess.run(["hdiutil", "verify", image], check=True)
    with image.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    image.with_suffix(".dmg.sha256").write_text(f"{digest}  {image.name}\n")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    assets = parser.parse_args().assets.resolve(strict=True)
    slippi = assets / "Slippi Local.app"
    with resolve_slippi(slippi).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() not in (LOCAL_SHA256, LEGACY_LOCAL_SHA256):
            raise ValueError("Unexpected Slippi Local executable")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", slippi], check=True)
    write_catalog(root / "hal/play")
    subprocess.run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", str(root / "packaging/hal_play/HAL_Play.spec")],
        cwd=root,
        check=True,
    )
    app = root / "dist/HAL.app"
    verify_mlx_layout(app)
    subprocess.run(["ditto", slippi, app / "Contents/Helpers" / slippi.name], check=True)
    for item in ("Notices.txt", "Slippi Local source.tar.gz"):
        shutil.copyfile(assets / item, app / "Contents/Resources" / item)
    shutil.copyfile(Path(__file__).with_name("Practice.txt"), app / "Contents/Resources/Practice.txt")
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
    with TemporaryDirectory() as temp:
        subprocess.run([native, "--self-check", Path(temp) / "report.json"], check=True, timeout=90)
    disk_image(app)
    print(app.with_suffix(".dmg"))


if __name__ == "__main__":
    main()
