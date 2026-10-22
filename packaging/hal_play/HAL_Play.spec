import json
import subprocess
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).parents[1]
checkpoint = root / "hal/play/checkpoint"
if len(list(checkpoint.glob("update-*.json"))) != 1:
    raise ValueError("stage a verified checkpoint pair in hal/play/checkpoint")

metadata = root / "build/hal-play/build-info.json"
metadata.parent.mkdir(parents=True, exist_ok=True)
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
metadata.write_text(json.dumps({"format": "hal.play.build.v1", "source_revision": revision}))

a = Analysis(
    [str(root / "packaging/hal_play/entry.py")],
    pathex=[str(root)],
    datas=[(str(checkpoint), "hal/play/checkpoint"), (str(metadata), "hal/play"), *collect_data_files("melee")],
    hiddenimports=["hal.play.runner", "hal.play.checkpoint", "PIL._tkinter_finder"],
    excludes=["modal", "wandb", "streaming", "transformers", "torchvision", "matplotlib", "IPython", "pytest", "cairosvg"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="HAL Play",
    debug=False, strip=False, upx=False, console=False,
    target_arch="arm64",
)
collection = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="HAL Play")
app = BUNDLE(
    collection, name="HAL Play.app", bundle_identifier="com.ericyuegu.hal-play",
    info_plist={"CFBundleShortVersionString": "1.0.0", "LSMinimumSystemVersion": "14.0", "NSHighResolutionCapable": True},
)
