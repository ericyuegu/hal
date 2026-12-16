import json
import mlx.core as mx
import subprocess
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).parents[1]
checkpoint = root / "hal/play/checkpoint"
if not (root / "hal/play/reference/reference.json").is_file() or not (root / "hal/play/models.json").is_file():
    raise ValueError("stage pi_ref and generate the native model catalog")
if len(list(checkpoint.glob("update-*.json"))) != 1:
    raise ValueError("stage a verified checkpoint pair in hal/play/checkpoint")

metadata = root / "build/hal-play/build-info.json"
metadata.parent.mkdir(parents=True, exist_ok=True)
revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
metadata.write_text(json.dumps({"format": "hal.play.build.v1", "source_revision": revision}))

a = Analysis(
    [str(root / "packaging/hal_play/entry.py")],
    pathex=[str(root)],
    binaries=[(str(Path(mx.__file__).parent / "lib/libmlx.dylib"), "mlx/lib")],
    datas=[(str(root / "hal/play/u3584/actor.pt"), "hal/play/u3584"),
           (str(Path(mx.__file__).parent / "lib/mlx.metallib"), "."), (str(checkpoint), "hal/play/checkpoint"), (str(root / "hal/play/o59"), "hal/play/o59"), (str(root / "hal/play/reference"), "hal/play/reference"),
           (str(root / "hal/play/models.json"), "hal/play"), (str(metadata), "hal/play"), *collect_data_files("melee")],
    hiddenimports=["mlx._reprlib_fix", "mlx.__array_api_info", "hal.play.runner", "hal.play.games", "hal.play.checkpoint"],
    excludes=["modal", "wandb", "streaming", "transformers", "torchvision", "matplotlib", "IPython", "pytest", "cairosvg", "tkinter", "_tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="HAL Runtime",
    debug=False, strip=False, upx=False, console=False,
    target_arch="arm64",
)
# MLX 0.32.5 looks beside the loaded dylib. PyInstaller 6.16 can load either copy.
shader_link = [("mlx/lib/mlx.metallib", "../../mlx.metallib", "SYMLINK")]
collection = COLLECT(exe, a.binaries, a.datas, shader_link, strip=False, upx=False, name="HAL Runtime")
app = BUNDLE(
    collection, name="HAL.app", bundle_identifier="com.ericyuegu.hal-play-120",
    info_plist={"CFBundleShortVersionString": "1.6.0", "CFBundleVersion": "160", "LSMinimumSystemVersion": "14.0", "NSHighResolutionCapable": True},
)
