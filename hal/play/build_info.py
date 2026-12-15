"""Read the source revision recorded while packaging the app."""

import json
import re
import subprocess
import sys
from pathlib import Path


def source_revision() -> str:
    if getattr(sys, "frozen", False):
        data = json.loads((Path(__file__).parent / "build-info.json").read_text())
        if (
            not isinstance(data, dict)
            or set(data) != {"format", "source_revision"}
            or data["format"] != "hal.play.build.v1"
        ):
            raise ValueError("unsupported HAL Play build metadata")
        revision = data["source_revision"]
    else:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parents[2], text=True
        ).strip()
    if not isinstance(revision, str) or re.fullmatch("[0-9a-f]{40}", revision) is None:
        raise ValueError("invalid HAL Play source revision")
    return revision
