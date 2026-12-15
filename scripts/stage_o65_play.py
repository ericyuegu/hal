"""Verify the downloaded pair before copying it into the app's build inputs."""

import argparse
import shutil
from pathlib import Path

from hal.eval.self_play_checkpoint import evaluation_actor_path
from hal.play.checkpoint import verified_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    checkpoint = verified_checkpoint(args.manifest)
    args.destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(evaluation_actor_path(args.manifest, desktop_actor=True), args.destination)
    shutil.copy2(args.manifest, args.destination)
    print(f"Verified O65 update {checkpoint.provenance['update']}, actor {checkpoint.checkpoint_sha256}")


if __name__ == "__main__":
    main()
