"""Download and verify the latest published O65 manifest and actor."""

import argparse
from pathlib import Path

from hal.play.checkpoint import download_latest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(download_latest(args.destination))


if __name__ == "__main__":
    main()
