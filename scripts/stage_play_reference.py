"""Validate the pretrained inputs, export a standalone actor for HAL Play."""

import argparse
from pathlib import Path

from hal.play.reference import export_reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(export_reference(args.checkpoint, args.statistics, args.destination))


if __name__ == "__main__":
    main()
