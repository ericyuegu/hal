"""Run a local O65 match using the desktop match runner."""

import argparse
import signal
import threading
from pathlib import Path

from hal.play.checkpoint import checkpoint_kind
from hal.play.runner import run_match
from hal.play.settings import CHARACTERS
from hal.play.settings import STAGES
from hal.play.settings import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--slippi", type=Path, required=True)
    parser.add_argument("--iso", type=Path, required=True)
    parser.add_argument("--mode", choices=("play", "watch"), default="play")
    parser.add_argument("--character", choices=CHARACTERS, default="FOX")
    parser.add_argument("--player1-character", choices=CHARACTERS)
    parser.add_argument("--sd-stocks", type=int, choices=range(5), default=0)
    parser.add_argument("--player1-sd-stocks", type=int, choices=range(5), default=0)
    parser.add_argument("--stage", choices=STAGES, default="BATTLEFIELD")
    parser.add_argument("--output", type=Path, default=Path("runs/hal-play"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--lambda-value", type=float, default=1.0)
    parser.add_argument("--player1-identity", default="masked")
    parser.add_argument("--player2-identity", default="masked")
    parser.add_argument("--o59-timing", choices=("4/2", "6/3"), default="6/3")
    parser.add_argument("--max-frames", type=int, default=60 * 60 * 12)
    parser.add_argument("--u", type=float, default=0.95)
    parser.add_argument("--control-file", type=Path)
    args = parser.parse_args()
    canceled = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda _sig, _frame: canceled.set())
    settings = Settings(
        str(args.slippi),
        str(args.iso),
        args.mode,
        args.character,
        args.stage,
        model=checkpoint_kind(args.manifest),
        lambda_value=args.lambda_value,
        percentile=args.u,
        player1_character=args.player1_character or args.character,
        player1_sd_stocks=args.player1_sd_stocks,
        player2_sd_stocks=args.sd_stocks,
        o59_timing=args.o59_timing,
        player1_identity=args.player1_identity,
        player2_identity=args.player2_identity,
    )
    print(
        run_match(
            settings,
            args.manifest,
            args.output,
            canceled.is_set,
            lambda _pid: None,
            seed=args.seed,
            backend=args.backend,
            max_frames=args.max_frames,
            control_path=args.control_file,
        )
    )


if __name__ == "__main__":
    main()
