"""Score a local game after Dolphin finishes its Slippi replay."""

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import peppi_py
from peppi_py.game import EndMethod
from peppi_py.game import Game

from hal.data.slippi import slp_stage_to_libmelee


@dataclass(frozen=True, slots=True)
class GameResult:
    stage: str
    winner: int
    human: int
    bot: int


def score_game(game: Game) -> GameResult | None:
    end = game.end
    # Slippi also reports placements on L+R+A+Start.
    if end is None or end.method not in (EndMethod.GAME, EndMethod.TIME, EndMethod.RESOLVED):
        return None
    if end.lras_initiator is not None or end.players is None or len(end.players) != 2:
        return None
    placements = {int(player.port): player.placement for player in end.players}
    if placements not in ({0: 0, 1: 1}, {0: 1, 1: 0}):
        return None
    frames = game.frames
    if frames is None or len(frames.ports) != 2 or [int(p.port) for p in game.start.players] != [0, 1]:
        return None
    stocks = []
    for port in frames.ports:
        counts = port.leader.post.stock
        if not len(counts) or not counts[-1].is_valid:
            return None
        stocks.append(int(counts[-1]))
    stage = slp_stage_to_libmelee(game.start.stage).name
    return GameResult(stage, 1 if placements[0] == 0 else 2, stocks[0], stocks[1])


def record_game(replays: Path, previous: set[Path], directory: Path, game: int, canceled: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 2
    result = None
    status = "unverified"
    while not canceled():
        paths = set(replays.rglob("*.slp")) - previous
        if len(paths) > 1:
            break
        if paths:
            try:
                replay = peppi_py.read_slippi(str(paths.pop()))
                if replay.end is not None:
                    result = score_game(replay)
                    if result is not None:
                        status = "completed"
                    elif replay.end.method == EndMethod.NO_CONTEST:
                        status = "quit"
                    break
            except (OSError, RuntimeError, ValueError) as error:
                # Slippi can still be writing the final event after returning to menus.
                if time.monotonic() >= deadline:
                    print(f"Cannot verify game {game}: {error}", flush=True)
                    break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    if canceled():
        return
    payload = {"version": 1, "game": game, "status": status, "result": asdict(result) if result else None}
    temporary = directory / "result.partial"
    temporary.write_text(json.dumps(payload))
    temporary.replace(directory / "result.json")
