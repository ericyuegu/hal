"""Keep Dolphin connected while the desktop selects another game."""

import json
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

from hal.controller import NEUTRAL_CONTROLLER_ACTION
from hal.play.runner import PreparedSession
from hal.play.runner import create_session
from hal.play.runner import run_match
from hal.play.settings import Settings
from hal.play.tournament import record_game
from hal.sim.session import Session


def next_game(path: Path, settings: Settings, revision: int) -> Settings | None:
    if not path.exists():
        return None
    raw = json.loads(path.read_text())
    fields = {
        "version",
        "revision",
        "character",
        "player1_character",
        "stage",
        "player1_sd_stocks",
        "player2_sd_stocks",
    }
    if not isinstance(raw, dict):
        raise ValueError("invalid next-game request fields")
    expected = fields | {"player1_identity", "player2_identity"} if raw.get("version") == 2 else fields
    if set(raw) != expected:
        raise ValueError("invalid next-game request fields")
    if type(raw["version"]) is not int or raw["version"] not in (1, 2) or type(raw["revision"]) is not int:
        raise ValueError("invalid next-game request version or revision")
    if raw["revision"] == revision - 1:
        return None
    if raw["revision"] != revision:
        raise ValueError("next-game request revision is out of sequence")
    return replace(
        settings,
        character=raw["character"],
        player1_character=raw["player1_character"],
        stage=raw["stage"],
        player1_sd_stocks=raw["player1_sd_stocks"],
        player2_sd_stocks=raw["player2_sd_stocks"],
        player1_identity=raw.get("player1_identity", settings.player1_identity),
        player2_identity=raw.get("player2_identity", settings.player2_identity),
    )


def wait_for_next_game(
    session: Session,
    settings: Settings,
    path: Path,
    revision: int,
    canceled: Callable[[], bool],
) -> Settings | None:
    ports = (2,) if settings.mode != "watch" else (1, 2)
    while not canceled():
        selection = next_game(path, settings, revision)
        if selection is not None:
            return selection
        started = time.monotonic()
        session.step({port: NEUTRAL_CONTROLLER_ACTION for port in ports})
        time.sleep(max(0, 1 / 60 - (time.monotonic() - started)))
    return None


def write_game_state(output: Path, state: str, game: int) -> None:
    temporary = output / "session-state.partial"
    temporary.write_text(json.dumps({"version": 1, "state": state, "game": game}))
    temporary.replace(output / "session-state.json")


def run_games(
    settings: Settings,
    manifest: Path,
    output: Path,
    canceled: Callable[[], bool],
    on_dolphin_started: Callable[[int], None],
    *,
    seed: int,
    tournament: bool = False,
) -> None:
    replays = output / "replays"
    with ExitStack() as cleanup:
        session = cleanup.enter_context(create_session(settings, output, canceled, on_dolphin_started))
        prepared = None
        if settings.model in ("o59", "u3584"):
            prepared = PreparedSession(manifest)
            cleanup.callback(prepared.close)
        game = 1
        while not canceled():
            write_game_state(output, "playing", game)
            directory = output if game == 1 else output / "games" / f"{game:04d}"
            previous = set(replays.rglob("*.slp")) if tournament else set()
            run_match(
                settings,
                manifest,
                directory,
                canceled,
                on_dolphin_started,
                seed=(seed + game - 1) % (2**32),
                control_path=output / "conditioning.json",
                session=session,
                resume=game > 1,
                prepared_session=prepared,
            )
            if canceled():
                return
            if tournament:
                record_game(replays, previous, directory, game, canceled)
                if canceled():
                    return
            write_game_state(output, "waiting", game)
            selection = wait_for_next_game(session, settings, output / "next-game.json", game, canceled)
            if selection is None:
                return
            settings = selection
            game += 1
