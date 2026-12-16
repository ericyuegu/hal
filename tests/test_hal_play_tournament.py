import json
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pytest
from peppi_py.game import End
from peppi_py.game import EndMethod
from peppi_py.game import Game
from peppi_py.game import PlayerEnd
from peppi_py.game import Port

from hal.play.tournament import GameResult
from hal.play.tournament import record_game
from hal.play.tournament import score_game


def replay(method: EndMethod) -> Game:
    game = Mock(spec=Game)
    game.start.stage = 2
    game.start.players = (Mock(port=Port.P1), Mock(port=Port.P2))
    game.end = End(method, players=(PlayerEnd(Port.P2, 1), PlayerEnd(Port.P1, 0)))
    game.frames.ports = (Mock(), Mock())
    for port, stock in zip(game.frames.ports, [2, 0], strict=True):
        port.leader.post.stock = pa.array([4, stock])
    return game


@pytest.mark.parametrize("method", [EndMethod.GAME, EndMethod.RESOLVED, EndMethod.TIME])
def test_score_uses_final_stocks_and_port_placements(method: EndMethod) -> None:
    game = replay(method)
    assert score_game(game) == GameResult("FOUNTAIN_OF_DREAMS", 1, 2, 0)
    assert game.end and game.frames
    game.frames.ports[1].leader.post.stock = pa.array([4, 2])
    game.end.players = (PlayerEnd(Port.P1, 1), PlayerEnd(Port.P2, 0))
    assert score_game(game) == GameResult("FOUNTAIN_OF_DREAMS", 2, 2, 2)


def test_ignore_incomplete_quit_and_tied_results() -> None:
    game = replay(EndMethod.NO_CONTEST)
    assert score_game(game) is None
    assert game.end
    game.end.method = EndMethod.GAME
    game.end.lras_initiator = Port.P1
    assert score_game(game) is None
    game.end = End(EndMethod.TIME, players=(PlayerEnd(Port.P1, 0), PlayerEnd(Port.P2, 0)))
    assert score_game(game) is None
    game.end = None
    assert score_game(game) is None


def test_set_does_not_reuse_previous_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old = tmp_path / "first.slp"
    old.touch()
    new = tmp_path / "second.slp"
    new.touch()
    read = Mock(side_effect=[OSError("incomplete"), replay(EndMethod.NO_CONTEST)])
    monkeypatch.setattr("peppi_py.read_slippi", read)
    record_game(tmp_path, {old}, tmp_path, 2, lambda: False)
    assert read.call_count == 2
    read.assert_called_with(str(new))
    path = tmp_path / "result.json"
    assert json.loads(path.read_text()) == {"version": 1, "game": 2, "status": "quit", "result": None}
    record_game(tmp_path, set(), tmp_path, 3, lambda: False)
    assert json.loads(path.read_text())["status"] == "unverified"
    record_game(tmp_path, {old}, tmp_path, 4, lambda: True)
    assert json.loads(path.read_text())["game"] == 3
