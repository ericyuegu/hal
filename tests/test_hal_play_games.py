import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import Mock

import melee
import pytest

import hal.play.games as games
import hal.play.runner as play_runner
from hal.controller import NEUTRAL_CONTROLLER_ACTION
from hal.play.runner import match_setup
from hal.play.settings import Settings
from hal.play.settings import load_settings
from hal.play.settings import save_settings
from hal.sim.session import Matchup
from hal.sim.session import PlayerSetup
from hal.sim.session import Session


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6, 7])
def test_settings_migrate_both_characters(tmp_path: Path, version: int) -> None:
    raw = asdict(Settings(character="FALCO", player1_character="MARTH"))
    if version < 7:
        raw.pop("u3584_replan")
    if version < 6:
        raw.pop("uncapped")
    if version < 5:
        raw.pop("player1_identity")
        raw.pop("player2_identity")
    if version < 4:
        raw.pop("o59_timing")
    if version < 3:
        raw.pop("player1_character")
        raw.pop("player1_sd_stocks")
        raw.pop("player2_sd_stocks")
    if version == 1:
        for field in ("model", "lambda_value", "percentile"):
            raw.pop(field)
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"version": version, **raw}))
    settings = load_settings(path)
    assert settings.character == "FALCO"
    assert settings.player1_character == ("MARTH" if version >= 3 else "FALCO")
    save_settings(path, settings)
    assert load_settings(path) == settings
    assert json.loads(path.read_text())["version"] == 7


def test_watch_characters_are_independent() -> None:
    matchup, ports = match_setup(Settings(mode="watch", player1_character="MARTH", character="FALCO"))
    assert ports == (1, 2)
    assert [p.character for p in matchup.players] == [melee.Character.MARTH, melee.Character.FALCO]
    with pytest.raises(ValueError):
        Settings(player1_character="UNKNOWN")


def request(path: Path, revision: int = 1) -> None:
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "revision": revision,
                "character": "FALCO",
                "player1_character": "MARTH",
                "stage": "DREAMLAND",
                "player1_sd_stocks": 0,
                "player2_sd_stocks": 0,
            }
        )
    )


def test_next_game_validates_selection_and_revision(tmp_path: Path) -> None:
    path = tmp_path / "request.json"
    assert games.next_game(path, Settings(), 1) is None
    request(path)
    selected = games.next_game(path, Settings(), 1)
    assert selected == Settings(character="FALCO", player1_character="MARTH", stage="DREAMLAND")
    assert games.next_game(path, Settings(), 2) is None
    with pytest.raises(ValueError):
        games.next_game(path, Settings(), 3)
    raw = json.loads(path.read_text())
    raw["character"] = "INVALID"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        games.next_game(path, Settings(), 1)
    path.write_text("{")
    with pytest.raises(ValueError):
        games.next_game(path, Settings(), 1)


@pytest.mark.parametrize("mode,ports", [("play", (2,)), ("watch", (1, 2))])
def test_waiting_releases_bot_inputs_without_closing_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, ports: tuple[int, ...]
) -> None:
    path = tmp_path / "request.json"
    session = MagicMock()
    session.step.side_effect = lambda _inputs: request(path)
    monkeypatch.setattr(games.time, "sleep", lambda _seconds: None)
    selected = games.wait_for_next_game(session, Settings(mode=mode), path, 1, lambda: False)
    assert selected is not None and selected.character == "FALCO"
    session.step.assert_called_once_with({port: NEUTRAL_CONTROLLER_ACTION for port in ports})
    session.__exit__.assert_not_called()
    assert games.wait_for_next_game(session, Settings(), path, 1, lambda: True) is None


def test_games_reuse_session_and_start_fresh_policy_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    create = Mock(return_value=session)
    run = Mock()
    changed = Settings(mode="watch", character="FALCO", player1_character="MARTH", stage="DREAMLAND")
    wait = Mock(side_effect=[changed, None])
    monkeypatch.setattr(games, "create_session", create)
    monkeypatch.setattr(games, "run_match", run)
    monkeypatch.setattr(games, "wait_for_next_game", wait)
    games.run_games(
        Settings(mode="watch"), tmp_path / "actor.json", tmp_path, lambda: False, lambda _pid: None, seed=7
    )
    create.assert_called_once()
    assert run.call_count == 2
    first, second = run.call_args_list
    assert first.kwargs["session"] is second.kwargs["session"] is session
    assert not first.kwargs["resume"] and second.kwargs["resume"]
    assert first.kwargs["seed"] == 7 and second.kwargs["seed"] == 8
    assert second.args[0] == changed
    assert second.args[2] == tmp_path / "games/0002"
    session.__exit__.assert_called_once()
    assert json.loads((tmp_path / "session-state.json").read_text()) == {"version": 1, "state": "waiting", "game": 2}


def test_resume_resets_menu_helpers_without_launching_dolphin(monkeypatch: pytest.MonkeyPatch) -> None:
    session = Session("unused.iso", dolphin_path="unused")
    session._console = Mock()
    session._matchup, _ = match_setup(Settings(mode="watch"))
    session._controllers = {1: Mock(), 2: Mock()}
    session._menu_helpers = {1: Mock(), 2: Mock()}
    session._stage_select_steps = 99
    navigate = Mock(return_value={"id": -123})
    monkeypatch.setattr(session, "_navigate_to_live", navigate)
    matchup, _ = match_setup(Settings(mode="watch", character="FALCO", player1_character="MARTH", stage="DREAMLAND"))
    assert session.resume_match(matchup) == {"id": -123}
    assert session._matchup == matchup and session._stage_select_steps == 0
    session._console.run.assert_not_called()
    for port in (1, 2):
        session._controllers[port].release_all.assert_called_once()
        assert isinstance(session._menu_helpers[port], melee.MenuHelper)
    incompatible = Matchup(
        melee.Stage.BATTLEFIELD,
        (
            PlayerSetup(1, melee.Character.FOX, controller_type=melee.ControllerType.GCN_ADAPTER),
            PlayerSetup(2, melee.Character.FOX),
        ),
    )
    with pytest.raises(ValueError):
        session.resume_match(incompatible)


def test_handicap_releases_each_bot_after_its_stock_target() -> None:
    from hal.play.handicap import StockHandicap

    handicap = StockHandicap((1, 2), (3, 2))
    actions = handicap.inputs((4, 4), (False, True))
    assert actions is not None
    assert actions[1].main_x == -1 and actions[1].main_y == 0
    assert actions[2].main_x == 1 and actions[2].main_y == -1
    actions = handicap.inputs((3, 3), (False, False))
    assert actions is not None and actions[1] == NEUTRAL_CONTROLLER_ACTION
    assert handicap.inputs((3, 2), (True, False)) is None
    assert StockHandicap((2,), (0,)).inputs((0,), (True,)) is None


@pytest.mark.parametrize("value", [-1, 5, 1.5, True])
def test_handicap_rejects_invalid_saved_counts(value: int) -> None:
    with pytest.raises(ValueError):
        Settings(player2_sd_stocks=value)


def test_uncapped_cpu_match(tmp_path: Path) -> None:
    settings = Settings(mode="cpu", model="o59", o59_timing="3/3", uncapped=True, player1_character="MARTH")
    path = tmp_path / "settings.json"
    save_settings(path, settings)
    assert load_settings(path) == settings
    matchup, ports = match_setup(settings)
    assert ports == (2,)
    assert matchup.players[0].cpu_level == 9
    assert matchup.players[0].character == melee.Character.MARTH
    assert not matchup.players[0].uses_adapter
    with pytest.raises(ValueError, match="boolean"):
        Settings(uncapped=1)


@pytest.mark.parametrize("model", ["o65", "u3584"])
def test_stopping_during_a_frame_records_completed_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    import hal.play.runner as runner
    from hal.sim.session import SessionCanceled

    iso = tmp_path / "test.iso"
    iso.touch()
    checkpoint = Mock(checkpoint_sha256="actor", policy_sha256="policy", provenance={"update": 1})
    checkpoint.model.decoder_precision = "fp32"
    monkeypatch.setattr(runner, "checkpoint_kind", lambda _: model)
    monkeypatch.setattr(runner, "verified_checkpoint", lambda _: checkpoint)
    monkeypatch.setattr(runner, "resolve_identity", lambda *_: 0)
    local = Mock(return_value=Mock(conditioning=runner.Conditioning()))
    monkeypatch.setattr(runner, "O59Policy" if model == "u3584" else "LocalPolicy", local)
    monkeypatch.setattr(runner, "source_revision", lambda: "test")
    session = Mock()
    post = {"character": 1, "stock": 4, "airborne": False}
    frame = {"stage": melee.Stage.DREAMLAND.value, "ports": {port: {"leader": {"post": post}} for port in (1, 2)}}
    session.start_match.return_value = frame
    session.step.side_effect = [(frame, True), SessionCanceled("stop")]
    result = runner.run_match(
        Settings(iso=str(iso), mode="play", model=model, player2_sd_stocks=1, u3584_replan=3),
        tmp_path / "manifest.json",
        tmp_path,
        lambda: session.step.call_count == 2,
        lambda _: None,
        seed=1,
        session=session,
    )
    assert result.frames == 1
    values = runner.Conditioning(0.1, 0.5) if model == "u3584" else runner.Conditioning()
    local.return_value.set_conditioning.assert_called_once_with(values)
    assert local.call_args.kwargs["delay"] == (18 if model == "u3584" else 8)
    for file in ("run.json", "metrics.json"):
        recorded = json.loads((tmp_path / file).read_text())
        assert recorded["settings"]["percentile"] == values.percentile
        assert recorded["settings"]["lambda_value"] == values.lambda_value
        assert recorded["settings"]["stage"] == "DREAMLAND"
        assert recorded["settings"]["character"] == melee.Character(1).name
        assert recorded["replan"] == (3 if model == "u3584" else 4)
        assert recorded["conditioned_replan"] == 4
    assert json.loads((tmp_path / "metrics.json").read_text())["frames"] == 1


@pytest.mark.parametrize("mode", ["play", "cpu", "watch"])
def test_practice_leaves_start_and_stage_to_player(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    monkeypatch.setattr(play_runner, "resolve_slippi", lambda path: path)
    monkeypatch.setattr(play_runner, "local_dolphin_version", lambda _: None)
    settings = Settings(mode=mode, iso=str(tmp_path), character="FALCO")
    session = play_runner.create_session(settings, tmp_path, lambda: False, lambda _: None)
    assert session.wait_for_player_start == (mode == "play")
    if mode != "play":
        return
    session._matchup, _ = match_setup(settings)
    helper = Mock(stage_selected=False)
    session._menu_helpers = {2: helper}
    controller = Mock(port=2)
    controller.prev.button = {melee.Button.BUTTON_B: False}
    session._controllers = {2: controller}
    state = melee.GameState()
    state.players = {port: melee.PlayerState() for port in (1, 2)}
    state.ready_to_start = 0
    state.players[2].character = melee.Character.FALCO
    state.players[2].coin_down = True
    for _ in range(2):
        state.menu_state = melee.Menu.CHARACTER_SELECT
        session._menu_helpers[2] = melee.MenuHelper()
        for frame in range(4):
            state.frame = frame
            session._drive_menus(state)
        controller.press_button.assert_not_called()
        session._menu_helpers[2] = helper
        session._drive_menus(state)
        selection = helper.menu_helper_simple.call_args.kwargs
        assert selection["character_selected"] == melee.Character.FALCO
        assert selection["autostart"] is False
        state.menu_state = melee.Menu.STAGE_SELECT
        session._drive_menus(state)
        assert helper.menu_helper_simple.call_args.kwargs["autostart"] is False
        session._menu_helpers[2] = melee.MenuHelper()
        state.players[2].cursor.x = 1.0
        state.players[2].cursor.y = -9.0
        for frame in range(180):
            state.frame = frame
            session._drive_menus(state)
        controller.press_button.assert_not_called()
        controller.tilt_analog.assert_not_called()


def test_change_locked_practice_character(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(play_runner, "resolve_slippi", lambda path: path)
    monkeypatch.setattr(play_runner, "local_dolphin_version", lambda _: None)
    settings = Settings(iso=str(tmp_path), character="FOX")
    session = play_runner.create_session(settings, tmp_path, lambda: False, lambda _: None)
    session._matchup, _ = match_setup(settings)
    human = session._matchup.players[0]
    helper = Mock()
    session._menu_helpers = {2: helper}
    session._controllers = {2: Mock(port=2)}
    state = melee.GameState()
    state.players = {2: melee.PlayerState()}
    state.players[2].character = melee.Character.FOX
    state.players[2].coin_down = True
    choice = tmp_path / "character.json"
    for menu, requested, expected in (
        (melee.Menu.CHARACTER_SELECT, "MARTH", melee.Character.MARTH),
        (melee.Menu.STAGE_SELECT, "FOX", melee.Character.MARTH),
        (melee.Menu.CHARACTER_SELECT, "FOX", melee.Character.FOX),
    ):
        state.menu_state = menu
        choice.write_text(json.dumps({"version": 1, "character": requested}))
        session._drive_menus(state)
        selection = helper.menu_helper_simple.call_args.kwargs
        assert selection["character_selected"] == expected
        assert selection["autostart"] is False
        assert session._matchup.players[0] == human
        state.players[2].character = expected
        session._validate_live_characters(state)
    choice.write_text('{"version":1,"character":"INVALID"}')
    with pytest.raises(ValueError, match="invalid practice character"):
        session._drive_menus(state)
