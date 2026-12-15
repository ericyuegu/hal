"""Wire-format and bit-exact round-trip tests for the hal/sim stack.

Two integration tests, both launching a real Dolphin:

* ``test_controller_wire_format_faithful`` — replays MDS controller bytes for
  the first 5 (pre-input) frames of a dev-set .slp and asserts the captured
  gamestate matches ``Trajectory.from_slp``. Plumbing check on the input path;
  bypasses input-driven physics so it does not depend on era-matched physics.

* ``test_fresh_recording_roundtrip_bit_exact`` — records a fresh .slp through
  the current Slippi build, extracts MDS columns, replays them, and asserts
  bit-exact diff for 200 frames. This is the H1 property: same-build records
  and replays round-trip exactly through libmelee → Dolphin → gamestate.

Era-mismatch gameplay-reproduction limits on the 2020 dev replays are
documented in memory ``project_roundtrip_limits``.
"""

import multiprocessing as mp
import os

# libmelee's slippstream client spawns a child via mp.Process; on Python 3.14
# the default start method is "forkserver" which re-imports the worker script
# and is flaky alongside torch / streaming imports. Match notebooks and
# hal/data: force plain fork.
if mp.get_start_method(allow_none=True) != "fork":
    mp.set_start_method("fork", force=True)

from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Never

import melee
import numpy as np
import peppi_py
import pytest
from streaming import StreamingDataset

from hal.controller import NEUTRAL_CONTROLLER_ACTION
from hal.controller import ControllerAction
from hal.data.extract import extract_replay
from hal.data.index import ReplayIndexEntry
from hal.data.index import read_jsonl
from hal.data.index import resolve_replay_path
from hal.data.schema import check_schema_version
from hal.data.slippi import CHARACTERS_BY_NAME
from hal.data.streaming_compat import patch_streaming
from hal.paths import DEV_MDS_DIR as _DEV_MDS_DIR
from hal.paths import EMULATOR_PATH
from hal.paths import ISO_PATH as _ISO_PATH
from hal.sim.diff import diff
from hal.sim.inputs import ControllerInputs
from hal.sim.inputs import canonical_pre_to_action
from hal.sim.inputs import controller_action_readback
from hal.sim.loop import drive
from hal.sim.process_vec import drive_process_vec
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import PolicyRuntimeSpec
from hal.sim.rollout import Slot
from hal.sim.rollout import VecMatch
from hal.sim.session import Matchup
from hal.sim.session import PlayerSetup
from hal.sim.session import ReplayMatchup
from hal.sim.session import Session
from hal.sim.sources import ControllerSource
from hal.sim.sources import InternalControllerSource
from hal.sim.sources import MDSControllerSource
from hal.sim.sources import ScriptedControllerSource
from hal.sim.sources import demo_sequence
from hal.sim.trajectory import Trajectory
from hal.wire import ACTION_DIM
from hal.wire import GAME_START_FRAME
from hal.wire import TRIGGER_DEADZONE

ISO_PATH = Path(_ISO_PATH)
DOLPHIN_PATH = Path(EMULATOR_PATH)
DEV_MDS_DIR = Path(_DEV_MDS_DIR)

# Fixture filter for bit-exact round-trips. _RNG_STABLE_STAGES are slp-native stage
# ids (matching entry.stage); _EXCLUDED_FIXTURE_CHARACTERS are libmelee Character
# values, matching p.character (now the libmelee Character value) — character names
# go through CHARACTERS_BY_NAME (internal) so they can't drift to the wrong space.
# Excluded characters: Peach (turnips) / G&W (hammer) desync across runs; Sheik is
# not directly character-select-selectable (libmelee from_internal(SHEIK)=255), so
# ReplayMatchup.from_replay can't set it up via menu_helper.
_RNG_STABLE_STAGES = {31, 32, 28, 8}  # BF, FD, Dreamland, Yoshi's Story
_EXCLUDED_FIXTURE_CHARACTERS = {
    CHARACTERS_BY_NAME["PEACH"],
    CHARACTERS_BY_NAME["GAMEANDWATCH"],
    CHARACTERS_BY_NAME["SHEIK"],
}


def _missing_prerequisite(message: str) -> Never:
    if os.environ.get("HAL_REQUIRE_INTEGRATION") == "1":
        pytest.fail(message)
    pytest.skip(message)


def _check_prereqs() -> None:
    if not ISO_PATH.is_file():
        _missing_prerequisite(f"ISO missing at {ISO_PATH}; run `python -m hal.scripts.fetch --name ssbm.ciso`")
    if not DOLPHIN_PATH.is_file():
        _missing_prerequisite(
            f"Dolphin AppRun missing at {DOLPHIN_PATH}; run `python -m hal.scripts.fetch --name dolphin-exiai`"
        )
    if not (DEV_MDS_DIR / "manifest.jsonl").is_file():
        _missing_prerequisite(f"dev MDS missing at {DEV_MDS_DIR}; run `python -m hal.scripts.fetch --name dev-mds`")


def test_missing_integration_fixture_skips_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HAL_REQUIRE_INTEGRATION", raising=False)
    with pytest.raises(pytest.skip.Exception, match="fixture is missing"):
        _missing_prerequisite("fixture is missing")


def test_missing_integration_fixture_fails_when_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HAL_REQUIRE_INTEGRATION", "1")
    with pytest.raises(pytest.fail.Exception, match="fixture is missing"):
        _missing_prerequisite("fixture is missing")


def _pick_safe_entry(manifest: Path) -> ReplayIndexEntry:
    for entry in read_jsonl(manifest):
        if (
            entry.stage in _RNG_STABLE_STAGES
            and not any(p.character in _EXCLUDED_FIXTURE_CHARACTERS for p in entry.players)
            and len(entry.players) == 2
            and entry.annotation is not None
        ):
            return entry
    _missing_prerequisite("no RNG-stable replay in dev MDS")


@pytest.mark.parametrize("schema_version", (0, 4, 5, 6))
def test_roundtrip_rejects_stale_fixture_before_starting_dolphin(tmp_path: Path, schema_version: int) -> None:
    import json

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "path": "fixture.slp",
                "slp_version": [3, 7, 0],
                "stage": 31,
                "players": [
                    {
                        "port": port,
                        "character": character,
                        "costume": 0,
                        "player_type": "HUMAN",
                        "code": None,
                        "name": None,
                    }
                    for port, character in ((1, 1), (2, 22))
                ],
                "frame_count": 123,
                "schema_version": schema_version,
                "annotation": {
                    "replay_uuid": 1,
                    "split": "train",
                    "mds_row_idx": 0,
                    "frame_count_actual": 123,
                    "schema_version": 4,
                },
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="Rebuild the index"):
        _pick_safe_entry(manifest)


@pytest.mark.integration
def test_controller_wire_format_faithful() -> None:
    """MDS controller bytes round-trip bit-exactly through libmelee → Dolphin.

    Frames 0..5 are pre-input (state 322 ENTRY); they exercise the
    libmelee→Dolphin wire path without any input-driven physics. A passing
    diff here proves frame alignment, port mapping, controller pipe, and
    gamestate capture are all correct.
    """
    _check_prereqs()
    entry = _pick_safe_entry(DEV_MDS_DIR / "manifest.jsonl")

    patch_streaming()
    ds = StreamingDataset(
        local=str(DEV_MDS_DIR / entry.annotation.split),
        remote=None,
        shuffle=False,
        batch_size=1,
        allow_unsafe_types=False,
    )
    row = ds[entry.annotation.mds_row_idx]
    check_schema_version(row)
    matchup = ReplayMatchup.from_replay(entry)

    sources: dict[int, ControllerSource] = {}
    for port, prefix in matchup.port_to_mds_prefix.items():
        sources[port] = MDSControllerSource(columns=row, port_prefix=prefix)
    for player in matchup.players:
        sources.setdefault(player.port, InternalControllerSource())

    with Session(iso_path=ISO_PATH, dolphin_path=DOLPHIN_PATH) as s:
        live = drive(s, matchup, sources, max_frames=5)

    truth = Trajectory.from_slp(resolve_replay_path(entry)).take(5)
    report = diff(live, truth, max_frames=5)
    assert report.passed, f"wire-format divergence: {report.summary()}\n" + "\n".join(
        f"  {d}" for d in report.divergences[:5]
    )


@pytest.mark.integration
def test_fresh_recording_roundtrip_bit_exact(tmp_path: Path) -> None:
    """Same-build record→replay is bit-exact across 200 frames and all post-fields.

    Records a fresh .slp with neutral inputs, extracts MDS columns from it,
    replays those bytes through a second Session, and asserts the live
    trajectory diffs bit-exact against ``Trajectory.from_slp(fresh_slp)``.
    Both pipes block so host scheduling cannot move controller inputs.
    """
    _check_prereqs()
    n_frames = 200
    matchup = ReplayMatchup(
        stage=melee.Stage.FINAL_DESTINATION,
        players=(
            PlayerSetup(port=1, character=melee.Character.FOX, costume=0),
            PlayerSetup(port=2, character=melee.Character.FOX, costume=1),
        ),
        port_to_mds_prefix={1: "p1", 2: "p2"},
    )

    record_sources: dict[int, ControllerSource] = {
        1: ScriptedControllerSource(sequence=demo_sequence(n_frames, port="p1")),
        2: ScriptedControllerSource(sequence=demo_sequence(n_frames, port="p2")),
    }
    with Session(
        iso_path=ISO_PATH,
        dolphin_path=DOLPHIN_PATH,
        slippi_port=51449,
        blocking_input=True,
        tmp_home_directory=False,
        replay_dir=str(tmp_path),
    ) as s:
        drive(s, matchup, record_sources, max_frames=n_frames)

    new_slps = sorted(tmp_path.rglob("*.slp"))
    assert new_slps, f"Slippi wrote no .slp under {tmp_path} — check replay_dir handling"
    fresh_slp = new_slps[-1]

    rows = extract_replay(str(fresh_slp))
    assert rows is not None, f"extract_replay returned None for fresh slp {fresh_slp}"

    replay_sources: dict[int, ControllerSource] = {
        1: MDSControllerSource(columns=rows, port_prefix="p1"),
        2: MDSControllerSource(columns=rows, port_prefix="p2"),
    }
    with Session(
        iso_path=ISO_PATH,
        dolphin_path=DOLPHIN_PATH,
        slippi_port=51449,
        blocking_input=True,
        tmp_home_directory=False,
        replay_dir=str(tmp_path),
    ) as s:
        live = drive(s, matchup, replay_sources, max_frames=n_frames)

    truth = Trajectory.from_slp(str(fresh_slp)).take(n_frames)
    report = diff(live, truth, max_frames=n_frames)
    assert report.passed, f"fresh-recording round-trip divergence: {report.summary()}\n" + "\n".join(
        f"  {d}" for d in report.divergences[:5]
    )


# --- analog wire sweep -------------------------------------------------------

_SWEEP_LEAD, _SWEEP_HOLD = 40, 3
# Stick bytes probing the deadzone boundary (gate at 23/80 = 0.2875), mid-range
# and clamp extremes. Triggers sweep the full 0..140 grid.
_SWEEP_STICK_BYTES = (-80, -79, -40, -24, -23, -22, -21, 0, 21, 22, 23, 24, 40, 79, 80)


def _sweep_program() -> tuple[list[ControllerInputs], list[tuple[str, float, int]]]:
    """Build (per-frame inputs, [(channel, fed_value, punch_idx), ...])."""

    def value(**kw: float) -> ControllerAction:
        base = dict(main_x=0.0, main_y=0.0, c_x=0.0, c_y=0.0, trigger_l=0.0, trigger_r=0.0, buttons=0)
        base.update(kw)
        return ControllerAction(**base)  # type: ignore[arg-type]

    punches: list[ControllerInputs] = [value()] * _SWEEP_LEAD
    reads: list[tuple[str, float, int]] = []
    for channel, values in (
        ("trigger_l", [k / 140.0 for k in range(141)]),
        ("trigger_r", [0.0, 43 / 140.0, 1.0]),
        ("main_x", [b / 80.0 for b in _SWEEP_STICK_BYTES]),
        ("c_x", [-1.0, -0.5, 0.5, 1.0]),
    ):
        for v in values:
            punches.extend([value(**{channel: v})] * _SWEEP_HOLD)
            reads.append((channel, v, len(punches) - 1))
    punches.extend([value()] * 10)
    return punches, reads


# --- instant-restart (Gecko "Instant Match") correctness ---------------------


@pytest.mark.integration
def test_instant_restart_enabled_match_is_bit_exact(tmp_path: Path) -> None:
    """Enabling the instant-restart Gecko code does not perturb a match's recording.

    Same as ``test_fresh_recording_roundtrip_bit_exact`` but with
    ``instant_match_restart=True`` on Battlefield (an RNG-stable stage). The Gecko
    code only fires on match *end*, so the first 200 in-match frames must still
    record→replay bit-exact — proving the code's mere presence is inert mid-match."""
    _check_prereqs()
    n_frames = 200
    matchup = ReplayMatchup(
        stage=melee.Stage.BATTLEFIELD,
        players=(
            PlayerSetup(port=1, character=melee.Character.FOX, costume=0),
            PlayerSetup(port=2, character=melee.Character.FOX, costume=1),
        ),
        port_to_mds_prefix={1: "p1", 2: "p2"},
    )
    record_sources: dict[int, ControllerSource] = {
        1: ScriptedControllerSource(sequence=demo_sequence(n_frames, port="p1")),
        2: ScriptedControllerSource(sequence=demo_sequence(n_frames, port="p2")),
    }
    with Session(
        iso_path=ISO_PATH,
        dolphin_path=DOLPHIN_PATH,
        slippi_port=51449,
        tmp_home_directory=False,
        replay_dir=str(tmp_path),
        instant_match_restart=True,
        blocking_input=True,
    ) as s:
        drive(s, matchup, record_sources, max_frames=n_frames)

    new_slps = sorted(tmp_path.rglob("*.slp"))
    assert new_slps, f"Slippi wrote no .slp under {tmp_path}"
    fresh_slp = new_slps[-1]
    rows = extract_replay(str(fresh_slp))
    assert rows is not None, f"extract_replay returned None for fresh slp {fresh_slp}"

    replay_sources: dict[int, ControllerSource] = {
        1: MDSControllerSource(columns=rows, port_prefix="p1"),
        2: MDSControllerSource(columns=rows, port_prefix="p2"),
    }
    with Session(
        iso_path=ISO_PATH,
        dolphin_path=DOLPHIN_PATH,
        slippi_port=51449,
        tmp_home_directory=False,
        replay_dir=str(tmp_path),
        instant_match_restart=True,
        blocking_input=True,
    ) as s:
        live = drive(s, matchup, replay_sources, max_frames=n_frames)

    truth = Trajectory.from_slp(str(fresh_slp)).take(n_frames)
    report = diff(live, truth, max_frames=n_frames)
    assert report.passed, f"instant-restart match-1 round-trip divergence: {report.summary()}\n" + "\n".join(
        f"  {d}" for d in report.divergences[:5]
    )


class _WalkOffChunkPolicy:
    """Torch-free process policy: hold full-right on every model slot. The model Fox
    runs off the stage and self-destructs repeatedly, ending each match quickly so
    instant-restart fires — a deterministic way to exercise the restart boundary."""

    runtime_spec = PolicyRuntimeSpec(1, 1, 1, 0, ACTION_DIM)

    def plan_rows(self, rows: Mapping[Slot, Sequence[ObservationRow]]) -> Mapping[Slot, np.ndarray]:
        right = np.zeros((1, ACTION_DIM), dtype=np.float32)
        right[0, 0] = 1.0
        return {slot: right.copy() for slot in rows}


@pytest.mark.integration
def test_instant_restart_plays_clean_independent_matches(tmp_path: Path) -> None:
    """Instant-restart yields several segmented matches per boot with no state
    carryover. The model walks off and self-destructs; each match end triggers a
    seamless Gecko restart (``in_game`` never drops — the frame ``id`` reset is the
    boundary). We assert the process driver segments them (>=2 trajectories from one boot)
    and that every match opens from a CLEAN reset — the model at 4 stocks and ~0% —
    so no stocks/damage bleed across the restart boundary."""
    _check_prereqs()
    matchup = Matchup(
        stage=melee.Stage.BATTLEFIELD,  # seed stage; restart randomizes subsequent stages
        players=(
            PlayerSetup(port=1, character=melee.Character.FOX, cpu_level=0),
            PlayerSetup(port=2, character=melee.Character.FOX, cpu_level=1),
        ),
    )
    boots = drive_process_vec(
        [
            {
                "iso_path": str(ISO_PATH),
                "dolphin_path": str(DOLPHIN_PATH),
                "slippi_port": 51449,
                "blocking_input": True,
                "tmp_home_directory": False,
                "replay_dir": str(tmp_path),
                "use_exi_inputs": True,
                "enable_ffw": True,
                "emulation_speed": 0.0,
                "polling_mode": True,
                "instant_match_restart": True,
            }
        ],
        [VecMatch(matchup=matchup, model_ports=(1,))],
        _WalkOffChunkPolicy(),
        max_frames=12_000,
        instant_restart=True,
    )

    trajs = boots[0]
    assert len(trajs) >= 2, f"instant-restart produced {len(trajs)} match(es); expected >= 2 in 12k frames"
    for mi, t in enumerate(trajs):
        # Opening frames of each match: the model is back to 4 stocks and ~0% — a
        # fresh match, not a continuation of the previous one's end state.
        stock0 = int(np.nanmax(t.post[1]["stock"][:5]))
        pct0 = float(np.nanmin(np.abs(t.post[1]["percent"][:5])))
        assert stock0 == 4, f"match {mi} opened at {stock0} stocks, not 4 (carryover across restart?)"
        assert pct0 < 1.0, f"match {mi} opened at {pct0:.1f}%, not ~0 (carryover across restart?)"
    # Recordings segment too: Slippi writes one .slp per match.
    assert len(sorted(tmp_path.rglob("*.slp"))) >= 2


@pytest.mark.integration
def test_analog_sweep_reads_back_grid_exact(tmp_path: Path) -> None:
    """Every game-distinguishable analog value survives the wire bit-exactly.

    Drives the full trigger grid (0..140) plus deadzone-probing stick bytes
    through ``apply_inputs`` and asserts the recorded .slp returns the exact
    grid value. This is the regression that catches a trigger/stick wire
    protocol mismatch (the GCPad-path trigger bug was invisible to the other
    two tests because broken triggers replay consistently broken). Also pins
    the trigger deadzone: the logical channel must engage at exactly
    ``wire.TRIGGER_DEADZONE`` (byte 43).
    """
    _check_prereqs()
    punches, reads = _sweep_program()
    matchup = ReplayMatchup(
        stage=melee.Stage.FINAL_DESTINATION,
        players=(
            PlayerSetup(port=1, character=melee.Character.FOX, costume=0),
            PlayerSetup(port=2, character=melee.Character.FOX, costume=1),
        ),
        port_to_mds_prefix={1: "p1", 2: "p2"},
    )
    sources: dict[int, ControllerSource] = {
        1: ScriptedControllerSource(sequence=punches),
        2: ScriptedControllerSource(sequence=[]),  # neutral throughout
    }
    with Session(
        iso_path=ISO_PATH,
        dolphin_path=DOLPHIN_PATH,
        slippi_port=51449,
        tmp_home_directory=False,
        replay_dir=str(tmp_path),
        # Exact per-frame wire checks require Dolphin to wait for each input.
        blocking_input=True,
    ) as s:
        drive(s, matchup, sources, max_frames=len(punches))

    slps = sorted(tmp_path.rglob("*.slp"))
    assert slps, f"Slippi wrote no .slp under {tmp_path}"
    game = peppi_py.read_slippi(str(slps[-1]))
    pre = game.frames.ports[0].leader.pre
    frame_ids = np.asarray(game.frames.id.to_pylist(), dtype=np.int64)
    ig0 = int(np.argmax(frame_ids >= GAME_START_FRAME))
    col = {
        "trigger_l": np.asarray(pre.triggers_physical.l.to_pylist(), dtype=np.float32)[ig0:],
        "trigger_r": np.asarray(pre.triggers_physical.r.to_pylist(), dtype=np.float32)[ig0:],
        "trigger_logical": np.asarray(pre.triggers.to_pylist(), dtype=np.float32)[ig0:],
        "main_x": np.asarray(pre.joystick.x.to_pylist(), dtype=np.float32)[ig0:],
        "c_x": np.asarray(pre.cstick.x.to_pylist(), dtype=np.float32)[ig0:],
    }

    failures: list[str] = []
    for channel, fed, punch_idx in reads:
        i = punch_idx + 1  # punches at iteration t land in slp pre[t + 1]
        rec = float(col[channel][i])
        if channel.startswith("trigger"):
            byte = round(fed * 140.0)
            if round(rec * 140.0) != byte:
                failures.append(f"{channel} fed {fed:.5f} (byte {byte}) read {rec:.5f}")
            logical = float(col["trigger_logical"][i])
            want_logical = 0.0 if fed < TRIGGER_DEADZONE else rec
            if abs(logical - want_logical) > 1e-6:
                failures.append(f"trigger_logical fed {fed:.5f} read {logical:.5f} want {want_logical:.5f}")
        else:
            byte = round(fed * 80.0)
            rec_byte = round(rec * 80.0)
            if abs(byte) <= 22:
                ok = rec == 0.0
            elif abs(byte) == 23:
                ok = rec_byte in (0, byte)  # gate boundary; either side is on-grid
            else:
                ok = rec_byte == byte
            if not ok:
                failures.append(f"{channel} fed {fed:.5f} (byte {byte}) read {rec:.5f}")
    assert not failures, f"{len(failures)} analog wire mismatches:\n" + "\n".join(failures[:20])


@pytest.mark.integration
def test_stick_vocabulary_readback_matches_game_processing(tmp_path: Path) -> None:
    """Joint rim commands must survive the alignment guard after game processing."""
    from hal.models.controller_codec import STICK_CLUSTER_CENTERS_C
    from hal.models.controller_codec import STICK_CLUSTER_CENTERS_MAIN

    _check_prereqs()
    commands = [ControllerAction(x, y, 0, 0, 0, 0, 1024) for x, y in STICK_CLUSTER_CENTERS_MAIN.tolist()]
    commands.extend(ControllerAction(0, 0, x, y, 0, 0, 1024) for x, y in STICK_CLUSTER_CENTERS_C.tolist())
    commands.extend(
        ControllerAction(x / 80, y / 80, x / 80, y / 80, 0, 0, 1024)
        for x in (-24, -23, -22, 0, 22, 23, 24)
        for y in (0, 40, 79)
    )
    matchup = ReplayMatchup(
        stage=melee.Stage.FINAL_DESTINATION,
        players=(PlayerSetup(1, melee.Character.FOX), PlayerSetup(2, melee.Character.FOX, costume=1)),
        port_to_mds_prefix={1: "p1", 2: "p2"},
    )
    with Session(
        iso_path=ISO_PATH,
        dolphin_path=DOLPHIN_PATH,
        slippi_port=51449,
        tmp_home_directory=False,
        replay_dir=str(tmp_path),
        blocking_input=True,
    ) as session:
        frame = session.start_match(matchup)
        for _ in range(200):
            frame, active = session.step({1: NEUTRAL_CONTROLLER_ACTION, 2: NEUTRAL_CONTROLLER_ACTION})
            assert active
        for command in commands:
            previous_frame = frame["id"]
            frame, active = session.step({1: command, 2: NEUTRAL_CONTROLLER_ACTION})
            assert active and frame["id"] == previous_frame + 1
            observed = canonical_pre_to_action(frame["ports"][1]["leader"]["pre"])
            expected = controller_action_readback(command)
            assert (observed.main_x, observed.main_y, observed.c_x, observed.c_y) == pytest.approx(
                (expected.main_x, expected.main_y, expected.c_x, expected.c_y), abs=1e-6
            ), f"command {command} produced {observed}"
            assert observed.buttons == command.buttons
