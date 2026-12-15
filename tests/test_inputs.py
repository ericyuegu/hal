"""Unit tests for the controller-input wire path (no Dolphin).

The ``_dolphin_*_byte`` helpers mirror the emulator side of the pipe protocol
(``Pipes.cpp::ParseCommand``/``SetAxis`` + the GCPad byte conversion) so the
libmelee converters are pinned against the exact math Dolphin runs. If either
side changes, these tests are the first tripwire before the emulator sweep.
"""

import math
from dataclasses import replace
from typing import cast

import melee
import numpy as np
import pytest

from hal.controller import NEUTRAL_CONTROLLER_ACTION
from hal.controller import ControllerAction
from hal.controller import validate_controller_action
from hal.sim.inputs import apply_inputs
from hal.sim.inputs import controller_action_readback
from hal.sim.inputs import controller_actions_match
from hal.sim.sources import MDSControllerSource
from hal.wire import ACTION_CHANNELS
from hal.wire import ACTION_DIM
from hal.wire import BUTTON_BITS


@pytest.mark.parametrize("value", (None, {}, "neutral"))
def test_malformed_action_record_is_a_protocol_value_error(value: object) -> None:
    with pytest.raises(ValueError, match="ControllerAction"):
        validate_controller_action(cast(ControllerAction, value))


@pytest.mark.parametrize("value", (None, "0", True, float("nan"), float("inf"), 2.0))
def test_malformed_action_analog_is_a_protocol_value_error(value: object) -> None:
    action = replace(NEUTRAL_CONTROLLER_ACTION, main_x=cast(float, value))
    with pytest.raises(ValueError, match="main_x"):
        validate_controller_action(action)


def _dolphin_trigger_byte(wire: float) -> int:
    """``SET {L,R} <wire>`` → trigger byte: ParseCommand recenters to
    wire/2 + 0.5, SetAxis takes the positive half-axis, GCPad scales by 255."""
    value = min(max(wire / 2.0 + 0.5, 0.0), 1.0)
    hi = max(0.0, value - 0.5) * 2.0
    return int(hi * 255)


def _dolphin_stick_byte(wire: float) -> int:
    """``SET {MAIN,C} <wire> <wire>`` → int8 stick byte: floor((wire-0.5)*254)."""
    return math.floor((min(max(wire, 0.0), 1.0) - 0.5) * 254)


def test_trigger_wire_recovers_every_byte_on_the_140_grid() -> None:
    """Melee saturates triggers at byte 140 (physical = byte/140), so a stored
    trigger k/140 must come back as byte k bit-exactly."""
    for byte in range(141):
        wire = melee.controller.fix_analog_trigger(byte / 140.0)
        assert _dolphin_trigger_byte(wire) == byte, f"trigger byte {byte} mangled"


def test_stick_wire_recovers_every_byte_on_the_80_grid() -> None:
    """Melee's logical stick is byte/80 (clamped at ±80), so a stored logical
    value b/80 must come back as byte b bit-exactly."""
    for byte in range(-80, 81):
        wire = melee.controller.fix_analog_stick_signed(byte / 80.0)
        assert _dolphin_stick_byte(wire) == byte, f"stick byte {byte} mangled"


@pytest.mark.parametrize(
    ("command", "readback"),
    [
        ((13, -79), (0, -78)),
        ((23, 79), (0, 76)),
        ((24, 79), (23, 76)),
        ((22, 0), (0, 0)),
        ((23, 0), (23, 0)),
        ((-23, 0), (-23, 0)),
        ((40, -40), (40, -40)),
        ((80, 80), (56, 56)),
    ],
)
def test_controller_readback_accounts_for_game_processing(command: tuple[int, int], readback: tuple[int, int]) -> None:
    action = ControllerAction(command[0] / 80, command[1] / 80, command[0] / 80, command[1] / 80, 0.6, 1, 1024)
    expected = ControllerAction(readback[0] / 80, readback[1] / 80, readback[0] / 80, readback[1] / 80, 0.6, 1, 1024)
    assert controller_action_readback(action) == expected
    assert not controller_actions_match(expected, replace(expected, buttons=0))
    assert not controller_actions_match(expected, replace(expected, main_y=expected.main_y + 0.05))


def _minimal_columns(prefix: str) -> dict[str, np.ndarray]:
    """Two-frame MDS input columns."""
    cols: dict[str, np.ndarray] = {
        f"{prefix}_main_stick_x": np.array([0.0, 0.5], dtype=np.float32),
        f"{prefix}_main_stick_y": np.array([0.0, -0.25], dtype=np.float32),
        f"{prefix}_c_stick_x": np.array([0.0, 0.0], dtype=np.float32),
        f"{prefix}_c_stick_y": np.array([0.0, 0.0], dtype=np.float32),
        f"{prefix}_trigger_l": np.array([0.0, 0.5], dtype=np.float32),
        f"{prefix}_trigger_r": np.array([0.0, 0.0], dtype=np.float32),
    }
    for b in BUTTON_BITS:
        cols[f"{prefix}_button_{b}"] = np.array([0, 0], dtype=np.int32)
    cols[f"{prefix}_button_a"] = np.array([0, 1], dtype=np.int32)
    return cols


def test_mds_source_reads_logical_columns_without_a_frame_object() -> None:
    source = MDSControllerSource(columns=_minimal_columns("p1"), port_prefix="p1")
    view = source(0, None)

    assert view is source
    assert source.main_x == 0.5
    assert source.main_y == -0.25
    assert source.trigger_l == 0.5
    assert source.trigger_r == 0.0
    assert source.buttons == BUTTON_BITS["a"]
    assert source(1, None) is None


class _RecordingSink:
    """ControllerSink double recording every setter call."""

    def __init__(self) -> None:
        self.pressed: list[melee.enums.Button] = []
        self.released: list[melee.enums.Button] = []
        self.tilts: dict[melee.enums.Button, tuple[float, float]] = {}
        self.shoulders: dict[melee.enums.Button, float] = {}

    def press_button(self, button: melee.enums.Button) -> None:
        self.pressed.append(button)

    def release_button(self, button: melee.enums.Button) -> None:
        self.released.append(button)

    def tilt_analog(self, button: melee.enums.Button, x: float, y: float) -> None:
        self.tilts[button] = (x, y)

    def press_shoulder(self, button: melee.enums.Button, amount: float) -> None:
        self.shoulders[button] = amount


def test_apply_inputs_converts_logical_to_wire_and_dispatches_buttons() -> None:
    sink = _RecordingSink()
    src = ControllerAction(
        main_x=0.5,
        main_y=-0.25,
        c_x=1.0,
        c_y=0.0,
        trigger_l=1.0,
        trigger_r=0.0,
        buttons=BUTTON_BITS["a"] | BUTTON_BITS["l"],
    )
    apply_inputs(sink, src)

    fix = melee.controller.fix_analog_stick_signed
    assert sink.tilts[melee.enums.Button.BUTTON_MAIN] == (fix(0.5), fix(-0.25))
    assert sink.tilts[melee.enums.Button.BUTTON_C] == (fix(1.0), fix(0.0))
    assert sink.shoulders[melee.enums.Button.BUTTON_L] == melee.controller.fix_analog_trigger(1.0)
    assert sink.shoulders[melee.enums.Button.BUTTON_R] == melee.controller.fix_analog_trigger(0.0)
    assert set(sink.pressed) == {melee.enums.Button.BUTTON_A, melee.enums.Button.BUTTON_L}
    # Every non-pressed button is explicitly released (no stale carry-over).
    assert len(sink.pressed) + len(sink.released) == len(ACTION_CHANNELS) - 6


def test_apply_inputs_rejects_start_and_unknown_buttons() -> None:
    sink = _RecordingSink()
    src = ControllerAction(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, BUTTON_BITS["start"])
    with pytest.raises(ValueError, match="unsupported button bits"):
        apply_inputs(sink, src)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_apply_inputs_rejects_nonfinite_analog_values(value: float) -> None:
    sink = _RecordingSink()
    src = ControllerAction(value, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    with pytest.raises(ValueError, match="controller input main_x must be finite"):
        apply_inputs(sink, src)

    assert not sink.tilts
    assert not sink.shoulders
    assert not sink.pressed
    assert not sink.released


def test_native_readback_keeps_in_radius_bytes_until_normalization() -> None:
    from hal.sim.inputs import native_controller_readback

    # The affected NumPy build reuses buffers only above a size threshold.
    actions = np.zeros((32768, 2, ACTION_DIM), dtype=np.float32)
    actions[:, :, :4] = [[0, -1, 1, 0], [0.5, 0.125, -0.5, -0.125]]
    expected = actions.copy()
    expected[:, 1, [1, 3]] = 0
    assert np.array_equal(native_controller_readback(actions), expected)


def test_native_readback_matches_scalar_at_every_stick_byte() -> None:
    from hal.controller import action_vec_to_controller
    from hal.controller import controller_to_action_vec
    from hal.sim.inputs import native_controller_readback

    grid = np.stack(np.meshgrid(np.arange(-80, 81), np.arange(-80, 81)), axis=-1).reshape(-1, 2)
    rng = np.random.default_rng(65)
    actions = rng.random((len(grid), ACTION_DIM), dtype=np.float32)
    actions[:, :2] = grid / 80
    actions[:, 2:4] = grid[:, ::-1] / 80
    actual = native_controller_readback(actions)
    expected = np.stack(
        [
            controller_to_action_vec(controller_action_readback(action_vec_to_controller(row)), dtype=np.float32)
            for row in actions
        ]
    )
    assert actual.dtype == expected.dtype == np.float32
    assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
    # Include float32 values adjacent to half-byte rounding boundaries.
    edges = ((np.arange(-80, 80) + 0.5) / 80).astype(np.float32)
    values = np.concatenate((edges, np.nextafter(edges, np.float32(1)), np.nextafter(edges, np.float32(-1))))
    actions = rng.random((3, len(values), ACTION_DIM), dtype=np.float32)
    actions[..., :4] = values[None, :, None]
    actual = native_controller_readback(actions)
    expected = np.stack(
        [
            controller_to_action_vec(controller_action_readback(action_vec_to_controller(row)), dtype=np.float32)
            for row in actions.reshape(-1, ACTION_DIM)
        ]
    ).reshape(actions.shape)
    assert actual.dtype == expected.dtype == np.float32
    assert np.array_equal(actual.view(np.uint32), expected.view(np.uint32))
