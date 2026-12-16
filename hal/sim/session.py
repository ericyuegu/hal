"""Dolphin/Console lifecycle, port configuration, and per-frame stepping.

A ``Session`` knows how to: boot Dolphin, attach controllers per a ``Matchup``,
drive the menus to the first in-game frame, then advance one frame at a time
given per-port inputs. It does not know where inputs come from or what the
captured gamestate is used for — those are ``ControllerSource`` and consumer
concerns.

Teardown always kills the Dolphin process, even when the caller raises mid-
match. Use as a context manager.
"""

import atexit
import configparser
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from collections.abc import Iterator
from contextlib import contextmanager
from contextlib import suppress
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from pathlib import Path
from typing import Any
from typing import Literal
from typing import Self
from typing import TypedDict

import melee
from loguru import logger
from melee.slippstream import EnetDisconnected
from melee.slippstream import SlippstreamClient

from hal.data.index import PlayerEntry
from hal.data.index import ReplayIndexEntry
from hal.data.slippi import slp_stage_to_libmelee
from hal.data.slp_finalize import finalize_replay_dir
from hal.sim.inputs import ControllerInputs
from hal.sim.inputs import apply_inputs

DolphinGraphicsBackend = Literal["Vulkan", "OGL"]

# Linux-only PR_SET_PDEATHSIG makes the kernel kill Dolphin if
# this Python process dies before _teardown can run (e.g. parent SIGKILL'd,
# OOM, segfault). Belt-and-suspenders on top of __exit__/atexit cleanup —
# without it, an orphaned Dolphin keeps UDP 51441 bound and breaks the next
# Session boot until reboot or manual kill (see PID-575155 incident).
# Dolphin often ignores SIGTERM while the EXI fast-forward loop is blocked on
# input. A long grace period stalls every wave boundary and adds no replay
# safety: ``finalize_replay_dir`` repairs an interrupted .slp below.
_DOLPHIN_TERM_GRACE_SECONDS = 0.25
_NATIVE_EFB_SCALE = 2
_DOUBLE_EFB_SCALE = 4
_DOLPHIN_VERSION_PATCH_LOCK = threading.RLock()


@dataclass(frozen=True, slots=True)
class _KnownDolphinVersion:
    version: melee.console.DolphinVersion

    def __call__(self, _path: str) -> melee.console.DolphinVersion:
        return self.version


@dataclass(slots=True)
class _ControllerFlushInstrument:
    session: Session
    port: int
    flush: Callable[[], None]

    def __call__(self) -> None:
        self.flush()
        self.session._pending_flush_ports.discard(self.port)
        if not self.session._pending_flush_ports and self.session._inputs_flushed_callback is not None:
            callback = self.session._inputs_flushed_callback
            self.session._inputs_flushed_callback = None
            callback()


def _player_port(player: PlayerEntry) -> int:
    return player.port


class FrameTimeout(TimeoutError):
    """Dolphin did not produce the next frame before its deadline."""


class SessionOptions(TypedDict):
    """Spawn-safe constructor arguments used by evaluation workers."""

    iso_path: str | Path
    dolphin_path: str | Path
    slippi_port: int
    step_timeout_seconds: float
    start_timeout_seconds: float
    tmp_home_directory: bool
    replay_dir: str | Path | None
    blocking_input: bool
    emulation_speed: float
    use_exi_inputs: bool
    enable_ffw: bool
    disable_audio: bool
    polling_mode: bool
    instant_match_restart: bool
    dolphin_version: melee.console.DolphinVersion | None
    dolphin_batch: bool


# The patch swaps a process-global (``subprocess.Popen``), so concurrent boots
# (the process harness can start several Sessions) must not interleave their
# patch/restore — otherwise one thread's restore clobbers another's, leaking the
# wrapper or dropping the pdeathsig. The window guarded is just ``Console.run``'s
# launch, which only spawns (it doesn't wait), so serializing it is cheap.
_POPEN_PATCH_LOCK = threading.Lock()
_PARENT_BOUND_POPEN_ORIGINAL: Any = None
_PARENT_BOUND_DOLPHIN_BATCH = False


def _spawn_parent_bound(command: object, *args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
    """Start a command through the parent-death-signal exec wrapper."""
    if not isinstance(command, list | tuple):
        raise TypeError("the parent-bound process command must be a sequence of paths and strings")
    if _PARENT_BOUND_POPEN_ORIGINAL is None:
        raise RuntimeError("parent-bound Popen used outside its patch scope")
    dolphin: list[str] = []
    for part in command:
        if not isinstance(part, str | os.PathLike):
            raise TypeError("the parent-bound process command must contain only paths and strings")
        path = os.fspath(part)
        if not isinstance(path, str):
            raise TypeError("the parent-bound process command must not contain bytes")
        dolphin.append(path)
    if not dolphin:
        raise ValueError("the parent-bound process command must not be empty")
    if _PARENT_BOUND_DOLPHIN_BATCH:
        dolphin.insert(1, "-b")
    wrapped = [sys.executable, "-m", "hal.sim.pdeathsig_exec", *dolphin] if sys.platform == "linux" else dolphin
    if kwargs.get("start_new_session", True) is not True:
        raise ValueError("parent-bound Dolphin processes require a new session")
    kwargs["start_new_session"] = True
    return _PARENT_BOUND_POPEN_ORIGINAL(wrapped, *args, **kwargs)


@contextmanager
def popen_with_pdeathsig(*, dolphin_batch: bool = False) -> Iterator[None]:
    """Route libmelee's Dolphin launch through a parent-bound exec wrapper.

    The extra executable avoids ``preexec_fn``, which can deadlock when another
    thread holds a Python runtime lock at fork.
    """
    if type(dolphin_batch) is not bool:
        raise TypeError("Dolphin batch mode flag must be a boolean")
    global _PARENT_BOUND_DOLPHIN_BATCH, _PARENT_BOUND_POPEN_ORIGINAL
    with _POPEN_PATCH_LOCK:
        original = subprocess.Popen
        _PARENT_BOUND_POPEN_ORIGINAL = original
        _PARENT_BOUND_DOLPHIN_BATCH = dolphin_batch
        subprocess.__dict__["Popen"] = _spawn_parent_bound
        try:
            yield
        finally:
            subprocess.__dict__["Popen"] = original
            _PARENT_BOUND_DOLPHIN_BATCH = False
            _PARENT_BOUND_POPEN_ORIGINAL = None


# Menu states that signal "match is live, drive() can take over."
LIVE_MENU_STATES: frozenset[melee.Menu] = frozenset({melee.Menu.IN_GAME, melee.Menu.SUDDEN_DEATH})

_DOLPHIN_INI_KEYS: dict[str, str] = {
    key.lower(): key
    for key in (
        "Backend",
        "BackgroundInput",
        "BlockingPipes",
        "DumpFrames",
        "EmulationSpeed",
        "Fullscreen",
        "GFXBackend",
        "HLE_BS2",
        "Overclock",
        "OverclockEnable",
        "RenderWindowAutoSize",
        "RenderWindowHeight",
        "RenderWindowWidth",
        "RenderWindowXPos",
        "RenderWindowYPos",
        "SIDevice0",
        "SIDevice1",
        "SIDevice2",
        "SIDevice3",
        "SlippiEnableSpectator",
        "SlippiOnlineDelay",
        "SlippiReplayDir",
        "SlippiReplayMonthlyFolders",
        "SlippiSaveReplays",
        "SlippiSpectatorLocalPort",
        "TimingVariance",
    )
}


class SessionCanceled(RuntimeError):
    """The session owner requested cancellation."""


@dataclass(frozen=True, slots=True)
class _CancellableDispatch:
    dispatch: Callable[[bool, float], dict[str, object] | None]
    canceled: Callable[[], bool]

    def __call__(self, polling_mode: bool, timeout: float = 0) -> dict[str, object] | None:
        if not polling_mode:
            raise ValueError("cancellable sessions require polling")
        deadline = time.monotonic() + timeout
        while True:
            if self.canceled():
                raise SessionCanceled("local session canceled during frame read")
            try:
                message = self.dispatch(True, min(0.005, max(0, deadline - time.monotonic())))
            except EnetDisconnected:
                if self.canceled():
                    raise SessionCanceled("local session canceled during receiver disconnect") from None
                raise
            if message is not None or time.monotonic() >= deadline:
                return message


def connect_cancellable(client: SlippstreamClient, canceled: Callable[[], bool], timeout_seconds: float) -> bool:
    """Bound the pinned libmelee 0.47.0+hal.realtime.1 connection handshake.

    Its connect() blocks in recv() without checking shutdown. Remove this
    wrapper when upstream supports a cancellable, bounded handshake.
    """
    if melee.version.__version__ != "0.47.0+hal.realtime.1":
        raise RuntimeError("untested libmelee Slippstream connect version")
    if canceled():
        raise SessionCanceled("local session canceled before connection")
    worker = client._worker
    if worker is None:
        raise RuntimeError("Slippstream receiver is not initialized")
    worker.start()
    deadline = time.monotonic() + timeout_seconds
    while not client._buffer.poll(0.005):
        if canceled():
            raise SessionCanceled("local session canceled during connection")
        if time.monotonic() >= deadline:
            raise FrameTimeout("Dolphin connection handshake timed out")
    connected = client._buffer.recv()
    if type(connected) is not bool:
        raise RuntimeError("invalid Dolphin connection handshake")
    client.running = connected
    if connected and not isinstance(client.dispatch, _CancellableDispatch):
        # Pinned libmelee must poll inside dispatch: retrying Console.step()
        # repeats its controller FLUSH and can stall blocking-input games.
        # Remove when upstream supports cancellation during dispatch.
        client.__dict__["dispatch"] = _CancellableDispatch(client.dispatch, canceled)
    return connected


def step_blocking(
    console: melee.Console, timeout_seconds: float, canceled: Callable[[], bool] | None = None
) -> melee.GameState:
    """Poll until Dolphin produces a frame or the connection times out."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        if canceled is not None and canceled():
            raise SessionCanceled("local session canceled")
        gamestate = console.step()
        if gamestate is not None:
            return gamestate
        if time.monotonic() > deadline:
            raise FrameTimeout(
                f"Dolphin produced no frame in {timeout_seconds:.1f}s; emulator hung or slippstream disconnected"
            )


def canonical_frame(gamestate: melee.GameState) -> dict:
    """Convert one live gamestate and retain its stage."""
    frame = gamestate.to_canonical_dict()
    frame["stage"] = int(gamestate.stage.value)
    return frame


def fix_dolphin_ini_case(console: melee.Console) -> None:
    """Restore option-name case after libmelee writes Dolphin.ini."""
    try:
        ini_path = Path(console._get_dolphin_config_path()) / "Dolphin.ini"
    except AttributeError:
        return
    if not ini_path.is_file():
        return
    lines = ini_path.read_text().splitlines(keepends=True)
    output = []
    for line in lines:
        stripped = line.lstrip()
        if "=" in stripped and not stripped.startswith("["):
            key, value = stripped.split("=", 1)
            canonical = _DOLPHIN_INI_KEYS.get(key.rstrip().lower())
            if canonical is not None:
                line = f"{canonical} ={value}"
        output.append(line)
    ini_path.write_text("".join(output))


class _CaseSensitiveConfigParser(configparser.ConfigParser):
    def optionxform(self, optionstr: str) -> str:
        return optionstr


def set_unlimited_game_speed(game: Path) -> None:
    # Preserve libmelee's Gecko lines, which use repeated keys and literal percent signs.
    lines = game.read_text().splitlines()
    if any(line.strip().lower() == "[core]" for line in lines):
        raise ValueError("unexpected Core section in the isolated Slippi profile")
    with game.open("a") as output:
        output.write("\n[Core]\nEmulationSpeed = 0.0\n")


def set_dolphin_internal_resolution(console: melee.Console, scale: int = _NATIVE_EFB_SCALE) -> None:
    """Set Dolphin's EFB scale in the isolated profile."""
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        raise ValueError(f"Dolphin internal-resolution scale must be a positive integer, got {scale!r}")
    config_path = Path(console._get_dolphin_config_path())
    config_path.mkdir(parents=True, exist_ok=True)
    ini_path = config_path / "GFX.ini"
    config = _CaseSensitiveConfigParser(interpolation=None)
    config.read(ini_path)
    if not config.has_section("Settings"):
        config.add_section("Settings")
    # Pinned libmelee 0.47.0 does not expose EFBScale. Remove this boundary
    # workaround when libmelee can configure the internal resolution directly.
    config.set("Settings", "EFBScale", str(scale))
    with ini_path.open("w") as output:
        config.write(output)


def set_dolphin_stream_output(console: melee.Console, enabled: bool) -> None:
    """Write the display and audio settings for a netplay slot."""
    if type(enabled) is not bool:
        raise TypeError("Dolphin stream output flag must be a boolean")
    set_dolphin_internal_resolution(console, _DOUBLE_EFB_SCALE if enabled else _NATIVE_EFB_SCALE)
    config_path = Path(console._get_dolphin_config_path())
    ini_path = config_path / "Dolphin.ini"
    config = _CaseSensitiveConfigParser(interpolation=None)
    config.read(ini_path)
    for section in ("Display", "DSP"):
        if not config.has_section(section):
            config.add_section(section)
    config.set("Display", "Fullscreen", "False")
    config.set("DSP", "Backend", "Pulse" if enabled else "No audio output")
    if enabled:
        # Pinned libmelee 0.47.0 does not expose the render-window geometry.
        # Remove this boundary workaround when libmelee exposes all five fields.
        config.set("Display", "RenderWindowAutoSize", "False")
        config.set("Display", "RenderWindowXPos", "0")
        config.set("Display", "RenderWindowYPos", "0")
        config.set("Display", "RenderWindowWidth", "1920")
        config.set("Display", "RenderWindowHeight", "1080")
    with ini_path.open("w") as output:
        config.write(output)


@contextmanager
def known_dolphin_version(version: melee.console.DolphinVersion | None) -> Iterator[None]:
    """Use an already validated version instead of probing a GUI executable.

    Pinned libmelee 0.47.0 can hang while probing the Slippi GUI executable.
    Remove this workaround when libmelee bounds that probe or accepts a
    validated version directly.
    """
    if version is None:
        yield
        return
    with _DOLPHIN_VERSION_PATCH_LOCK:
        original = melee.console.get_dolphin_version

        melee.console.__dict__["get_dolphin_version"] = _KnownDolphinVersion(version)
        try:
            yield
        finally:
            melee.console.__dict__["get_dolphin_version"] = original


def _signal_dolphin_group(process: subprocess.Popen[Any], signal_number: signal.Signals) -> bool:
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.killpg(pid, signal_number)
    except ProcessLookupError:
        return process.poll() is not None
    except OSError as error:
        logger.warning(f"Dolphin process-group signal failed: {error}")
        return False
    return True


def kill_dolphin(console: melee.Console | None) -> None:
    """Hard-kill Dolphin if it is still running."""
    if console is None:
        return
    process = getattr(console, "_process", None)
    if process is None:
        return
    try:
        group_signaled = _signal_dolphin_group(process, signal.SIGKILL)
        if process.poll() is None:
            if not group_signaled:
                process.kill()
            process.wait(timeout=2.0)
    except (OSError, subprocess.TimeoutExpired) as error:
        logger.warning(f"Dolphin SIGKILL failed: {error}")


def _stop_slippstream(client: SlippstreamClient, join_seconds: float = 1.25) -> None:
    # Pinned libmelee 0.47.0+hal.realtime.1 joins its receiver without a
    # deadline. A full frame pipe blocks that receiver after Dolphin exits.
    # Remove this workaround when upstream shutdown passes the full-pipe test.
    if melee.version.__version__ != "0.47.0+hal.realtime.1":
        raise RuntimeError("untested libmelee Slippstream shutdown version")
    worker = client._worker
    if worker is not None:
        if worker.pid is not None:
            client._shutdown.set()
            worker.join(timeout=join_seconds)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=min(1.0, join_seconds))
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=1.0)
            if worker.is_alive():
                raise RuntimeError("Slippstream receiver survived bounded shutdown")
        worker.close()
        client._worker = None
    client._buffer.close()
    client.running = False


def teardown_console(
    console: melee.Console | None, replay_dir: str | None, *, receiver_join_seconds: float = 1.25
) -> None:
    """Stop Dolphin, release libmelee state, and finalize recorded replays."""
    if console is None:
        return
    process = getattr(console, "_process", None)
    if process is not None and process.poll() is None:
        try:
            if not _signal_dolphin_group(process, signal.SIGTERM):
                process.terminate()
            process.wait(timeout=_DOLPHIN_TERM_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            pass
        except (OSError, RuntimeError) as error:
            logger.warning(f"Console SIGTERM wait failed: {error}")
    kill_dolphin(console)
    controllers = getattr(console, "controllers", None)
    if isinstance(controllers, list):
        for controller in controllers:
            with suppress(OSError):
                controller.disconnect()
        controllers.clear()
    slippstream = getattr(console, "_slippstream", None)
    if isinstance(slippstream, SlippstreamClient):
        _stop_slippstream(slippstream, receiver_join_seconds)
    try:
        console.stop()
    except (OSError, subprocess.TimeoutExpired, RuntimeError, AssertionError) as error:
        logger.warning(f"Console.stop() raised on teardown: {error}")
    if replay_dir is not None:
        try:
            repaired = finalize_replay_dir(replay_dir)
        except Exception as error:
            logger.warning(f"Failed to finalize replays in {replay_dir}: {error}")
        else:
            if repaired:
                logger.info(f"finalized {len(repaired)} unclosed .slp in {replay_dir}")


@dataclass(frozen=True, slots=True)
class PlayerSetup:
    """One port's configuration for a match."""

    port: int  # libmelee port, 1..4
    character: melee.Character
    costume: int = 0
    controller_type: melee.ControllerType = melee.ControllerType.STANDARD
    cpu_level: int = 0  # 0 means human/STANDARD; 1..9 for CPU
    name: str = ""

    @property
    def uses_adapter(self) -> bool:
        """A person plays this port on a GameCube controller adapter, so the
        menus and the character are theirs to choose."""
        return self.controller_type is melee.ControllerType.GCN_ADAPTER


@dataclass(frozen=True, slots=True)
class Matchup:
    """Stage + per-port player setup. Independent of how the match's data
    was sourced (synthetic config, RL spec, replay manifest)."""

    stage: melee.Stage
    players: tuple[PlayerSetup, ...]


@dataclass(frozen=True, slots=True)
class ReplayMatchup(Matchup):
    """Matchup whose inputs/gamestate come from an MDS row.

    Carries the libmelee-port → MDS-prefix mapping (``{1: "p1", 2: "p2"}``)
    so round-trip / diff tooling knows which columns belong to which
    port. Synthetic matchups (RL self-play, eval-vs-CPU, smoke tests)
    use the plain ``Matchup`` and never construct this.
    """

    port_to_mds_prefix: dict[int, Literal["p1", "p2"]] = field(default_factory=dict)

    @classmethod
    def from_replay(cls, entry: ReplayIndexEntry) -> ReplayMatchup:
        """Derive from a manifest entry. Each PlayerEntry is mapped to a
        STANDARD-controller PlayerSetup on its original port; the two
        lowest-port players are tagged with MDS prefixes p1 / p2.
        """
        sorted_entries = sorted(entry.players, key=_player_port)
        if len(sorted_entries) < 2:
            raise ValueError(f"replay {entry.path} has fewer than 2 players")
        port_to_mds_prefix: dict[int, Literal["p1", "p2"]] = {
            sorted_entries[0].port: "p1",
            sorted_entries[1].port: "p2",
        }
        players = tuple(
            PlayerSetup(
                port=p.port,
                character=melee.Character(p.character),
                costume=p.costume,
                controller_type=melee.ControllerType.STANDARD,
                cpu_level=0,
                name=p.name or p.code or "",
            )
            for p in sorted_entries
        )
        return cls(
            stage=slp_stage_to_libmelee(entry.stage),
            players=players,
            port_to_mds_prefix=port_to_mds_prefix,
        )


class Session:
    """Drives a single Dolphin instance.

    Construct, enter the context, ``start_match(matchup)`` to land at the first
    in-game frame, then loop ``step(inputs)`` until the trajectory ends. Exit
    of the context kills Dolphin even on exception.
    """

    def __init__(
        self,
        iso_path: str | Path,
        *,
        dolphin_path: str | Path,
        slippi_port: int = 51441,
        step_timeout_seconds: float = 5.0,
        start_timeout_seconds: float = 120.0,
        wait_for_player_start: bool = False,
        practice_character: Callable[[], melee.Character | None] | None = None,
        setup_gecko_codes: bool = True,
        frozen_stadium: bool = True,
        tmp_home_directory: bool = True,
        replay_dir: str | Path | None = None,
        blocking_input: bool = False,
        emulation_speed: float = 1.0,
        use_exi_inputs: bool = False,
        enable_ffw: bool = False,
        disable_audio: bool = False,
        polling_mode: bool = False,
        instant_match_restart: bool = False,
        gfx_backend: DolphinGraphicsBackend | None = None,
        internal_resolution_scale: int | None = None,
        dolphin_version: melee.console.DolphinVersion | None = None,
        dolphin_batch: bool = False,
        canceled: Callable[[], bool] | None = None,
        on_dolphin_started: Callable[[int], None] | None = None,
        stream_output: bool = False,
        fullscreen: bool = True,
        timing_variance_ms: int | None = None,
    ) -> None:
        self.iso_path = str(iso_path)
        self.dolphin_path = str(dolphin_path)
        self.slippi_port = slippi_port
        self.step_timeout_seconds = step_timeout_seconds
        # Wall-clock budget for driving the menus to the first in-game frame.
        # Menu frames stream fast under FFW, so step_timeout_seconds (a per-poll
        # budget) never catches a menu that simply never reaches IN_GAME — a
        # degenerate match or a menu-nav edge case would otherwise spin at 100%
        # CPU forever. This caps the whole navigation and raises instead.
        self.start_timeout_seconds = start_timeout_seconds
        self.wait_for_player_start = wait_for_player_start
        self._practice_character = practice_character
        # Block console.step until the controller pipe has been read.
        # Required for closed-loop control where the input punched for frame N
        # must land before frame N+1 is advanced; without it, model inputs can
        # race the emulator and the policy effectively drives stale state.
        # Replay-style consumers (round-trip diff, MDS playback) keep the
        # default False so they don't pay the per-frame block.
        self.blocking_input = blocking_input
        # Whether libmelee writes its custom GALE01r2.ini Gecko-code file.
        # The codes shipped are all $Optional (off by default), so this
        # generally has no behavioral effect — but exposing the toggle is
        # useful for round-trip experiments that need to match an .slp
        # recorded without libmelee's setup.
        self.setup_gecko_codes = setup_gecko_codes
        # Whether to flip the in-game "Frozen Stadium" menu toggle during
        # stage select. Original tournament-style .slps were typically
        # recorded with frozen stadium OFF; libmelee's MenuHelper defaults
        # it ON. Mismatch here is the most plausible source of post-spawn
        # physics drift even on non-PS stages.
        self.frozen_stadium = frozen_stadium
        # Use a throwaway tmp Dolphin home dir (libmelee default). Set False
        # to persist the Slippi-written .slp from this session.
        self.tmp_home_directory = tmp_home_directory
        # Where Slippi-Ishiiruka writes recorded .slp files. None falls back
        # to libmelee's default (~/Slippi or the tmp home if applicable).
        self.replay_dir = str(replay_dir) if replay_dir is not None else None
        # Speed knob (0 = uncapped). FFW + use_exi_inputs require the exi-ai
        # Ishiiruka build (DOLPHIN_EXIAI); pipe-input pathway ignores them.
        self.emulation_speed = emulation_speed
        self.use_exi_inputs = use_exi_inputs
        self.enable_ffw = enable_ffw
        # Cloud eval machines have no ALSA device. Keep the general Session
        # default unchanged, but let the headless eval harness prevent Dolphin
        # from probing a nonexistent default audio device.
        self.disable_audio = disable_audio
        # Non-blocking slippstream reads, so ``_step_blocking`` polls and its
        # ``step_timeout_seconds`` deadline can actually fire. With the default
        # (False) libmelee blocks in ``recv`` forever if Dolphin stops streaming
        # frames (e.g. an agent that pauses the match), which would hang an
        # unattended eval. Replay-style consumers (round-trip, MDS playback) keep
        # False so frame delivery stays bit-for-bit and pays no poll spin.
        self.polling_mode = polling_mode
        # Boot with the "Instant Match" Gecko code: a finished match restarts
        # directly into a new one on a random legal stage, bypassing the (flaky)
        # stage-select menu. The eval driver navigates the menu once per boot and
        # then plays many matches; see hal/sim/vec.drive_vec.
        self.instant_match_restart = instant_match_restart
        if gfx_backend not in (None, "Vulkan", "OGL"):
            raise ValueError(f"unsupported Dolphin graphics backend {gfx_backend!r}")
        if internal_resolution_scale is not None and (
            not isinstance(internal_resolution_scale, int)
            or isinstance(internal_resolution_scale, bool)
            or internal_resolution_scale < 1
        ):
            raise ValueError("internal_resolution_scale must be a positive integer")
        self.gfx_backend = gfx_backend
        self.internal_resolution_scale = internal_resolution_scale
        self.dolphin_version = dolphin_version
        # Batch mode hides the launcher window of GUI Dolphin builds.
        self.dolphin_batch = dolphin_batch
        if canceled is not None and not polling_mode:
            raise ValueError("cancellable sessions require polling mode")
        self.canceled = canceled
        self.on_dolphin_started = on_dolphin_started
        self.stream_output = stream_output
        if type(fullscreen) is not bool:
            raise TypeError("Dolphin fullscreen flag must be a boolean")
        self.fullscreen = fullscreen
        if timing_variance_ms is not None and (type(timing_variance_ms) is not int or timing_variance_ms < 1):
            raise ValueError("timing_variance_ms must be a positive integer")
        self.timing_variance_ms = timing_variance_ms
        self._console: melee.Console | None = None
        self._controllers: dict[int, melee.Controller] = {}
        self._pending_flush_ports: set[int] = set()
        self._inputs_flushed_callback: Callable[[], None] | None = None
        self._menu_helpers: dict[int, melee.MenuHelper] = {}
        self._stage_select_steps = 0
        self._matchup: Matchup | None = None
        # Bound method so atexit.unregister can target it during _teardown.
        self._atexit_kill = self._kill_dolphin_only

    def __enter__(self) -> Self:
        self._boot()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._teardown()

    def _boot(self) -> None:
        """Construct Console — Dolphin doesn't launch until ``start_match``."""
        console_options: dict[str, Any] = dict(
            path=self.dolphin_path,
            slippi_port=self.slippi_port,
            blocking_input=self.blocking_input,
            polling_mode=self.polling_mode,
            # Console.step() flushes every controller before polling. With a
            # zero timeout, _step_blocking can flush several commands before
            # one frame arrives and the newest command overwrites the others.
            polling_timeout=self.step_timeout_seconds if self.polling_mode else 0,
            setup_gecko_codes=self.setup_gecko_codes,
            tmp_home_directory=self.tmp_home_directory,
            replay_dir=self.replay_dir,
            emulation_speed=self.emulation_speed,
            use_exi_inputs=self.use_exi_inputs,
            enable_ffw=self.enable_ffw,
            disable_audio=self.disable_audio,
            # Pinned libmelee ships the "Instant Match" Gecko code (GALE01r2.ini); when
            # set, a finished match restarts directly into a new one on a random legal
            # stage, so the eval driver navigates the stage-select menu only once per boot.
            instant_match_restart=self.instant_match_restart,
            fullscreen=self.fullscreen,
        )
        if self.gfx_backend is not None:
            console_options["gfx_backend"] = self.gfx_backend
        with known_dolphin_version(self.dolphin_version):
            self._console = melee.Console(**console_options)
        # libmelee writes Dolphin.ini via Python configparser, which lowercases
        # option names ("slippireplaydir = ..."); Slippi-Ishiiruka's own parser
        # only honors the CamelCase ``SlippiReplayDir``, so without this fixup
        # ``replay_dir`` is silently ignored and .slps land in ~/Slippi.
        fix_dolphin_ini_case(self._console)
        if self.timing_variance_ms is not None:
            ini_path = Path(self._console._get_dolphin_config_path()) / "Dolphin.ini"
            config = _CaseSensitiveConfigParser(interpolation=None)
            config.read(ini_path)
            if not config.has_section("Core"):
                config.add_section("Core")
            config.set("Core", "TimingVariance", str(self.timing_variance_ms))
            with ini_path.open("w") as output:
                config.write(output)
        if self.internal_resolution_scale is not None:
            set_dolphin_internal_resolution(self._console, self.internal_resolution_scale)
        if self.stream_output:
            set_dolphin_stream_output(self._console, True)
        # Belt-and-suspenders cleanup: if Python exits between __enter__ and
        # __exit__ (e.g. unhandled exception in __enter__ caller, sys.exit
        # mid-test, hard interpreter shutdown), still SIGKILL Dolphin.
        atexit.register(self._atexit_kill)

    def _fix_dolphin_ini_case(self) -> None:
        if self._console is not None:
            fix_dolphin_ini_case(self._console)

    def _kill_dolphin_only(self) -> None:
        """Hard-kill the Dolphin subprocess. Idempotent, swallow-all. Called
        from _teardown (graceful path) and as an atexit handler (last-ditch).
        Does NOT touch libmelee's internal state — that's _teardown's job."""
        kill_dolphin(self._console)

    def _teardown(self) -> None:
        # Unhook the atexit handler first so a normal teardown doesn't fire it
        # again at interpreter shutdown (harmless but noisy).
        with suppress(Exception):
            atexit.unregister(self._atexit_kill)
        try:
            if self.canceled is None:
                teardown_console(self._console, self.replay_dir)
            else:
                # A full receiver pipe cannot drain after cancellation. Bound its
                # grace so demo shutdown leaves time for the human claim barrier.
                teardown_console(self._console, self.replay_dir, receiver_join_seconds=0.05)
        finally:
            self._console = None
            self._controllers.clear()
            self._menu_helpers.clear()
            self._pending_flush_ports.clear()
            self._inputs_flushed_callback = None
            self._stage_select_steps = 0
            self._matchup = None

    def start_match(self, matchup: Matchup) -> dict:
        """Start Dolphin, configure controllers, and drive menus to IN_GAME.

        Returns the canonical-frame dict for the first in-game frame.
        """
        if self._console is None:
            raise RuntimeError("Session must be used as a context manager")
        if self.canceled is not None and self.canceled():
            raise SessionCanceled("local session canceled before launch")
        self._matchup = matchup

        for player in matchup.players:
            if player.uses_adapter:
                self._console.setup_dolphin_controller(player.port, player.controller_type)
                continue
            # fix_analog_inputs=False so apply_inputs can write the wire
            # format that round-trips raw int8 directly. See
            # hal/sim/inputs.py for the wire math.
            controller = melee.Controller(
                console=self._console,
                port=player.port,
                type=player.controller_type,
                fix_analog_inputs=False,
            )
            self._instrument_controller_flush(player.port, controller)
            self._controllers[player.port] = controller

        fix_dolphin_ini_case(self._console)
        if sys.platform == "darwin" and self.emulation_speed == 0 and self.tmp_home_directory:
            # Slippi 3.6.4 restores normal speed in Dolphin.ini before loading the game profile.
            game = Path(self._console._get_dolphin_home_path()) / "GameSettings/GALE01r2.ini"
            set_unlimited_game_speed(game)
        with popen_with_pdeathsig(dolphin_batch=self.dolphin_batch):
            self._console.run(iso_path=self.iso_path)
        if self.on_dolphin_started is not None:
            process = self._console._process
            if process is None:
                raise RuntimeError("Dolphin launch did not create a process")
            self.on_dolphin_started(process.pid)
        if self.canceled is None:
            connected = self._console.connect()
        else:
            client = self._console._slippstream
            if not isinstance(client, SlippstreamClient):
                raise ValueError("cancellable sessions require a live Slippstream client")
            connected = connect_cancellable(client, self.canceled, self.start_timeout_seconds)
        if not connected:
            raise RuntimeError("failed to connect to Dolphin Slippi server")

        for port, controller in self._controllers.items():
            if not controller.connect():
                raise RuntimeError(f"failed to connect controller on port {port}")
            self._menu_helpers[port] = melee.MenuHelper()

        return self._navigate_to_live()

    def resume_match(self, matchup: Matchup) -> dict:
        """Navigate another matchup using the connected Dolphin and controllers."""
        if self._console is None or self._matchup is None:
            raise RuntimeError("a connected match is required before resuming")
        previous = {(p.port, p.controller_type) for p in self._matchup.players}
        if {(p.port, p.controller_type) for p in matchup.players} != previous:
            raise ValueError("controller configuration cannot change within a session")
        self._matchup = matchup
        self._stage_select_steps = 0
        for port, controller in self._controllers.items():
            controller.release_all()
            self._menu_helpers[port] = melee.MenuHelper()
        return self._navigate_to_live()

    def _instrument_controller_flush(self, port: int, controller: melee.Controller) -> None:
        """Deliver the latency callback at the real Dolphin pipe boundary."""
        original_flush = controller.flush

        controller.__dict__["flush"] = _ControllerFlushInstrument(self, port, original_flush)

    def _navigate_to_live(self) -> dict:
        """Drive the menus until the match goes live, returning the first
        in-game canonical frame.

        Raises ``TimeoutError`` if ``start_timeout_seconds`` elapses without
        reaching IN_GAME / SUDDEN_DEATH. Menu frames stream fast under FFW, so
        the per-poll ``step_timeout_seconds`` can't catch a menu that never
        goes live (each ``_step_blocking`` returns promptly); this wall-clock
        cap turns that logical loop into a loud, clean failure that callers
        (``drive_vec`` / ``run_match``) already log-and-continue on.
        """
        deadline = time.monotonic() + self.start_timeout_seconds
        nav_steps = 0
        # Track the autostart port's stage-select cursor extent: when a stall does
        # surface (libmelee's bang-bang stage cursor flakily fails to settle under
        # FFW load), this says whether it got near the target or nowhere close.
        sss_box: list[float] | None = None  # [xmin, xmax, ymin, ymax]
        while True:
            gamestate = self._step_blocking()
            if gamestate.menu_state in LIVE_MENU_STATES:
                self._validate_live_characters(gamestate)
                return self._canonical(gamestate)
            if self.wait_for_player_start and gamestate.menu_state in (
                melee.Menu.CHARACTER_SELECT,
                melee.Menu.STAGE_SELECT,
            ):
                deadline = time.monotonic() + self.start_timeout_seconds
            if gamestate.menu_state == melee.Menu.STAGE_SELECT and self._matchup is not None:
                autostart_port = self._autostart_port()
                cur = getattr(gamestate.players.get(autostart_port), "cursor", None)
                if cur is not None:
                    sss_box = (
                        [cur.x, cur.x, cur.y, cur.y]
                        if sss_box is None
                        else [
                            min(sss_box[0], cur.x),
                            max(sss_box[1], cur.x),
                            min(sss_box[2], cur.y),
                            max(sss_box[3], cur.y),
                        ]
                    )
            if time.monotonic() > deadline:
                stage = f"; stage={self._matchup.stage.name}" if self._matchup is not None else ""
                box = (
                    f"; SSS cursor x∈[{sss_box[0]:.1f},{sss_box[1]:.1f}] y∈[{sss_box[2]:.1f},{sss_box[3]:.1f}]"
                    if sss_box is not None
                    else ""
                )
                raise TimeoutError(
                    f"start_match: did not reach IN_GAME within {self.start_timeout_seconds:.0f}s "
                    f"(stuck on {gamestate.menu_state} after {nav_steps} menu steps{stage}{box})"
                )
            nav_steps += 1
            self._drive_menus(gamestate)

    def _validate_live_characters(self, gamestate: melee.GameState) -> None:
        """Fail loudly if menu automation launched the wrong character.

        Local Sheik is selected through Zelda + an A hold on stage select, so this
        check protects the evaluation labels if Dolphin/libmelee behavior changes.
        """
        assert self._matchup is not None
        mismatches = []
        for player in self._matchup.players:
            if player.uses_adapter:
                continue
            state = gamestate.players.get(player.port)
            if state is not None and state.character != player.character:
                mismatches.append(f"p{player.port}: expected {player.character.name}, got {state.character.name}")
        if mismatches:
            raise RuntimeError("match started with wrong character(s): " + "; ".join(mismatches))

    @staticmethod
    def _canonical(gamestate: melee.GameState) -> dict:
        return canonical_frame(gamestate)

    def step(
        self,
        inputs: dict[int, ControllerInputs],
        *,
        on_inputs_flushed: Callable[[], None] | None = None,
    ) -> tuple[dict, bool]:
        """Punch inputs, advance one frame, return (canonical, in_game).

        ``in_game=False`` signals match end (menu state left IN_GAME /
        SUDDEN_DEATH). The caller — typically ``drive`` — uses this to stop
        the playback loop early. Under instant-restart the match restarts in-place
        (``in_game`` stays True); the canonical ``id`` resetting to the pre-game
        countdown is the match boundary for the process rollout driver.
        """
        if self._console is None:
            raise RuntimeError("Session must be used as a context manager")
        if self._inputs_flushed_callback is not None:
            raise RuntimeError("the previous frame's controller flush callback was not delivered")
        for port, src in inputs.items():
            apply_inputs(self._controllers[port], src)
        self._pending_flush_ports = set(inputs) if on_inputs_flushed is not None else set()
        self._inputs_flushed_callback = on_inputs_flushed
        try:
            gamestate = self._step_blocking()
        finally:
            self._pending_flush_ports.clear()
            self._inputs_flushed_callback = None
        return self._canonical(gamestate), gamestate.menu_state in LIVE_MENU_STATES

    def _step_blocking(self) -> melee.GameState:
        """``console.step`` retry-poll, dropping intermediate Nones.

        Bounded by ``step_timeout_seconds`` per call. Raises ``TimeoutError``
        if Dolphin produces no frame within the budget — guards against
        emulator hangs and disconnected slippstream sessions that would
        otherwise spin forever.
        """
        assert self._console is not None
        return step_blocking(self._console, self.step_timeout_seconds, self.canceled)

    def _autostart_port(self) -> int:
        """Return the lowest port with a libmelee controller.

        In stage select only one controller may autostart. Otherwise both move
        the cursor and the menu never finishes.
        """
        assert self._matchup is not None
        return min(p.port for p in self._matchup.players if not p.uses_adapter)

    def _drive_menus(self, gamestate: melee.GameState) -> None:
        assert self._matchup is not None
        autostart_port = self._autostart_port()
        # In CSS, hold autostart until every CPU port has been toggled from
        # HUMAN to CPU AND the level slider matches. Without this, port 1's
        # coin-down races into the stage select while port 2's slot is still
        # HUMAN, the match starts with no AI bound to port 2, and the lvl-9
        # opponent never engages (slp records port 2 type=HUMAN,
        # cpu_level=None). Outside CSS the per-port state has already been
        # reset (libmelee re-creates PlayerState() on entering STAGE_SELECT),
        # so the gate would deadlock there — the configuration is locked in
        # by then, allow autostart unconditionally.
        in_css = gamestate.menu_state in (melee.Menu.CHARACTER_SELECT, melee.Menu.SLIPPI_ONLINE_CSS)
        if in_css and self.wait_for_player_start and self._practice_character is not None:
            target = self._practice_character()
            if target is not None:
                bot = next(p for p in self._matchup.players if p.port == autostart_port)
                if target != bot.character:
                    players = tuple(replace(p, character=target) if p is bot else p for p in self._matchup.players)
                    self._matchup = replace(self._matchup, players=players)
        in_sss = gamestate.menu_state == melee.Menu.STAGE_SELECT
        self._stage_select_steps = self._stage_select_steps + 1 if in_sss else 0
        cpu_ready = not in_css or all(
            (s := gamestate.players.get(p.port)) is not None
            and s.controller_status == melee.ControllerStatus.CONTROLLER_CPU
            and s.cpu_level == p.cpu_level
            for p in self._matchup.players
            if p.cpu_level > 0
        )
        # Melee leaves the previous selection in place between games. Wait for
        # the other automated ports to move their coins before pressing Start.
        partners_ready = gamestate.menu_state != melee.Menu.CHARACTER_SELECT or all(
            (state := gamestate.players.get(p.port)) is not None
            and state.coin_down
            and state.character == (melee.Character.ZELDA if p.character == melee.Character.SHEIK else p.character)
            for p in self._matchup.players
            if not p.uses_adapter and p.port != autostart_port
        )
        for player in self._matchup.players:
            if player.uses_adapter:
                continue
            self._menu_helpers[player.port].menu_helper_simple(
                gamestate=gamestate,
                controller=self._controllers[player.port],
                character_selected=player.character,
                stage_selected=self._matchup.stage,
                cpu_level=player.cpu_level,
                costume=player.costume,
                autostart=player.port == autostart_port
                and cpu_ready
                and partners_ready
                and not self.wait_for_player_start,
                frozen_stadium=self.frozen_stadium,
            )
        if in_sss and not self.wait_for_player_start:
            helper = self._menu_helpers[autostart_port]
            controller = self._controllers[autostart_port]
            autostart_player = next(p for p in self._matchup.players if p.port == autostart_port)
            cursor = getattr(gamestate.players.get(autostart_port), "cursor", None)
            target = {
                melee.Stage.BATTLEFIELD: (1.0, -9.0),
                melee.Stage.FINAL_DESTINATION: (6.7, -9.0),
                melee.Stage.DREAMLAND: (12.5, -9.0),
                melee.Stage.POKEMON_STADIUM: (15.0, 3.5),
                melee.Stage.YOSHIS_STORY: (3.5, 15.5),
                melee.Stage.FOUNTAIN_OF_DREAMS: (10.0, 15.5),
                melee.Stage.RANDOM_STAGE: (-13.5, 3.5),
            }.get(self._matchup.stage)
            # menuhelper latches stage_selected after its first A press. If that
            # single frame is eaten under concurrent FFW load it subsequently
            # releases forever. Retry A until Dolphin actually leaves SSS. Also
            # recover from the observed Battlefield cursor limit-cycle once it is
            # inside the icon's practical hitbox.
            near_target = (
                cursor is not None
                and target is not None
                and abs(cursor.x - target[0]) <= 3.0
                and abs(cursor.y - target[1]) <= 3.0
            )
            if helper.stage_selected or (self._stage_select_steps >= 120 and near_target):
                controller.tilt_analog(melee.Button.BUTTON_MAIN, 0.5, 0.5)
                # libmelee 0.47.0 selects Sheik by holding A through loading;
                # pulsing it here can override the helper's hold and start Zelda.
                if autostart_player.character is melee.Character.SHEIK or self._stage_select_steps % 2:
                    controller.press_button(melee.Button.BUTTON_A)
                else:
                    controller.release_button(melee.Button.BUTTON_A)


@contextmanager
def session(
    iso_path: str | Path,
    *,
    dolphin_path: str | Path,
    slippi_port: int = 51441,
    step_timeout_seconds: float = 5.0,
    setup_gecko_codes: bool = True,
    frozen_stadium: bool = True,
    tmp_home_directory: bool = True,
    replay_dir: str | Path | None = None,
) -> Iterator[Session]:
    """Convenience: ``with session(iso, dolphin_path=...) as s: ...``."""
    s = Session(
        iso_path,
        dolphin_path=dolphin_path,
        slippi_port=slippi_port,
        step_timeout_seconds=step_timeout_seconds,
        setup_gecko_codes=setup_gecko_codes,
        frozen_stadium=frozen_stadium,
        tmp_home_directory=tmp_home_directory,
        replay_dir=replay_dir,
    )
    try:
        with s:
            yield s
    except KeyboardInterrupt:
        sys.stderr.write("Caught KeyboardInterrupt; tearing down session.\n")
        raise
