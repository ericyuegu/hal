import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_o65_evaluation import row
from test_o65_evaluation import small_model
from test_o65_evaluation import stats

import hal.sim.session as session_module
from hal.eval.self_play_checkpoint import save_evaluation_checkpoint
from hal.eval.self_play_checkpoint import sha256
from hal.eval.self_play_policy import PlayerCondition
from hal.eval.self_play_policy import SelfPlayPlayer
from hal.eval.self_play_policy import SelfPlayPolicy
from hal.play.checkpoint import SOURCE_SHA
from hal.play.checkpoint import retrieve_checkpoint
from hal.play.checkpoint import verified_checkpoint
from hal.play.process import MatchProcess
from hal.play.runner import match_setup
from hal.play.settings import Settings
from hal.play.settings import load_settings
from hal.play.settings import save_settings
from hal.play.slippi import resolve_slippi
from hal.sim.rollout import Slot


def published(directory: Path, update: int = 1408) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    actor = directory / "actor.pt"
    save_evaluation_checkpoint(
        actor,
        small_model("bf16"),
        stats(),
        provenance={
            "git_sha": SOURCE_SHA,
            "update": update,
            "reference_sha256": "a" * 64,
            "data_manifests": {"training": "b" * 64},
        },
    )
    digest = sha256(actor)
    actor = actor.rename(directory / f"{digest}.actor.pt")
    data = {
        "format": "hal.o65.training.v9",
        "version": 9,
        "experiment": "065_selfplay_ppo",
        "update": update,
        "configuration_sha256": "c" * 64,
        "environment": dict.fromkeys(
            ("python", "torch", "numpy", "cuda", "device", "world_size", "tf32_matmul", "tf32_cudnn"), "test"
        ),
        "provenance": {
            "git_sha": SOURCE_SHA,
            "checkpoint_sha256": "a" * 64,
            "data_manifest_sha256": "b" * 64,
            "simulator_sha256": "d" * 64,
            "adapter_sha256": "e" * 64,
        },
        "shards": [
            {"name": f"{'f' * 64}.rank0.pt", "sha256": "f" * 64, "role": "training"},
            {"name": actor.name, "sha256": digest, "role": "actor"},
        ],
    }
    manifest = directory / f"update-{update:08d}.json"
    manifest.write_text(json.dumps(data))
    return manifest


def test_latest_pair_and_saved_bf16(tmp_path: Path) -> None:
    source = tmp_path / "source"
    manifest = published(source)
    published(tmp_path / "older", 1376)
    names = [manifest.name, "update-00001376.json", "unrelated.json"]

    def download(name: str, target: Path) -> None:
        target.write_bytes((source / name).read_bytes())

    result = retrieve_checkpoint(tmp_path / "output", lambda: names, download)
    checkpoint = verified_checkpoint(result)
    assert checkpoint.provenance["update"] == 1408
    assert checkpoint.model.decoder_precision == "bf16"
    assert sorted(path.suffix for path in result.parent.iterdir()) == [".json", ".pt"]


@pytest.mark.parametrize("rotation", ["manifest", "missing"])
def test_checkpoint_rotation_retries(tmp_path: Path, rotation: str) -> None:
    source = tmp_path / "source"
    manifest = published(source)
    calls = 0

    def download(name: str, target: Path) -> None:
        nonlocal calls
        calls += 1
        if calls == 1 and rotation == "missing":
            raise FileNotFoundError(name)
        data = (source / name).read_bytes()
        if calls == 3 and rotation == "manifest":
            data += b"\n"
        target.write_bytes(data)

    result = retrieve_checkpoint(tmp_path / "output", lambda: [manifest.name], download)
    assert result.is_file()
    assert calls > 3


@pytest.mark.parametrize("failure", ["corrupt", "missing", "format", "provenance", "update"])
def test_checkpoint_rejects_invalid_pairs(tmp_path: Path, failure: str) -> None:
    source = tmp_path / "source"
    manifest = published(source)
    metadata = json.loads(manifest.read_text())
    actor = source / metadata["shards"][1]["name"]
    if failure == "corrupt":
        actor.write_bytes(b"corrupted")
    elif failure == "missing":
        actor.unlink()
    elif failure == "format":
        metadata["format"] = "future"
    elif failure == "provenance":
        metadata["provenance"]["git_sha"] = "f" * 40
    else:
        metadata["update"] += 1
    manifest.write_text(json.dumps(metadata))

    def download(name: str, target: Path) -> None:
        target.write_bytes((source / name).read_bytes())

    with pytest.raises((ValueError, FileNotFoundError)):
        retrieve_checkpoint(tmp_path / "output", lambda: [manifest.name], download, attempts=2)
    assert not list((tmp_path / "output").glob("update-*"))


@pytest.mark.parametrize("ports", [(1,), (2,), (1, 2)])
def test_port_subset_matches_two_bot_path(ports: tuple[int, ...]) -> None:
    model = small_model()

    def policy(selected: tuple[int, ...]) -> SelfPlayPolicy:
        return SelfPlayPolicy(
            {
                port: SelfPlayPlayer(model, stats(), PlayerCondition(), port=port, seed=17, logical_player=port - 1)
                for port in selected
            }
        )

    control, treatment = policy((1, 2)), policy(ports)
    for at in range(132):
        expected = control.plan_rows({Slot(0, port): [row(at)] for port in (1, 2)})
        actual = treatment.plan_rows({Slot(0, port): [row(at)] for port in reversed(ports)})
        for slot in actual:
            np.testing.assert_array_equal(actual[slot], expected[slot])
    assert len({id(player.cache) for player in treatment.players.values()}) == len(ports)
    assert len({id(player.queue) for player in treatment.players.values()}) == len(ports)


def test_invalid_ports_and_empty_policy() -> None:
    for players in ({}, {3: None}, {True: None}):
        with pytest.raises(ValueError, match="subset"):
            SelfPlayPolicy(players)  # type: ignore[arg-type]


def test_match_modes() -> None:
    matchup, ports = match_setup(Settings())
    assert ports == (2,)
    assert matchup.players[0].uses_adapter
    assert not matchup.players[1].uses_adapter
    matchup, ports = match_setup(Settings(mode="watch"))
    assert ports == (1, 2)
    assert not any(player.uses_adapter for player in matchup.players)


def test_settings_paths_with_spaces(tmp_path: Path) -> None:
    path = tmp_path / "HAL Play/settings.json"
    settings = Settings(
        "/Applications/Slippi Dolphin.app", "/games/Super Smash Bros Melee.iso", "watch", "FALCO", "DREAMLAND"
    )
    save_settings(path, settings)
    assert load_settings(path) == settings
    assert load_settings(tmp_path / "absent") == Settings()
    path.write_text('{"version": 2}')
    with pytest.raises(ValueError):
        load_settings(path)


def test_slippi_app_bundle_with_spaces(tmp_path: Path) -> None:
    import plistlib

    app = tmp_path / "Slippi Dolphin.app"
    executable = app / "Contents/MacOS/Slippi Dolphin"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"test")
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable": executable.name}))
    assert resolve_slippi(app) == executable
    assert resolve_slippi(executable) == executable


def test_mac_launch_uses_selected_executable_without_linux_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[list[str]] = []

    def popen(command: list[str], *_args: object, **kwargs: object) -> object:
        assert kwargs["start_new_session"] is True
        commands.append(command)
        return object()

    monkeypatch.setattr(session_module.sys, "platform", "darwin")
    monkeypatch.setattr(session_module, "_PARENT_BOUND_POPEN_ORIGINAL", popen)
    monkeypatch.setattr(session_module, "_PARENT_BOUND_DOLPHIN_BATCH", True)
    session_module._spawn_parent_bound(
        ["/Applications/Slippi Dolphin.app/Contents/MacOS/Slippi Dolphin", "-e", "/games/Melee disc.iso"]
    )
    assert commands == [
        ["/Applications/Slippi Dolphin.app/Contents/MacOS/Slippi Dolphin", "-b", "-e", "/games/Melee disc.iso"]
    ]


def test_process_stop_cleans_separate_dolphin_group_and_can_restart(tmp_path: Path) -> None:
    # Use real process groups to check the bounded fallback after a stuck worker.
    process = MatchProcess()
    for attempt in range(2):
        output = tmp_path / f"match with spaces {attempt}"
        output.mkdir()
        dolphin = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        worker = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('ready',flush=True); time.sleep(60)",
            ],
            start_new_session=True,
            stdout=subprocess.PIPE,
        )
        assert worker.stdout is not None
        assert worker.stdout.readline() == b"ready\n"
        process.process, process.output = worker, output
        (output / "dolphin.pid").write_text(str(dolphin.pid))
        try:
            process.stop()
            process.stopping_at = time.monotonic() - 4
            assert process.poll() is not None
            assert dolphin.wait(timeout=2) == -signal.SIGKILL
            assert process.process is None
        finally:
            for child in (worker, dolphin):
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=2)


@pytest.mark.parametrize("ports", [(1,), (2,), (1, 2)])
def test_local_batch_pipeline_preserves_actions_across_handoffs_and_resets(ports: tuple[int, ...]) -> None:
    import torch

    from hal.eval.self_play_checkpoint import EvaluationCheckpoint
    from hal.play.inference import LocalPolicy

    torch.set_num_threads(1)
    model = small_model("bf16").requires_grad_(False)
    statistics = stats()
    checkpoint = EvaluationCheckpoint(model, statistics, "a" * 64, "b" * 64, {})
    control = SelfPlayPolicy(
        {
            port: SelfPlayPlayer(model, statistics, PlayerCondition(), port=port, seed=17, logical_player=port - 1)
            for port in ports
        }
    )
    policy = LocalPolicy(checkpoint, ports, seed=17, backend="cpu")
    try:
        policy.warmup()
        for at in range(274):
            observations = {Slot(0, port): [row(at, reset=at == 267)] for port in ports}
            expected = control.plan_rows(observations)
            actual = policy.plan_rows(observations)
            for slot in observations:
                np.testing.assert_array_equal(actual[slot], expected[slot])
    finally:
        policy.close()


@pytest.mark.parametrize("delay", [8, 18])
@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_due_actions_can_be_submitted_before_inference(backend: str, delay: int) -> None:
    import torch

    from hal.eval.self_play_checkpoint import EvaluationCheckpoint
    from hal.play.inference import LocalPolicy

    if backend == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS requires an Apple Silicon Mac")
    torch.set_num_threads(1)
    torch.manual_seed(19)
    model = small_model("bf16", max_delay=21).requires_grad_(False)
    statistics = stats()
    control = SelfPlayPolicy(
        {
            port: SelfPlayPlayer(
                model, statistics, PlayerCondition(delay=delay), port=port, seed=17, logical_player=port - 1
            )
            for port in (1, 2)
        }
    )
    policy = LocalPolicy(
        EvaluationCheckpoint(model, statistics, "a" * 64, "b" * 64, {}), (1, 2), seed=17, backend=backend, delay=delay
    )  # type: ignore[arg-type]
    try:
        for at in range(264):
            current = row(at)
            flat = {
                **current.flat,
                "p1_position_x": float(np.sin(at / 7) * 12),
                "p2_position_y": float(np.cos(at / 9) * 4),
            }
            action = np.zeros(14, dtype=np.float32)
            action[:2] = [0.975, -0.3]
            current = replace(current, flat=flat, action=action)
            rows = {Slot(0, port): [current] for port in (1, 2)}
            expected = control.plan_rows(rows)
            submitted = policy.due_actions()
            actual = policy.plan_rows(rows)
            for slot in rows:
                np.testing.assert_array_equal(submitted[slot], expected[slot])
                np.testing.assert_array_equal(actual[slot], expected[slot])
    finally:
        policy.close()


def test_match_worker_cancels_after_gui_parent_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from hal.play.app import watch_parent

    canceled, finished = threading.Event(), threading.Event()
    monkeypatch.setattr(os, "getppid", lambda: 999)
    watch_parent(123, canceled, finished)
    assert canceled.is_set()


def test_parent_watcher_finishes_without_canceling() -> None:
    import threading

    from hal.play.app import watch_parent

    canceled, finished = threading.Event(), threading.Event()
    finished.set()
    watch_parent(os.getppid(), canceled, finished)
    assert not canceled.is_set()


def test_packaged_build_revision_is_validated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hal.play.build_info as build_info

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(build_info, "__file__", str(tmp_path / "build_info.py"))
    metadata = tmp_path / "build-info.json"
    metadata.write_text(json.dumps({"format": "hal.play.build.v1", "source_revision": SOURCE_SHA}))
    assert build_info.source_revision() == SOURCE_SHA
    for invalid in (
        {"format": "future", "source_revision": SOURCE_SHA},
        {"format": "hal.play.build.v1", "source_revision": "invalid"},
    ):
        metadata.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            build_info.source_revision()


def test_local_game_speed_preserves_gecko_codes(tmp_path: Path) -> None:
    game = tmp_path / "GALE01r2.ini"
    codes = "[Gecko]\n$Example 100%\n01234567 00000000\n01234567 00000000\n"
    game.write_text(codes)
    session_module.set_unlimited_game_speed(game)
    assert game.read_text() == codes + "\n[Core]\nEmulationSpeed = 0.0\n"
    with pytest.raises(ValueError, match="Core section"):
        session_module.set_unlimited_game_speed(game)


def test_u3584_selection_and_actor_pin(tmp_path: Path) -> None:
    from hal.play.app import bundled_manifest
    from hal.play.checkpoint import checkpoint_kind

    path = tmp_path / "settings.json"
    save_settings(path, Settings(model="u3584", o59_timing="2/1"))
    assert load_settings(path).timing == (18, 4)
    actor = bundled_manifest("u3584")
    assert actor.parts[-2:] == ("u3584", "actor.pt")
    assert checkpoint_kind(actor) == "u3584"
    other = tmp_path / actor.name
    other.write_bytes(b"different U3584 branch")
    with pytest.raises(ValueError, match="unexpected U3584 actor"):
        verified_checkpoint(other)


def test_v4_depth_zero_scalar_actor_preserves_the_policy(tmp_path: Path) -> None:
    import torch

    from hal.eval.self_play_checkpoint import load_evaluation_checkpoint

    manifest = published(tmp_path)
    source = verified_checkpoint(manifest)
    actor = next(tmp_path.glob("*.actor.pt"))
    data = torch.load(actor, weights_only=True)
    data.update(format="hal.o65.evaluation.v4", critic_kind="residual_scalar", critic_depth=0)
    data["model"] = {k.replace("critic_residual.", "critic."): v for k, v in data["model"].items()}
    target = tmp_path / "v4.pt"
    torch.save(data, target)
    loaded = load_evaluation_checkpoint(target, device=torch.device("cpu"))
    assert loaded.policy_sha256 == source.policy_sha256
    torch.testing.assert_close(loaded.model.state_dict(), source.model.state_dict(), rtol=0, atol=0)
    for key, value in (("critic_kind", "hl_gauss"), ("critic_depth", 1), ("critic_depth", False)):
        torch.save(data | {key: value}, target)
        with pytest.raises(ValueError, match="unsupported v4 critic"):
            load_evaluation_checkpoint(target, device=torch.device("cpu"))
    data["model"]["critic_residual.residual.down.bias"] = data["model"]["critic.residual.down.bias"]
    torch.save(data, target)
    with pytest.raises(ValueError, match="invalid v4 critic"):
        load_evaluation_checkpoint(target, device=torch.device("cpu"))


@pytest.mark.parametrize("interval", [1, 2, 3, 4])
def test_u3584_interval_is_independent_of_059(tmp_path: Path, interval: int) -> None:
    path = tmp_path / "settings.json"
    save_settings(path, Settings(model="u3584", u3584_replan=interval, o59_timing="3/3"))
    loaded = load_settings(path)
    assert loaded.timing == (18, interval)
    assert replace(loaded, model="o59").timing == (3, 3)


@pytest.mark.parametrize("interval", [0, 5, True, 1.5, "2"])
def test_u3584_rejects_invalid_interval(tmp_path: Path, interval: object) -> None:
    path = tmp_path / "settings.json"
    save_settings(path, Settings())
    path.write_text(json.dumps(json.loads(path.read_text()) | {"u3584_replan": interval}))
    with pytest.raises(ValueError, match="replan interval"):
        load_settings(path)


@pytest.mark.parametrize("linked", [False, True])
def test_mlx_shader_beside_resolved_library(tmp_path: Path, linked: bool) -> None:
    from hal.play.build_info import verify_mlx_layout

    contents = tmp_path / "Contents"
    root = contents / "Frameworks"
    nested = root / "mlx/lib"
    nested.mkdir(parents=True)
    (contents / "Resources").mkdir()
    (contents / "Resources/mlx.metallib").touch()
    (root / "mlx.metallib").symlink_to("../Resources/mlx.metallib")
    (nested / "libmlx.dylib").touch()
    if linked:
        (root / "libmlx.dylib").symlink_to("mlx/lib/libmlx.dylib")
    else:
        (root / "libmlx.dylib").touch()
    with pytest.raises(ValueError, match="mlx/lib/mlx.metallib"):
        verify_mlx_layout(tmp_path)
    (nested / "mlx.metallib").symlink_to("../../mlx.metallib")
    verify_mlx_layout(tmp_path)
