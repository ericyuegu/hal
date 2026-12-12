"""Focused regression tests for O65 RL math, precision, league, rollout, eval, and tooling fixes."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
import tyro
from test_065_loop import PROVENANCE
from test_065_loop import exp
from test_065_loop import trainer
from test_o65_evaluation import Slot
from test_o65_evaluation import small_model
from test_o65_evaluation import stats
from test_o65_exploiters import exploiter_trainer
from test_o65_fixed_layout import fixed_trainer
from test_o65_modal import launcher
from test_self_play_model import model as make_small_self_play_model

from hal.data.policy_world_schema import POLICY_WORLD_SCHEMA_VERSION
from hal.data.schema import SCHEMA_VERSION
from hal.eval.batched_self_play import BatchedSelfPlayModel
from hal.eval.batched_self_play import EvaluationStream
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint
from hal.eval.self_play_policy import PlayerCondition
from hal.inference.kv_cache import KVCachePool
from hal.inference.kv_cache import forward_tokens_with_kv_cache
from hal.models.action_sequence import ActionSequenceTransformer
from hal.models.replay_actor import ActorTargets
from hal.models.replay_actor import actor_loss
from hal.models.replay_actor import validate_actor_targets
from hal.models.self_play import VALUE_MAX
from hal.models.self_play import VALUE_MIN
from hal.models.self_play import value_centers
from hal.models.self_play import value_mean
from hal.models.self_play import value_targets
from hal.models.window_replay import ReplayCriticFeatures
from hal.models.window_replay import ReplayOutput
from hal.sim import native
from hal.sim.native_shard import NativeShard
from hal.training import self_play_publication
from hal.wire import ACTION_DIM


def _load_script(name: str, relative: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_verify_checkpoint_resume_catches_deterministic_restore_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deterministic bug triggered only after restore must fail verify_checkpoint_resume."""
    from experiments.o65 import checkpoint as checkpoint_module

    run = trainer(groups=1)
    run.run_update()

    # Simulate a deterministic post-restore bug that corrupts the next update's actor step
    # (for example, mismatched restored state not hashed in boundary) while both restored runs
    # agree with each other. The old tautological verifier passed this silently.
    is_restored = False
    original_restore = checkpoint_module.restore_checkpoint
    original_run_update = run.run_update

    def restore_and_flag(target: Any, manifest: Path, provenance: dict[str, str]) -> None:
        nonlocal is_restored
        original_restore(target, manifest, provenance)
        is_restored = True

    def drifted_update() -> Any:
        result = original_run_update()
        if is_restored:
            with torch.no_grad():
                run.policy.model.logits.add_(0.25)
        return result

    monkeypatch.setattr(checkpoint_module, "restore_checkpoint", restore_and_flag)
    monkeypatch.setattr(run, "run_update", drifted_update)

    with pytest.raises(ValueError, match="exceeded measured update noise"):
        exp.verify_checkpoint_resume(run, tmp_path, PROVENANCE)
    report = json.loads((tmp_path / "resume-check.json").read_text())
    assert report["format"] == "hal.o65.resume-check.v6"
    assert report["passed"] is False
    assert report["comparisons"]["model/logits"]["control_spread"] == pytest.approx(0.0, abs=1e-6)
    assert report["comparisons"]["model/logits"]["error"] == pytest.approx(0.25, abs=1e-5)


def test_log_space_kl_handles_extreme_negative_logits_without_underflow() -> None:
    """Logits <= -104 underflow FP32 exp() to 0, but exact log-space KL stays finite with finite grads."""
    logits = torch.tensor([[[[0.0, -130.0, -140.0]]]], dtype=torch.float32, requires_grad=True)
    ref_logits = torch.tensor([[[[0.0, -125.0, -135.0]]]], dtype=torch.float32)
    log_p = logits.log_softmax(-1)
    log_q = ref_logits.log_softmax(-1)

    kl = exp.categorical_kl(log_p, log_q)
    assert bool(torch.isfinite(kl).all())
    assert float(kl.detach()) >= 0.0

    # Build a 1x1 window ReplayOutput with 4 controller groups using extreme negative logits.
    log_dists = tuple(log_p.expand(1, 1, 4, 3) for _ in range(4))
    ref_log_dists = tuple(log_q.expand(1, 1, 4, 3) for _ in range(4))
    log_probs = torch.zeros(1, 1, 16, dtype=torch.float32) + log_p[..., 0].reshape(1, 1, 1)
    mask = torch.ones(1, 1, 16, dtype=torch.bool)
    features = ReplayCriticFeatures(
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 4),
        torch.zeros(1, 1, 4),
        torch.zeros(1, 1, 1, 4, dtype=torch.long),
        torch.zeros(1, 1, dtype=torch.long),
    )
    output = ReplayOutput(log_probs, log_dists, mask, features)
    targets = ActorTargets(
        log_probs.detach().clone(),
        torch.ones(1, 1),
        torch.ones(1, 1, dtype=torch.bool),
        torch.full((1, 1), 2.0),
        (),
        torch.tensor(0.0),
        torch.tensor(1.0),
        torch.tensor(1.0),
        torch.zeros(1, 1),
        torch.tensor(0.0),
        opponent_weights_WK=torch.ones(1, 1),
        reference_log_distributions=ref_log_dists,
    )
    validate_actor_targets(output, targets)
    result = actor_loss(output, None, targets)
    assert bool(torch.isfinite(result.loss)) and bool(torch.isfinite(result.kl_loss))
    result.loss.backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())


def test_actor_loss_scales_both_ppo_and_direct_kl_by_opponent_weights() -> None:
    """Scaling opponent_weights_WK must scale both PPO surrogate and direct KL equally."""
    logits = torch.tensor([[[[0.4, -0.4]]]], dtype=torch.float32)
    ref_logits = torch.tensor([[[[-0.2, 0.2]]]], dtype=torch.float32)
    log_p = logits.log_softmax(-1).expand(2, 1, 4, 2)
    log_q = ref_logits.log_softmax(-1).expand(2, 1, 4, 2)
    log_probs = log_p[..., 0].repeat_interleave(4, -1)
    mask = torch.ones(2, 1, 16, dtype=torch.bool)
    features = ReplayCriticFeatures(
        torch.zeros(2, 1, 1),
        torch.zeros(2, 1, 1),
        torch.zeros(2, 1, 4),
        torch.zeros(2, 1, 4),
        torch.zeros(2, 1, 1, 4, dtype=torch.long),
        torch.zeros(2, 1, dtype=torch.long),
    )
    output = ReplayOutput(log_probs, tuple(log_p for _ in range(4)), mask, features)

    def evaluate(weight: float) -> Any:
        targets = ActorTargets(
            log_probs.detach() - 0.05,
            torch.tensor([[1.5], [0.5]]),
            torch.ones(2, 1, dtype=torch.bool),
            torch.full((2, 1), 3.0),
            (),
            torch.tensor(0.0),
            torch.tensor(1.0),
            torch.tensor(2.0),
            torch.zeros(2, 1),
            torch.tensor(0.0),
            opponent_weights_WK=torch.full((2, 1), weight),
            reference_log_distributions=tuple(log_q for _ in range(4)),
        )
        validate_actor_targets(output, targets)
        return actor_loss(output, None, targets)

    base = evaluate(1.0)
    scaled = evaluate(1.75)
    torch.testing.assert_close(scaled.policy_loss, base.policy_loss * 1.75)
    torch.testing.assert_close(scaled.kl_loss, base.kl_loss * 1.75)
    torch.testing.assert_close(scaled.policy_loss / scaled.kl_loss, base.policy_loss / base.kl_loss)


def test_hl_gauss_widened_support_preserves_zero_init_mean_and_covers_high_lambda_returns() -> None:
    """Symmetric [-2400, 2400] avoids clipping at -1800 while keeping zero-logit mean at 0."""
    assert VALUE_MIN == -2400.0 and VALUE_MAX == 2400.0
    zero_logits = torch.zeros(3, 120)
    torch.testing.assert_close(value_mean(zero_logits), torch.zeros(3), rtol=0, atol=1e-4)
    deep_negative = torch.tensor([-1800.0, -1000.0, 900.0])
    means = (value_targets(deep_negative) * value_centers(deep_negative.device)).sum(-1)
    torch.testing.assert_close(means, deep_negative, rtol=0, atol=2e-3)


def test_match_tracer_records_shaped_decision_frame_rewards(tmp_path: Path) -> None:
    """MatchTracer must record shaped training_frame_rewards rather than raw unshaped simulator rewards."""
    run = fixed_trainer(length=32)
    run.config = dataclasses.replace(run.config, damage_reward=0.25)
    tracer = exp.MatchTracer(run.engine, 1, tmp_path, {"train": {"damage_reward": 0.25}})
    run.engine.match_tracer = tracer

    # Run two updates so the traced match starts post-reset and completes.
    for _ in range(2):
        batch, _ = run.run_update()
    rows = batch.rollout.ids
    expected_rewards = exp.training_frame_rewards(batch.rollout.table, rows, damage_weight=0.25)
    traced_match = tracer.matches[0]
    row_match = batch.rollout.table.integers[rows, exp.MATCH]
    traced_mask = row_match == traced_match
    assert bool(traced_mask.any())

    traced_files = list(tmp_path.glob("*.npz"))
    if traced_files:
        with np.load(traced_files[0], allow_pickle=False) as archive:
            recorded = archive["decision_frame_rewards"]
        assert recorded.shape[0] > 0 and recorded.shape[1] == 4
    else:
        recording = tracer.recordings[traced_match]
        recorded = np.asarray([entry["frame_rewards"] for entry in recording.decisions], dtype=np.float32)
        assert recorded.shape[0] > 0
    # Verify recorded rewards match the shaped training_frame_rewards rather than raw stock-only rewards.
    recording_entries = tracer.recordings[traced_match].decisions if traced_match in tracer.recordings else []
    if recording_entries:
        traced_rows = [int(row) for row in rows[traced_mask].tolist()]
        assert len(traced_rows) > 0
        np.testing.assert_allclose(
            np.asarray([entry["frame_rewards"] for entry in recording_entries[-len(traced_rows) :]], dtype=np.float32),
            expected_rewards[traced_mask].cpu().numpy(),
            rtol=0,
            atol=1e-6,
        )


def test_native_shard_close_unblocks_pending_ready_future() -> None:
    """NativeShard.close() must fail any unresolved ready Future instead of deadlocking."""
    shard = object.__new__(NativeShard)
    shard._pending_lock = threading.Lock()
    shard._pending_ready = set()
    shard._closed = False
    shard._executor = ThreadPoolExecutor(max_workers=1)
    closed_called = threading.Event()

    class DummyBatch:
        def close(self) -> None:
            closed_called.set()

    shard._batch = DummyBatch()  # type: ignore[assignment]
    ready: Future[None] = Future()
    started = threading.Event()
    with shard._pending_lock:
        shard._pending_ready.add(ready)

    def blocked_step() -> None:
        started.set()
        with contextlib.suppress(RuntimeError):
            ready.result()

    step_future = shard._executor.submit(blocked_step)
    assert started.wait(timeout=5)
    shard.close()
    assert ready.done() and closed_called.is_set() and step_future.done()
    with pytest.raises(RuntimeError, match="closed"):
        ready.result()


def test_evaluation_checkpoint_rejects_incomplete_o63_architecture(tmp_path: Path) -> None:
    """O63 BC loader must reject architecture dicts missing required fields."""
    base = small_model()
    bc = ActionSequenceTransformer(base.cfg)
    path = tmp_path / "incomplete_bc.pt"
    torch.save(
        {
            "cfg": {
                "experiment_id": "063_percentile_conditioning_v1",
                "checkpoint_format_version": 5,
                "mds_schema_version": SCHEMA_VERSION,
                "policy_world_schema_version": POLICY_WORLD_SCHEMA_VERSION,
                "return_conditioning": True,
                "architecture": {"d_model": 256},  # missing required keys
                "source_names": ["ranked-anonymized-1"],
            },
            "step": 0,
            "provenance": {"git_sha": "a" * 40, "source_manifest_sha256": {"ranked": "b" * 64}},
            "model": bc.state_dict(),
        },
        path,
    )
    with pytest.raises(ValueError, match="architecture differs"):
        load_evaluation_checkpoint(path, device=torch.device("cpu"))


def test_publication_reuploads_on_prefix_change_and_defers_local_manifest_on_r2_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing r2_prefix must re-upload existing blobs; R2 errors must not advance local publication.json."""
    source, destination = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    (source / "pilot-identity.json").write_text('{"id": 1}')

    uploads: list[tuple[str, str]] = []
    fail_on_key: str | None = None

    class FakeClient:
        def upload_file(self, filename: str, bucket: str, key: str) -> None:
            if fail_on_key is not None and key.endswith(fail_on_key):
                raise OSError("synthetic R2 failure")
            uploads.append((bucket, key))

        def put_object(self, *, Bucket: str, Key: str, Body: bytes, ContentType: str) -> None:
            if fail_on_key is not None and Key.endswith(fail_on_key):
                raise OSError("synthetic R2 failure")
            uploads.append((Bucket, Key))

    monkeypatch.setattr(self_play_publication.r2, "client", lambda **_: FakeClient())
    monkeypatch.setattr(self_play_publication.r2, "bucket", lambda: "bucket-a")
    monkeypatch.setattr(self_play_publication.modal.Volume, "from_name", Mock(return_value=Mock()))

    args_a = self_play_publication.Args(source, destination, "vol", "o65/pilot-results/run-a")
    self_play_publication.publish(args_a)
    assert len(uploads) == 2
    assert json.loads((destination / "publication.json").read_text())["r2_prefix"] == "o65/pilot-results/run-a"

    # Same prefix & bucket skips unchanged blob (only uploads manifest).
    uploads.clear()
    self_play_publication.publish(args_a)
    assert len(uploads) == 1 and uploads[0][1].endswith("publication.json")

    # Different prefix must re-upload the unchanged blob AND the manifest.
    uploads.clear()
    args_b = self_play_publication.Args(source, destination, "vol", "o65/pilot-results/run-b")
    self_play_publication.publish(args_b)
    assert len(uploads) == 2
    assert json.loads((destination / "publication.json").read_text())["r2_prefix"] == "o65/pilot-results/run-b"

    # If R2 upload fails for publication.json under run-c, local publication.json stays at run-b.
    fail_on_key = "publication.json"
    args_c = self_play_publication.Args(source, destination, "vol", "o65/pilot-results/run-c")
    with pytest.raises(OSError, match="synthetic R2 failure"):
        self_play_publication.publish(args_c)
    assert json.loads((destination / "publication.json").read_text())["r2_prefix"] == "o65/pilot-results/run-b"


def test_rotate_league_skips_final_warmup_update_and_rotates_on_ppo_interval() -> None:
    """With warmup=2 and snapshot_interval=2, update 2 (end of warmup) must not rotate; update 4 must."""
    run = fixed_trainer(warmup=2)
    run.config = dataclasses.replace(run.config, snapshot_interval=2)
    run.engine.sampler.config = dataclasses.replace(run.engine.sampler.config, lambda_max=100)
    run.engine.sampler.lambda_max = 100

    # Update 1 & 2: warmup. No league rotation should occur on update 2.
    _, m1 = run.run_update()
    _, m2 = run.run_update()
    assert m1["train/warming"] == 1.0 and m2["train/warming"] == 0.0
    assert len(run.league) == 1  # only pi_ref

    # Update 3: PPO update 1 (not a multiple of 2). Still no rotation.
    run.run_update()
    assert len(run.league) == 1

    # Update 4: PPO update 2 (multiple of 2). Rotates!
    run.run_update()
    assert len(run.league) == 2 and run.league[-1].update == 4


def test_prestart_exploiter_slot_tracks_pi_ref_stock_share_and_weight() -> None:
    """Before Exploiter B starts (stagger > 0), slot 2 holds pi_ref and must credit/weight entry 0."""
    run = exploiter_trainer(warmup=0, stagger=8)
    assert run.exploiters[0].owner == 1 and run.exploiters[1].owner == 2
    assert not run.exploiters[1].started
    run.league_stock_shares[0] = 0.75
    weights = run.opponent_weights()
    # Slot 0 is pi_ref (share 0.75 -> weight 0.5). Pre-start slot 2 also plays pi_ref -> same weight 0.5!
    assert float(weights[0]) == pytest.approx(0.5)
    assert float(weights[2]) == pytest.approx(0.5)


def test_place_windows_does_not_stratify_even_steps_by_block_parity() -> None:
    """With an even number of steps, place_windows must shuffle blocks across steps rather than alternating parity."""
    run = fixed_trainer(length=1000000)
    prepared = run.prepare(run.engine.collect(0))
    source = prepared.windows
    # Create 32 synthetic windows from one match with sequential block IDs 0..31.
    indices = torch.arange(32) % len(source.rows)
    positions = torch.arange(64)[None].expand(len(source.rows), -1)
    batch = source.take(indices, positions, torch.ones(32, dtype=torch.bool))
    meta = batch.metadata.clone()
    meta[..., exp.MATCH] = 0
    meta[..., exp.BLOCK] = torch.arange(32)[:, None] * 128
    batch = dataclasses.replace(batch, metadata=meta)

    placement = exp.place_windows(batch, exp.CounterRng(123), 7, 4, 16, separate_matches=False)
    assert placement.windows.shape == (2, 16)
    step0_parities = set((placement.windows[0] % 2).tolist())
    step1_parities = set((placement.windows[1] % 2).tolist())
    assert step0_parities == {0, 1} and step1_parities == {0, 1}


def test_counter_rng_choice_handles_long_weight_lists_without_float_overshoot() -> None:
    """CounterRng.choice must not raise ArithmeticError when sum() exceeds naive running addition."""
    rng = exp.CounterRng(99)
    weights = tuple(0.1 + (i % 7) * 1e-6 for i in range(5000))
    for draw_index in range(200):
        choice = rng.choice(weights, "test", 0, 0, draw_index)
        assert 0 <= choice < len(weights)


def test_batched_self_play_accepts_late_arriving_stream_and_kv_pool_single_capacity() -> None:
    """BatchedSelfPlayModel must allow a late-arriving stream's first frame; KVCachePool supports capacity 1."""
    policy = make_small_self_play_model()
    pool = KVCachePool(policy, 1, torch.device("cpu"))
    cache = pool.gather([0], bucket=1, direct=False)
    assert cache.batch_size == 1
    forward_tokens_with_kv_cache(policy, torch.zeros(1, 1, policy.cfg.d_model), cache)
    pool.scatter([0], cache)
    assert int(pool.storage.next_position[0]) == 1

    s0 = EvaluationStream(Slot(0, 1), PlayerCondition(), 17, 0)
    s1 = EvaluationStream(Slot(1, 1), PlayerCondition(), 19, 0)
    batched = BatchedSelfPlayModel(policy, stats(), (s0, s1), compiled=False)
    records = np.zeros((2, 1, 4 * len(native.OBSERVATION_FIELDS)), dtype=np.uint8)
    actions = np.zeros((2, 1, 2, ACTION_DIM), dtype=np.float32)
    # Frame 0: only s0 present (s1 is late-arriving with frame=None).
    batched.step(records, actions, [0, None], [True, False])
    # Frame 1: s1 arrives for the first time with reset=True.
    out = batched.step(records, actions, [1, 0], [False, True])
    assert out.shape == (2, ACTION_DIM)


def test_modal_ablation_dry_run_enforces_budget_and_collect_isolates_arm_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """launch_ablation --dry-run must reject exhausted budgets; collect_ablation must isolate per-arm failures."""
    budget = tmp_path / "budget.jsonl"
    args = launcher.Args(mode="ablation", sweep="s1", output=tmp_path, timeout_seconds=9000, dry_run=True)
    # Pre-fill budget so s1 exceeds the $90 cap.
    existing = tuple(
        launcher.Request(
            f"prev-{arm.name}", "a" * 40, mode="ablation", timeout_seconds=9000, arm=arm.name, sweep="prev"
        )
        for arm in launcher.pilot.ARMS
    )
    launcher.reserve_ablation(budget, existing)
    with pytest.raises(ValueError, match="budget exhausted"):
        launcher.launch_ablation(args, budget)

    # Now test collect_ablation failure isolation with two arms.
    collect_budget = tmp_path / "collect-budget.jsonl"
    arms = (
        launcher.Request("iso-old", "a" * 40, mode="ablation", timeout_seconds=9000, arm="old", sweep="iso"),
        launcher.Request("iso-reward", "a" * 40, mode="ablation", timeout_seconds=9000, arm="reward", sweep="iso"),
    )
    launcher.reserve_ablation(collect_budget, arms)
    (tmp_path / "iso-plan.json").write_text(
        json.dumps(
            {
                "format": "hal.o65.modal-ablation-plan.v1",
                "sweep": "iso",
                "arms": [{"request": dataclasses.asdict(request)} for request in arms],
            }
        )
    )
    for request in arms:
        (tmp_path / f"{request.name}-call.json").write_text(
            json.dumps(
                {
                    "format": "hal.o65.modal-call.v1",
                    "app_id": "ap-test",
                    "call_id": "fc-" + request.name,
                    "request": dataclasses.asdict(request),
                }
            )
        )

    def from_id(call_id: str) -> Mock:
        call = Mock()
        call.get.return_value = 0
        return call

    def flaky_download(name: str, output: Path) -> None:
        if name == "iso-old":
            raise OSError("network dropped on first arm")
        directory = output / name
        directory.mkdir(exist_ok=True)
        (directory / "result.json").write_text(
            json.dumps(
                {
                    "format": launcher.RESULT_FORMAT,
                    "exit_code": 0,
                    "started_unix": 1000,
                    "finished_unix": 1500,
                    "elapsed_seconds": 500,
                }
            )
        )

    monkeypatch.setattr(launcher.modal.FunctionCall, "from_id", from_id)
    monkeypatch.setattr(launcher, "download", flaky_download)
    with pytest.raises(SystemExit, match="iso-old: collection error: network dropped"):
        launcher.collect_ablation("iso", tmp_path, collect_budget)
    # Second arm was still downloaded, checksummed, and settled despite first arm failing!
    assert (tmp_path / "iso-reward/SHA256SUMS").is_file()
    with collect_budget.open() as log:
        balances = launcher.read_ablation_budget(log)
    assert balances["iso-old"].charged is None
    assert balances["iso-reward"].charged == 860


def test_eval_o65_lambda_grid_preserves_opponent_cadence_and_delivery_verify_is_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval_o65 --lambda-grid without --cadence-grid must preserve opponent delay/replan; verify_source is read-only."""
    eval_o65 = _load_script("o65_eval_regression", "scripts/eval_o65.py")
    captured: dict[str, Any] = {}

    def fake_evaluate(*args: Any, **kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(eval_o65, "evaluate", fake_evaluate)
    parsed = tyro.cli(
        eval_o65.Args,
        args=[
            "--checkpoint",
            str(tmp_path / "a.pt"),
            "--anchors",
            str(tmp_path / "b.pt"),
            "--output",
            str(tmp_path / "out"),
            "--delay",
            "8",
            "--replan",
            "4",
            "--opponent-delay",
            "10",
            "--opponent-replan",
            "2",
            "--lambda-grid",
            "0.5",
            "2.0",
        ],
    )
    eval_o65.main(parsed)
    grid = captured["condition_grid"]
    assert len(grid) == 2
    for focal, opponent in grid:
        assert (focal.delay, focal.replan) == (8, 4)
        assert (opponent.delay, opponent.replan) == (10, 2)

    delivery = _load_script("o65_delivery_regression", "scripts/o65_delivery.py")
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    (repo / "a.c").write_text("int x = 1;\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--quiet",
            "-m",
            "init",
        ],
        check=True,
    )
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    archive = tmp_path / "source.tar"
    subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", f"--output={archive}", commit], check=True)
    digest = delivery.sha256(archive)
    mtime_before = archive.stat().st_mtime_ns
    time.sleep(0.01)
    delivery.verify_source(repo, commit, digest, archive, write_archive=False)
    assert archive.stat().st_mtime_ns == mtime_before
