import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_o65_evaluation import row
from test_o65_evaluation import small_model
from test_o65_evaluation import stats

from hal.models.action_sequence import ActionSequenceTransformer
from hal.play.conditioning import Conditioning
from hal.play.o59_checkpoint import O59Checkpoint
from hal.play.o59_checkpoint import load_o59
from hal.play.o59_inference import O59Policy
from hal.play.o59_inference import O59Step
from hal.play.o59_inference import ScalarConditioner
from hal.play.settings import Settings
from hal.play.settings import load_settings
from hal.play.settings import save_settings
from hal.sim.rollout import Slot


def checkpoint() -> O59Checkpoint:
    torch.manual_seed(81)
    cfg = replace(small_model().cfg, L_ctx=8, attn_window=8)
    model = ActionSequenceTransformer(cfg, live_horizons=(3, 4, 6, 9, 12)).eval()
    # Exercise the trained return modulation, including values changed after tracing.
    for projection in model.temporal.return_conditioner.projections:
        torch.nn.init.normal_(projection.weight, std=0.05)
    return O59Checkpoint(model, stats(), np.array([1.0, 5.0, 10.0]), "a" * 64, "b" * 64, {"update": 131072})


@pytest.mark.parametrize("timing", [(2, 1), (2, 2), (3, 3), (4, 2), (6, 3), (8, 4)])
def test_o59_settings_roundtrip_and_old_model_timing(tmp_path: Path, timing: tuple[int, int]) -> None:
    settings = Settings(model="o59", o59_timing=f"{timing[0]}/{timing[1]}")
    save_settings(tmp_path / "settings.json", settings)
    assert load_settings(tmp_path / "settings.json") == settings
    assert settings.timing == timing
    assert replace(settings, model="o65").timing == (8, 4)
    with pytest.raises(ValueError):
        Settings(model="o59", o59_timing="4/3")


@torch.inference_mode()
def test_scalar_conditioner_trace_tracks_return_and_presence() -> None:
    source = checkpoint().model.temporal.return_conditioner
    adapter = ScalarConditioner(source).eval()
    values, present = torch.tensor([1.0, 10.0]), torch.tensor([True, False])
    traced = torch.jit.trace(adapter, (values, present))
    for changed_values, changed_presence in [(values, present), (torch.tensor([20.0, -7.0]), ~present)]:
        for a, b in zip(
            source(changed_values, changed_presence), traced(changed_values, changed_presence), strict=True
        ):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("delay,replan", [(2, 1), (2, 2), (3, 3), (4, 2), (6, 3), (8, 4)])
@pytest.mark.parametrize("ports", [(2,), (1, 2)])
@torch.inference_mode()
def test_o59_trace_queue_reset_and_live_conditioning(delay: int, replan: int, ports: tuple[int, ...]) -> None:
    policy = O59Policy(checkpoint(), ports, seed=3, backend="cpu", delay=delay, replan=replan)
    try:
        policy.warmup()
        policy.set_conditioning(Conditioning(percentile=0.5))
        assert policy.return_value == 5.0
        policy.set_conditioning(Conditioning(percentile=0.9))
        assert policy.return_value == 9.0
        expected: dict[int, np.ndarray] = {}
        # Continue through multiple cache wraps before resetting the episode.
        for at in range(31):
            due = policy.due_actions()
            if at in expected:
                for i, port in enumerate(ports):
                    np.testing.assert_array_equal(due[Slot(0, port)][0], expected[at][i])
            elif at < replan - 1 + delay:
                assert all(not a.any() for a in due.values())
            observed = row(at)
            observed.flat["p1_nana_action"] = float("nan")
            policy.plan_rows({Slot(0, p): [observed] for p in ports})
            if policy.pending is not None:
                sampled = policy.pending.result()
                for offset in range(replan):
                    expected[policy.pending_start + offset] = sampled[:, offset]
        assert policy.cache.next_position.tolist() == [31 // replan * replan] * len(ports)
        snapshots = tuple(t.clone() for t in policy.cache.buffers())
        eager = O59Step(policy.model, policy.cache, policy.batch.layout, delay, replan).eval()
        expected_output = eager(*policy._arguments()).clone()
        expected_hidden = policy.cache.hidden.clone()
        for dst, src in zip(policy.cache.buffers(), snapshots, strict=True):
            dst.copy_(src)
        actual = policy.step(*policy._arguments())
        torch.testing.assert_close(actual, expected_output)
        torch.testing.assert_close(policy.cache.hidden, expected_hidden)
        policy.plan_rows({Slot(0, p): [row(0, reset=True)] for p in ports})
        assert policy.frame == 1
        if policy.pending is not None:
            policy.pending.result()
        assert policy.cache.next_position.tolist() == [int(replan == 1)] * len(ports)
        assert not policy.queue.any()
        with pytest.raises(ValueError, match="consecutive"):
            policy.plan_rows({Slot(0, p): [row(2)] for p in ports})
    finally:
        policy.close()


@pytest.mark.parametrize("delay,replan", [(2, 1), (2, 2), (3, 3), (4, 2), (6, 3), (8, 4)])
@torch.inference_mode()
def test_o59_batch_matches_independent_players(delay: int, replan: int) -> None:
    source = checkpoint()
    batched = O59Policy(copy.deepcopy(source), (1, 2), seed=13, backend="cpu", delay=delay, replan=replan)
    serial = [
        O59Policy(copy.deepcopy(source), (p,), seed=13, backend="cpu", delay=delay, replan=replan) for p in (1, 2)
    ]
    try:
        for at in range(20):
            batched.plan_rows({Slot(0, p): [row(at)] for p in (1, 2)})
            for p, policy in zip((1, 2), serial, strict=True):
                policy.plan_rows({Slot(0, p): [row(at)]})
            if batched.pending is not None:
                actual = batched.pending.result()
                expected = np.concatenate([p.pending.result() for p in serial], axis=0)
                np.testing.assert_array_equal(actual, expected)
    finally:
        batched.close()
        for policy in serial:
            policy.close()


@pytest.mark.parametrize("kind", ["missing", "corrupt", "format", "filename"])
def test_o59_rejects_invalid_inputs(tmp_path: Path, kind: str) -> None:
    import json

    manifest = tmp_path / "o59.json"
    data = {
        "format": "hal.play.o59.v1",
        "original_sha256": "52b5233ed506f59f514f7e90a6a6111206152db7413f451dc35be5c30d1e671b",
        "actor": f"{'a' * 64}.actor.pt",
        "actor_sha256": "a" * 64,
        "statistics": "statistics.json",
        "statistics_sha256": "b" * 64,
    }
    if kind == "corrupt":
        (tmp_path / data["actor"]).write_bytes(b"corrupt")
    if kind == "format":
        data["format"] = "future"
    if kind == "filename":
        data["actor"] = "../actor.pt"
    manifest.write_text(json.dumps(data))
    with pytest.raises((ValueError, FileNotFoundError)):
        load_o59(manifest)


@torch.inference_mode()
def test_rematch_matches_fresh_policy_with_pending_predictions() -> None:
    slot = Slot(0, 2)
    reused = O59Policy(checkpoint(), (2,), seed=1, backend="cpu", delay=6, replan=3)
    fresh = O59Policy(checkpoint(), (2,), seed=2, backend="cpu", delay=6, replan=3, player_ids=(1,))
    try:
        graph = reused.step
        for at in range(15):
            reused.plan_rows({slot: [row(at)]})
        assert reused.pending is not None
        reused.restart(2, (1,))
        assert reused.step is graph
        assert reused.pending is None
        assert not reused.inference_seconds
        for policy in (reused, fresh):
            policy.set_conditioning(Conditioning(percentile=0.9))
        for at in range(24):
            np.testing.assert_array_equal(reused.due_actions()[slot], fresh.due_actions()[slot])
            for policy in (reused, fresh):
                policy.plan_rows({slot: [row(at)]})
        for policy in (reused, fresh):
            policy.finish_game()
        np.testing.assert_array_equal(reused.queue, fresh.queue)
        torch.testing.assert_close(reused.cache.hidden, fresh.cache.hidden)
    finally:
        reused.close()
        fresh.close()


@pytest.mark.parametrize("backend", ["ort", "cuda", "dml"])
def test_onnx_rejects_wrong_timing_before_loading_graph(backend: str) -> None:
    with pytest.raises(ValueError, match="8/4"):
        O59Policy(checkpoint(), (2,), seed=3, backend=backend, delay=2, replan=1)


def test_planner_rejects_modified_graph_and_wrong_actor(tmp_path: Path) -> None:
    import hashlib
    import json

    from hal.play.ort import verify_graph

    graph = tmp_path / "plan.onnx"
    graph.write_bytes(b"plan")
    graph.with_suffix(".json").write_text(
        json.dumps({"format": "hal.059.plan.8.4.v1", "actor": "a" * 64, "sha256": hashlib.sha256(b"plan").hexdigest()})
    )
    verify_graph(graph, "a" * 64)
    with pytest.raises(ValueError, match="do not match"):
        verify_graph(graph, "b" * 64)
    graph.write_bytes(b"other")
    with pytest.raises(ValueError, match="do not match"):
        verify_graph(graph, "a" * 64)
