import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from test_o65_evaluation import row
from test_o65_evaluation import small_model
from test_o65_evaluation import stats

from hal.eval.self_play_checkpoint import PROXY_SHA256
from hal.eval.self_play_checkpoint import EvaluationCheckpoint
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint
from hal.eval.self_play_checkpoint import save_evaluation_checkpoint
from hal.eval.self_play_checkpoint import sha256
from hal.inference.kv_cache import KVCache
from hal.inference.kv_cache import forward_tokens_with_kv_cache
from hal.play.conditioning import Conditioning
from hal.play.conditioning import LiveConditioning
from hal.play.conditioning import write_conditioning
from hal.play.inference import DynamicConditioner
from hal.play.inference import LocalDecoder
from hal.play.inference import LocalPolicy
from hal.play.reference import REFERENCE_FORMAT
from hal.play.reference import STATISTICS_SHA256
from hal.play.reference import load_reference
from hal.play.settings import Settings
from hal.play.settings import load_settings
from hal.play.settings import save_settings
from hal.sim.rollout import Slot


@pytest.mark.parametrize("values", [(0, 0.95), (101, 0.95), (1, 0.099), (1, 1), (float("nan"), 0.5), (True, 0.95)])
def test_conditioning_rejects_invalid_values(values: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        Conditioning(*values)


def test_live_controls_reject_rotation_errors_and_preserve_last_applied_revision(tmp_path: Path) -> None:
    path = tmp_path / "live controls.json"
    initial = Conditioning()
    controls = LiveConditioning(path, initial)
    with pytest.raises(FileNotFoundError):
        controls.read()
    write_conditioning(path, initial, 0)
    assert controls.read().values == initial
    assert controls.read() is None
    changed = Conditioning(10, 0.4)
    write_conditioning(path, changed, 1)
    assert controls.read().values == changed
    write_conditioning(path, initial, 0)
    with pytest.raises(ValueError, match="backward"):
        controls.read()
    write_conditioning(path, initial, 1)
    with pytest.raises(ValueError, match="changed values"):
        controls.read()
    path.write_text("{")
    with pytest.raises(ValueError):
        controls.read()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        controls.read()


def test_settings_migrate_then_preserve_selected_model_and_live_values(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    old = asdict(Settings())
    for name in (
        "u3584_replan",
        "uncapped",
        "player1_identity",
        "player2_identity",
        "o59_timing",
        "model",
        "lambda_value",
        "percentile",
        "player1_character",
        "player1_sd_stocks",
        "player2_sd_stocks",
    ):
        old.pop(name)
    path.write_text(json.dumps({"version": 1, **old}))
    assert load_settings(path) == Settings()
    changed = Settings(model="pi_ref", lambda_value=0.2, percentile=0.7)
    save_settings(path, changed)
    assert load_settings(path) == changed
    raw = json.loads(path.read_text())
    raw["percentile"] = True
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_settings(path)


@torch.inference_mode()
def test_dynamic_conditioner_preserves_bf16_modulation_and_responds_to_live_values() -> None:
    torch.manual_seed(31)
    source = small_model("bf16").temporal.return_conditioner
    for parameter in source.parameters():
        parameter.normal_(std=0.3)
    adapted = DynamicConditioner(source)
    first = None
    for lam, u in ((0.01, 0.1), (1, 0.95), (100, 0.999)):
        condition = source.ranges.normalize(
            torch.full((2,), np.log(lam)), torch.full((2,), 8), torch.full((2,), 4), percentile=torch.full((2,), u)
        )
        returns = condition[:, 3] * 120
        present = torch.tensor([True, False])
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            expected = source(returns, present, condition)
            actual = adapted(returns, present, condition)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        if first is None:
            first = actual
        else:
            assert any(not torch.equal(a, b) for a, b in zip(first, actual, strict=True))


@torch.inference_mode()
def test_frozen_decoder_reads_new_conditioning_and_keeps_pending_actions() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(32)
    model = small_model("bf16").requires_grad_(False)
    for parameter in model.temporal.return_conditioner.parameters():
        parameter.normal_(std=0.3)
    checkpoint = EvaluationCheckpoint(model, stats(), "a" * 64, "b" * 64, {})
    policy = LocalPolicy(checkpoint, (1, 2), seed=17, backend="cpu")
    decoder = LocalDecoder(model, 2)
    cache = KVCache(model, 4, torch.device("cpu"), batch_size=2)
    hidden = forward_tokens_with_kv_cache(model, torch.randn(2, 1, 16), cache)
    args = (
        hidden,
        torch.zeros(2, 4, dtype=torch.long),
        torch.zeros(2, 8, 4, dtype=torch.long),
        torch.rand(4, 4, 2),
        cache.history,
        cache.positions,
        cache.next_position - 1,
    )
    try:
        for lam, u in ((0.01, 0.1), (1, 0.95), (100, 0.999)):
            inputs = (*args, torch.full((2,), np.log(lam), dtype=torch.float32), torch.full((2,), u))
            torch.testing.assert_close(policy.decode(*inputs), decoder(*inputs), rtol=0, atol=0)
        for at in range(5):
            policy.plan_rows({Slot(0, p): [row(at)] for p in (1, 2)})
        actions = policy.queue.copy()
        positions = policy.cache.positions.clone()
        frame = policy.frame
        policy.set_conditioning(Conditioning(0.1, 0.6))
        assert policy.frame == frame
        np.testing.assert_array_equal(policy.queue, actions)
        torch.testing.assert_close(policy.cache.positions, positions, rtol=0, atol=0)
    finally:
        policy.close()


def reference_manifest(root: Path) -> Path:
    model = small_model("bf16").requires_grad_(False)
    actor = root / "actor.pt"
    save_evaluation_checkpoint(
        actor,
        model,
        stats(),
        provenance={
            "reference_sha256": PROXY_SHA256,
            "statistics_sha256": STATISTICS_SHA256,
            "git_sha": "a" * 40,
            "update": 16384,
            "data_manifests": {"training": "b" * 64},
        },
    )
    digest = sha256(actor)
    actor = actor.rename(root / f"{digest}.actor.pt")
    checkpoint = load_evaluation_checkpoint(actor, device=torch.device("cpu"))
    manifest = root / "reference.json"
    manifest.write_text(
        json.dumps(
            {
                "format": REFERENCE_FORMAT,
                "reference_sha256": PROXY_SHA256,
                "statistics_sha256": STATISTICS_SHA256,
                "actor_sha256": digest,
                "actor": actor.name,
                "policy_sha256": checkpoint.policy_sha256,
            }
        )
    )
    return manifest


def test_reference_manifest_validates_exported_identity(tmp_path: Path) -> None:
    manifest = reference_manifest(tmp_path)
    assert load_reference(manifest).provenance["reference_sha256"] == PROXY_SHA256
    raw = json.loads(manifest.read_text())
    (tmp_path / raw["actor"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_reference(manifest)


@pytest.mark.parametrize(
    "field,value",
    [
        ("format", "unknown"),
        ("reference_sha256", "a" * 64),
        ("statistics_sha256", "b" * 64),
        ("actor", "../actor.pt"),
        ("policy_sha256", "c" * 64),
    ],
)
def test_reference_manifest_rejects_mismatches(tmp_path: Path, field: str, value: str) -> None:
    manifest = reference_manifest(tmp_path)
    raw = json.loads(manifest.read_text())
    raw[field] = value
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        load_reference(manifest)


@pytest.mark.integration
@torch.inference_mode()
def test_exact_pretrained_export_preserves_weights_and_conditioning() -> None:
    import os

    source_value = os.environ.get("HAL_PLAY_REFERENCE_SOURCE")
    manifest_value = os.environ.get("HAL_PLAY_REFERENCE_MANIFEST")
    if not source_value or not manifest_value:
        pytest.fail("set HAL_PLAY_REFERENCE_SOURCE and HAL_PLAY_REFERENCE_MANIFEST to the verified pretrained pair")
    source = Path(source_value)
    assert sha256(source) == PROXY_SHA256
    raw = torch.load(source, map_location="cpu", weights_only=False)
    exported = load_reference(Path(manifest_value))
    state = exported.model.state_dict()
    for name, original in raw["model"].items():
        actual = state[name]
        if name == "temporal.return_conditioner.embedding.weight":
            torch.testing.assert_close(actual[:, :1], original, rtol=0, atol=0)
            assert not bool(actual[:, 1:].count_nonzero())
        else:
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
    model = exported.model
    values = []
    for lam, u in ((0.01, 0.95), (100.0, 0.95), (1.0, 0.1)):
        condition = model.ranges.normalize(
            torch.tensor([np.log(lam)], dtype=torch.float32),
            torch.tensor([8]),
            torch.tensor([4]),
            percentile=torch.tensor([u]),
        )
        with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
            values.append(
                model.temporal.return_conditioner(condition[:, 3] * 120, torch.ones(1, dtype=torch.bool), condition)
            )
    for a, b in zip(values[0], values[1], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert any(not torch.equal(a, b) for a, b in zip(values[0], values[2], strict=True))


def test_in_progress_decode_keeps_its_original_conditioning(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from hal.models.attention import KVMemory

    torch.set_num_threads(1)
    model = small_model("bf16").requires_grad_(False)
    policy = LocalPolicy(EvaluationCheckpoint(model, stats(), "a" * 64, "b" * 64, {}), (2,), seed=17, backend="cpu")
    entered, release = threading.Event(), threading.Event()
    received: list[tuple[float, float]] = []
    original = policy._decode

    def blocked(
        hidden: torch.Tensor,
        observed: torch.Tensor,
        queue: torch.Tensor,
        memory: KVMemory,
        uniforms: torch.Tensor,
        log_lambda: torch.Tensor,
        percentile: torch.Tensor,
    ) -> np.ndarray:
        entered.set()
        assert release.wait(5)
        received.append((float(log_lambda[0]), float(percentile[0])))
        return original(hidden, observed, queue, memory, uniforms, log_lambda, percentile)

    monkeypatch.setattr(policy, "_decode", blocked)
    try:
        policy.plan_rows({Slot(0, 2): [row(0)]})
        assert entered.wait(5)
        policy.set_conditioning(Conditioning(10, 0.2))
        release.set()
        policy._accept(wait=True)
        assert received == [pytest.approx((0, 0.95))]
    finally:
        release.set()
        policy.close()
