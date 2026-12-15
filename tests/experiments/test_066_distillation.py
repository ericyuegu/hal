import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import torch

from hal.inference.warmup import synthetic_context
from hal.training.batches import TrainBatch
from hal.wire import ACTION_DIM

spec = importlib.util.spec_from_file_location(
    "o66", Path(__file__).resolve().parents[2] / "experiments/066_distillation.py"
)
assert spec and spec.loader
exp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = exp
spec.loader.exec_module(exp)


def test_student_contract() -> None:
    cfg = exp.TrainConfig()
    with torch.device("meta"):
        model = exp.make_model(cfg)
        assert sum(p.numel() for p in model.parameters()) == 102206077
        exp.optimizer_roles(model, cfg)
    assert cfg.train_replays == 1295370 and len(cfg.source_names) == 44
    assert cfg.max_steps == 32768 and cfg.warmup_steps == 1024
    assert exp.lr_schedule(cfg)(24575) == 1
    assert abs(exp.lr_schedule(cfg)(32767) - 1 / 170) < 1e-12


def test_masked_kl() -> None:
    t = torch.tensor([0.0, -torch.inf, 2.0], requires_grad=True)
    s = torch.tensor([1.0, -torch.inf, 0.0], requires_grad=True)
    p, q = (torch.distributions.Categorical(logits=x[[0, 2]]) for x in (t, s))
    loss = exp.forward_kl(s, t)
    torch.testing.assert_close(loss, torch.distributions.kl_divergence(p, q))
    assert exp.forward_kl(t, t) == 0
    loss.backward()
    assert t.grad is None and s.grad is not None and s.grad[1] == 0 and s.grad.isfinite().all()


def test_distill_and_live_parity() -> None:
    cfg = exp.TrainConfig(
        arch=replace(
            exp.Architecture(),
            d_model=64,
            temporal_d_model=64,
            n_heads=1,
            temporal_heads=1,
            group_head_dim=64,
            temporal_ff_dim=256,
        )
    )
    context = synthetic_context(256, 1, torch.device("cpu"))
    context.features["ego_player_id"] = torch.ones(1, 256, dtype=torch.long)
    y = torch.zeros(1, 28, ACTION_DIM)
    valid = torch.ones(1, 256, dtype=torch.bool)
    batch = exp.ReturnBatch(TrainBatch(context, y), valid.float(), valid, valid.float(), valid, valid)
    s = exp.make_model(cfg)
    t = exp.make_model(cfg).eval().requires_grad_(False)
    prefix = torch.tensor([[255]])
    loss, metrics = exp.distill(
        exp.network(s, False),
        exp.network(t, False),
        batch,
        prefix,
        torch.tensor(exp.OFFSET_LOSS_WEIGHTS),
        diagnose=True,
    )
    assert metrics["invalid_mass"] == 0 and loss.isfinite()
    loss.backward()
    assert all(p.grad is None for p in t.parameters())
    assert any(p.grad is not None for p in s.value_head.parameters())
    with torch.no_grad():
        h = s(context.features, context.ctx_pad)
        obs, target, _ = exp.prepared_targets(s, batch)
        args = (obs[:, -1:], target[:, -1:], batch.future_return[:, -1:], valid[:, -1:])
        offline = s.temporal.teacher_forced_logits(h, context.ctx_pad, prefix, *args)
        live = s.temporal.forced_stepwise_logits(h, *(x[:, 0] for x in args), ctx_pad=context.ctx_pad)
        for left, right in zip(offline, live, strict=True):
            for group in left:
                torch.testing.assert_close(left[group][:, 0], right[group], atol=2e-5, rtol=2e-5)
