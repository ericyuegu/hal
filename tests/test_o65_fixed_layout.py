"""Fixed policy batches survive resets and in-place snapshot promotion."""

import copy
import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from test_065_loop import PROVENANCE
from test_065_loop import FakeShard
from test_065_loop import ToyPolicy
from test_065_loop import exp


def fixed_trainer(
    *, length: int = 67, groups: int = 1, initialize: bool = True, shards: int = 1, warmup: int = 0
) -> Any:
    torch.manual_seed(19)
    policy = ToyPolicy()
    config = exp.SamplerConfig((exp.IdentityCount(1, 1, 100),), (exp.Matchup((1, 1), 1),), (25,), lambda_max=0.02)
    sampling = exp.EpisodeSampler(config, exp.development_config(tuple(range(1, 13))), exp.CounterRng(65))
    pools = tuple(
        tuple(
            FakeShard(
                tuple(range(g * 16 + shard * (16 // shards), g * 16 + (shard + 1) * (16 // shards))),
                length=length,
                timeout=True,
            )
            for shard in range(shards)
        )
        for g in range(groups)
    )
    engine = exp.RolloutEngine(pools, policy, sampling, {0: policy.frozen_copy()})
    run = exp.Trainer(
        engine,
        exp.TrainConfig(
            actor_optimizer="adam",
            critic_warmup_updates=warmup,
            advantage_scale="warmup" if warmup else "batch",
            windows_per_step=32,
            critic_epochs=1,
            snapshot_interval=1,
            warmup_steps=0,
        ),
    )
    if initialize:
        engine.initialize()
    return run


def test_layout_has_exact_counts_and_spreads_anchors() -> None:
    roles = exp.opponent_slots(64)
    assert [roles.count(slot) for slot in (None, 0, 1, 2, 3)] == [16, 12, 12, 12, 12]
    assert [exp.opponent_slots(16).count(slot) for slot in (None, 0, 1, 2, 3)] == [4, 3, 3, 3, 3]
    # Both self-play ports train, so 32 of 80 student streams are self-play.
    assert 2 * roles.count(None) / (2 * roles.count(None) + 48) == 0.4
    assert all(
        [roles[start : start + 16].count(slot) for slot in (None, 0, 1, 2, 3)] == [4, 3, 3, 3, 3]
        for start in range(0, 64, 16)
    )
    assert all(roles[start : start + 8].count(None) == 2 for start in range(0, 64, 8))
    assert exp.opponent_slots(4) == (0, 1, 2, 3) and exp.opponent_slots(3) == (None,) * 3
    assert [exp.opponent_slots(8).count(slot) for slot in (None, 0, 1, 2, 3)] == [4, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        exp.opponent_slots(0)
    with pytest.raises(TypeError):
        exp.SamplerConfig((), (), (), anchor_rate=0.15)


def test_resets_and_promotions_keep_layouts_and_policy_addresses() -> None:
    run = fixed_trainer(groups=2, shards=2)
    engine = run.engine
    identities = {slot: id(policy) for slot, policy in engine.anchors.items()}
    pointers = {slot: [p.data_ptr() for p in policy.model.parameters()] for slot, policy in engine.anchors.items()}
    layouts = {}
    for _ in range(5):
        batch, metrics = run.run_update()
        assert batch.rollout.resets > 0
        current = {key: layout.streams for key, layout in engine.group_layouts[batch.rollout.group].items()}
        if batch.rollout.group in layouts:
            assert current == layouts[batch.rollout.group]
        layouts[batch.rollout.group] = current
        assert metrics["systems/post_startup_compiles"] == metrics["systems/post_startup_captures"] == 0
        assert identities == {slot: id(policy) for slot, policy in engine.anchors.items()}
        assert pointers == {
            slot: [p.data_ptr() for p in policy.model.parameters()] for slot, policy in engine.anchors.items()
        }
        for match, state in engine.matches.items():
            assert (
                [p.anchor for p in state.episode.players if p.anchor is not None] == [engine.lane_roles[match]]
                if engine.lane_roles[match] is not None
                else all(p.anchor is None for p in state.episode.players)
            )
    assert [entry.entry_id for entry in run.league] == list(range(6))
    assert 5 in run.slot_entries.values() and run.slot_entries[0] == 0
    weights = {entry.entry_id: entry.weights for entry in run.league}
    for slot, entry_id in run.slot_entries.items():
        for name, value in engine.anchors[slot].model.state_dict().items():
            torch.testing.assert_close(value, weights[entry_id][name], rtol=0, atol=0)


def test_rotation_swaps_slot_weights_without_ending_episodes() -> None:
    run = fixed_trainer(length=1000000, groups=2)
    run.run_update()
    engine = run.engine
    assert run.slot_entries[1] == 1
    assert all(state.end_clock is None for state in engine.matches.values())
    assert all(engine.active[group][lane] for group, lane in engine.locations.values())
    for name, value in engine.anchors[1].model.state_dict().items():
        torch.testing.assert_close(value, run.policy.model.state_dict()[name], rtol=0, atol=0)
    batch, _ = run.run_update()
    # Slot 1 lanes of the next group continue their first episode against the new weights.
    assert batch.rollout.group == 1 and batch.rollout.resets == 0
    assert all(state.episode.number == 0 for state in engine.matches.values())
    table, rows = batch.rollout.table, batch.rollout.ids
    assert bool((table.opponent_anchor[rows] == 1).any())


def test_fixed_slot_checkpoint_restores_slot_versions_and_next_update(tmp_path: Path) -> None:
    run = fixed_trainer(length=1000000)
    run.run_update()
    checkpoint = exp.save_checkpoint(run, tmp_path, PROVENANCE)
    expected, metrics = run.run_update()
    restored = fixed_trainer(length=1000000)
    exp.restore_checkpoint(restored, checkpoint, PROVENANCE)
    assert restored.slot_updates == {1: 1, 2: 0, 3: 0}
    actual, restored_metrics = restored.run_update()
    assert exp._batch_hash(expected) == exp._batch_hash(actual)
    assert metrics["gameplay/anchor2_weights_update"] == restored_metrics["gameplay/anchor2_weights_update"]
    for value, other in zip(run.policy.model.parameters(), restored.policy.model.parameters(), strict=True):
        torch.testing.assert_close(value, other, rtol=0, atol=0)


def record_actor_targets(run: Any, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []
    original = run.policy.actor_step

    def record(batch: Any, targets: Any, *, clip_epsilon: float) -> Any:
        seen.append(targets)
        return original(batch, targets, clip_epsilon=clip_epsilon)

    monkeypatch.setattr(run.policy, "actor_step", record)
    return seen


def test_warmup_advantage_scale_is_the_pooled_kl_free_spread(monkeypatch: pytest.MonkeyPatch) -> None:
    run = fixed_trainer(length=1000000, warmup=2)
    run.engine.sampler.config = dataclasses.replace(run.engine.sampler.config, lambda_max=100)
    run.engine.sampler.lambda_max = 100
    first, _ = run.run_update()
    second, metrics = run.run_update()
    assert first.reference is None and second.reference is None and not run.warming
    # The scale pools every warmup update, not only the last one.
    expected = float(torch.cat((first.advantages, second.advantages)).double().std(unbiased=False))
    assert expected != pytest.approx(float(second.advantages.double().std(unbiased=False)))
    assert run.warmup_advantage_sigma() == pytest.approx(expected)
    assert metrics["train/warmup_advantage_sigma"] == pytest.approx(expected)
    seen = record_actor_targets(run, monkeypatch)
    # Larger KL coefficients widen the regularized spread but must not shrink the KL term.
    run.engine.sampler.lambda_max = 50
    _, metrics = run.run_update()
    assert seen and all(float(targets.advantage_sigma) == pytest.approx(expected) for targets in seen)
    assert metrics["policy/advantage_sigma"] == pytest.approx(expected)
    assert metrics["policy/batch_advantage_sigma"] != pytest.approx(expected)
    with pytest.raises(ValueError, match="warmup advantage scale"):
        exp.TrainConfig(critic_warmup_updates=0)


def test_opponent_weights_scale_anchor_advantages_and_direct_kl(monkeypatch: pytest.MonkeyPatch) -> None:
    runs, records = [], []
    # Distinct per-slot rates give weights 0.5, 1.5, 1 and 1.75 for slots 0..3.
    rates = {0: 0.75, 1: 0.25, 2: 0.5, 3: 0.0}
    for treated in (False, True):
        run = fixed_trainer(length=1000000)
        if treated:
            for slot in (1, 2, 3):
                run.league.append(exp.league_entry(slot, 0, run.reference.model.state_dict()))
                run.slot_entries[slot] = slot
            run.league_stock_shares.update(rates)
        records.append(record_actor_targets(run, monkeypatch))
        runs.append(run.run_update()[0])
    control, treatment = runs
    opponents = control.rollout.table.opponent_anchor[control.rollout.ids]
    assert set(opponents.tolist()) == {-1, 0, 1, 2, 3}
    slot_weights = torch.tensor([0.5, 1.5, 1.0, 1.75])
    expected = torch.where(opponents >= 0, slot_weights[opponents.clamp_min(0)], 1.0)
    torch.testing.assert_close(treatment.opponent_weights, expected.to(treatment.opponent_weights.dtype))
    torch.testing.assert_close(control.opponent_weights, torch.ones_like(control.opponent_weights))
    weights = []
    for base, weighted in zip(*records, strict=True):
        assert float(base.advantage_mean) == float(weighted.advantage_mean)
        assert float(base.advantage_sigma) == float(weighted.advantage_sigma)
        # Advantages remain unscaled while opponent_weights_WK scales both PPO and direct KL in actor_loss.
        torch.testing.assert_close(weighted.advantages_WK, base.advantages_WK, rtol=0, atol=0)
        assert base.opponent_weights_WK is not None and weighted.opponent_weights_WK is not None
        torch.testing.assert_close(base.opponent_weights_WK, torch.ones_like(base.opponent_weights_WK))
        weights.append(weighted.opponent_weights_WK[base.selected_WK])
    observed = torch.cat(weights)
    matches = [(observed - weight).abs() < 1e-3 for weight in (0.5, 1.0, 1.5, 1.75)]
    assert all(bool(match.any()) for match in matches)
    assert bool(torch.stack(matches).any(0).all())


def test_opponent_weight_formula_clips_and_power_zero_disables() -> None:
    run = fixed_trainer(initialize=False)
    run.league_stock_shares.update({1: 0.3, 2: 1.0, 3: 0.0})
    run.league_stock_shares[0] = 0.75
    run.slot_entries.update({1: 1, 2: 2, 3: 3})
    torch.testing.assert_close(run.opponent_weights(), torch.tensor([0.5, 1.4, 0.25, 1.75], dtype=torch.float64))
    run.config = dataclasses.replace(run.config, opponent_weight_power=0.0)
    torch.testing.assert_close(run.opponent_weights(), torch.ones(4, dtype=torch.float64))


def test_pfsp_rotation_prefers_hard_entries_and_evicts_the_easiest() -> None:
    run = fixed_trainer(length=1000000)
    run.config = dataclasses.replace(run.config, pfsp_uniform=0.0)
    run.update = 1
    assert run.rotate_league() == (1,)
    assert run.slot_entries == {0: 0, 1: 1, 2: 0, 3: 0}
    hard = 1
    for update in range(2, 22):
        for entry in run.league:
            run.league_stock_shares[entry.entry_id] = 0.0 if entry.entry_id == hard else 0.95
        run.update = update
        run.rotate_league()
        slots = [run.slot_entries[slot] for slot in (1, 2, 3)]
        assert run.league[-1].entry_id == update and update in slots and hard in slots
    run = fixed_trainer(length=1000000)
    run.config = dataclasses.replace(run.config, max_league_size=6)
    for update in range(1, 6):
        run.update = update
        run.rotate_league()
    run.league_stock_shares.update({1: 0.99, 2: 0.99, 3: 0.99, 4: 0.6, 5: 0.9})
    run.update = 6
    run.rotate_league()
    # Entries 0..3 are protected; entry 5 is the easiest unprotected one.
    assert [entry.entry_id for entry in run.league] == [0, 1, 2, 3, 4, 6]
    assert set(run.league_stock_shares) == {0, 1, 2, 3, 4, 6}
    assert 5 not in run.slot_entries.values() and 6 in run.slot_entries.values()
    # Equal win rates evict the oldest unprotected entry.
    run.league_stock_shares.update({4: 0.8, 6: 0.8})
    run.update = 7
    run.rotate_league()
    assert [entry.entry_id for entry in run.league] == [0, 1, 2, 3, 6, 7]


def test_league_checkpoint_reuses_shards_and_restores_stock_shares(tmp_path: Path) -> None:
    run = fixed_trainer(length=1000000)
    run.run_update()
    run.league_stock_shares[0] = 0.7
    checkpoint = exp.save_checkpoint(run, tmp_path, PROVENANCE)
    assert len(list(tmp_path.glob("*.league.pt"))) == 2
    slot_weights = {slot: copy.deepcopy(policy.model.state_dict()) for slot, policy in run.engine.anchors.items()}
    expected, _ = run.run_update()
    restored = fixed_trainer(length=1000000)
    exp.restore_checkpoint(restored, checkpoint, PROVENANCE)
    assert restored.league_stock_shares == {0: 0.7, 1: 0.5}
    assert restored.slot_entries == {0: 0, 1: 1, 2: 0, 3: 0}
    for slot, policy in restored.engine.anchors.items():
        for name, value in policy.model.state_dict().items():
            torch.testing.assert_close(value, slot_weights[slot][name], rtol=0, atol=0)
    assert [(e.entry_id, e.update, e.sha256) for e in restored.league] == [
        (e.entry_id, e.update, e.sha256) for e in run.league[:2]
    ]
    actual, _ = restored.run_update()
    assert exp._batch_hash(expected) == exp._batch_hash(actual)
    # A later checkpoint writes only the new entry and refers to the banked ones.
    exp.save_checkpoint(restored, tmp_path, PROVENANCE)
    assert len(list(tmp_path.glob("*.league.pt"))) == 3
    manifest = json.loads(checkpoint.read_text())
    manifest["shards"] = [shard for shard in manifest["shards"] if shard["role"] != "league_1"]
    checkpoint.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="league"):
        exp.restore_checkpoint(fixed_trainer(length=1000000), checkpoint, PROVENANCE)


def test_capture_guard_names_missing_graph_key() -> None:
    policy = object.__new__(exp.TransformerPolicy)
    policy.startup_finished = True
    policy.post_startup_captures = 0
    with pytest.raises(RuntimeError, match="after startup.*tick.*missing"):
        policy.admit_capture(("tick", "missing"))
    assert policy.post_startup_captures == 1


def test_masked_evaluations_preserve_the_other_policy_rows() -> None:
    run = fixed_trainer(length=1000000)
    batch, _ = run.run_update()
    table = batch.rollout.table
    rows = batch.rollout.ids
    # Frozen anchors must never overwrite the learner's behavior or value rows.
    behavior = table.behavior[rows].clone()
    features = exp._take_features(table.evaluation.features, rows)
    output = exp.PolicyEvaluation(
        table.actions[rows], behavior + 9, tuple(p[rows] for p in table.evaluation.log_distributions), features
    )
    table.record_evaluation(rows, output, table.values[rows] + 9, torch.zeros_like(rows, dtype=torch.bool))
    torch.testing.assert_close(table.behavior[rows], behavior, rtol=0, atol=0)


def test_short_gpu_run_has_no_compiles_or_captures_after_startup() -> None:
    if os.environ.get("HAL_O65_FIXED_GPU") != "1":
        pytest.skip("run once explicitly with HAL_O65_FIXED_GPU=1 on a CUDA host")
    assert torch.cuda.is_available()
    data_dir = Path(os.environ.get("MSL_DATA_DIR", str(Path.home() / "src/melee-sim-light/data")))
    output = Path("runs/fixed/gpu")
    config = exp.NativeCli(
        checkpoint=Path("runs/proxy/final.pt"),
        sampler=Path("experiments/o65/pilot-sampler.json"),
        output=output,
        data_dir=data_dir,
        cpus=(min(os.sched_getaffinity(0)),),
        groups=1,
        matches_per_shard=16,
        updates=3,
        max_frame=0,
        training=exp.TrainConfig(
            critic_warmup_updates=0,
            advantage_scale="batch",
            head_start_frames=16,
            windows_per_step=32,
            snapshot_interval=1,
            checkpoint_interval=3,
        ),
    )
    exp.train_native(config)
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 3
    assert all(row["systems/post_startup_compiles"] == row["systems/post_startup_captures"] == 0 for row in metrics)
    assert all(row["data/resets"] > 0 for row in metrics)
    assert [row["global_step"] for row in metrics] == [1, 2, 3]
    (output / "measurement.json").write_text(
        json.dumps(
            {
                "startup_capture_seconds": metrics[0]["systems/startup_capture_seconds"],
                "seconds_per_update": [row["systems/update_seconds"] for row in metrics],
                "compiles": [row["systems/post_startup_compiles"] for row in metrics],
                "captures": [row["systems/post_startup_captures"] for row in metrics],
                "peak_allocated_bytes": max(row["systems/peak_allocated_bytes"] for row in metrics),
                "peak_reserved_bytes": max(row["systems/peak_reserved_bytes"] for row in metrics),
            },
            indent=2,
        )
    )


def test_zero_warmup_configs_reject_warmup_advantage_scale() -> None:
    with pytest.raises(ValueError, match="warmup advantage scale"):
        exp.TrainConfig(critic_warmup_updates=0)


def test_pfsp_uniform_fraction_keeps_easy_entries_drawable() -> None:
    def easy_draws(uniform: float) -> int:
        run = fixed_trainer(initialize=False)
        run.config = dataclasses.replace(run.config, pfsp_uniform=uniform, max_league_size=40)
        count = 0
        for update in range(1, 33):
            run.update = update
            # Entry 1 looks fully beaten, so plain PFSP gives it 0.0025 of a hard entry's weight.
            run.league_stock_shares.update({entry.entry_id: 0.0 for entry in run.league})
            run.league_stock_shares[1] = 1.0
            run.rotate_league()
            # Two draws from fewer than three other entries take every entry.
            count += 1 in [run.slot_entries[slot] for slot in (1, 2, 3)] and update > 2
        return count

    assert easy_draws(0.0) == 0
    assert easy_draws(1.0) > 2


def test_reference_only_uses_both_ports_and_never_promotes_the_student() -> None:
    policy = ToyPolicy()
    config = exp.SamplerConfig(
        (exp.IdentityCount(1, 1, 100),),
        (exp.Matchup((1, 1), 1),),
        (25,),
        lambda_min=0.1,
        lambda_max=0.1,
        fixed_percentile=0.95,
    )
    sampling = exp.EpisodeSampler(config, exp.development_config(tuple(range(1, 13))), exp.CounterRng(65))
    engine = exp.RolloutEngine(
        ((FakeShard(tuple(range(16)), length=67, timeout=True),),),
        policy,
        sampling,
        {0: policy.frozen_copy()},
        lane_layout="reference_only",
    )
    run = exp.Trainer(
        engine,
        exp.TrainConfig(
            actor_optimizer="adam",
            critic_warmup_updates=1,
            windows_per_step=32,
            critic_epochs=1,
            snapshot_interval=1,
            warmup_steps=0,
            league_selection="latest",
            lane_layout="reference_only",
        ),
    )
    engine.initialize()
    run.run_update()
    batch, _ = run.run_update()
    assert run.actor_steps > 0
    assert len(run.league) == 1
    assert set(engine.lane_roles.values()) == {0}
    assert set(batch.rollout.table.opponent_anchor[batch.rollout.ids].tolist()) == {0}
    assert set(batch.rollout.table.integers[batch.rollout.ids, exp.SIDE].tolist()) == {0, 1}
    assert all(p.percentile == 0.95 for m in engine.matches.values() for p in m.episode.players)
    torch.testing.assert_close(
        batch.decisions.kl_coefficient_J, torch.full_like(batch.decisions.kl_coefficient_J, 0.1)
    )


def test_half_fixed_opponent_keeps_bc_reference_and_resumes(tmp_path: Path) -> None:
    def build() -> Any:
        torch.manual_seed(165)
        policy = ToyPolicy()
        opponent = policy.frozen_copy()
        next(opponent.model.parameters()).add_(0.1)
        cfg = exp.SamplerConfig(
            (exp.IdentityCount(1, 1, 100),),
            (exp.Matchup((1, 1), 1),),
            (25,),
            fixed_opponent=True,
            fixed_percentile=0.5,
            lambda_min=10,
            lambda_max=10,
        )
        sampler = exp.EpisodeSampler(cfg, exp.development_config(tuple(range(1, 13))), exp.CounterRng(165))
        engine = exp.RolloutEngine(
            ((FakeShard(tuple(range(16)), length=67, timeout=True),),),
            policy,
            sampler,
            {0: policy.frozen_copy()},
            lane_layout="half_fixed",
        )
        run = exp.Trainer(
            engine,
            exp.TrainConfig(
                seed=165,
                actor_optimizer="adam",
                critic_warmup_updates=1,
                windows_per_step=32,
                critic_epochs=1,
                snapshot_interval=1,
                warmup_steps=0,
                league_selection="latest",
                lane_layout="half_fixed",
                opponent_sha256="a" * 64,
            ),
            opponent=opponent,
        )
        engine.initialize()
        return run

    run = build()
    assert run.engine.anchors[0] is run.opponent and run.reference is not run.opponent
    assert list(run.engine.lane_roles.values()).count(0) == 8
    run.run_update()
    for match in run.engine.matches.values():
        for player in match.episode.players:
            if player.anchor is not None:
                assert player.identity == 0 and player.percentile == 0.95
            else:
                assert player.percentile == 0.5
    checkpoint = exp.save_checkpoint(run, tmp_path, PROVENANCE)
    expected, _ = run.run_update()
    torch.testing.assert_close(
        expected.decisions.kl_coefficient_J, torch.full_like(expected.decisions.kl_coefficient_J, 10)
    )
    restored = build()
    exp.restore_checkpoint(restored, checkpoint, PROVENANCE)
    assert restored.engine.anchors[0] is restored.opponent and restored.reference is not restored.opponent
    actual, _ = restored.run_update()
    assert exp._batch_hash(expected) == exp._batch_hash(actual)
    assert len(restored.league) == 1
    for a, b in zip(restored.policy.model.parameters(), run.policy.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
