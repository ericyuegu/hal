import copy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from test_hal_play_o59 import checkpoint
from test_o65_evaluation import row
from test_o65_evaluation import small_model
from test_o65_evaluation import stats

from hal.eval.self_play_checkpoint import EvaluationCheckpoint
from hal.models.action_sequence import ActionSequenceTransformer
from hal.play.games import next_game
from hal.play.identity import identity_choices
from hal.play.identity import resolve_identity
from hal.play.inference import LocalPolicy
from hal.play.o59_inference import O59Policy
from hal.play.settings import Settings
from hal.play.settings import load_settings
from hal.play.settings import save_settings
from hal.representation.player_identity import PlayerVocabulary
from hal.sim.rollout import Slot


def test_identity_choices_use_exact_checkpoint_order() -> None:
    vocabulary = PlayerVocabulary(("ABC#123", "XYZ#456"))
    config = replace(small_model().cfg, player_vocab_size=vocabulary.size, player_vocab_sha256=vocabulary.sha256)
    model = ActionSequenceTransformer(config, vocabulary)
    choices = identity_choices(model)
    assert choices[:4] == (
        ("masked", "Off (masked)"),
        ("rank:PLATINUM", "Platinum"),
        ("rank:DIAMOND", "Diamond"),
        ("rank:MASTER", "Master"),
    )
    for value, expected in [("masked", 0), ("rank:MASTER", 3), ("code:ABC#123", 4), ("code:XYZ#456", 5)]:
        assert resolve_identity(model, value) == expected
    with pytest.raises(KeyError, match="absent"):
        resolve_identity(model, "code:UNKNOWN#0")


@pytest.mark.parametrize("selection", ["", "MASTER", "rank:UNKNOWN", "code:", "masked ", "code:A#1\n", 1])
def test_settings_reject_malformed_identity(selection: str) -> None:
    with pytest.raises(ValueError):
        Settings(player2_identity=selection)


def test_identity_settings_roundtrip_and_next_game(tmp_path: Path) -> None:
    import json

    settings = Settings(mode="watch", player1_identity="rank:MASTER", player2_identity="code:ABC#123")
    save_settings(tmp_path / "settings.json", settings)
    assert load_settings(tmp_path / "settings.json") == settings
    fields = {
        "version": 2,
        "revision": 1,
        "character": "FOX",
        "player1_character": "FALCO",
        "stage": "BATTLEFIELD",
        "player1_sd_stocks": 0,
        "player2_sd_stocks": 0,
        "player1_identity": "rank:DIAMOND",
        "player2_identity": "masked",
    }
    request = tmp_path / "next.json"
    request.write_text(json.dumps(fields))
    updated = next_game(request, settings, 1)
    assert updated.player1_identity == "rank:DIAMOND" and updated.player2_identity == "masked"
    fields["version"] = 1
    fields.pop("player1_identity")
    fields.pop("player2_identity")
    request.write_text(json.dumps(fields))
    updated = next_game(request, settings, 1)
    assert (updated.player1_identity, updated.player2_identity) == (
        settings.player1_identity,
        settings.player2_identity,
    )


@pytest.mark.parametrize("model", ["o59", "o65"])
@pytest.mark.parametrize("ports,player_ids", [((2,), (3,)), ((1, 2), (1, 3))])
@torch.inference_mode()
def test_selected_identity_changes_cached_model_inputs(
    model: str, ports: tuple[int, ...], player_ids: tuple[int, ...]
) -> None:
    if model == "o59":
        source = checkpoint()
        torch.nn.init.normal_(source.model.player_projection.weight, std=0.1)
        conditioned = O59Policy(
            copy.deepcopy(source), ports, seed=17, backend="cpu", delay=6, replan=3, player_ids=player_ids
        )
        masked = O59Policy(copy.deepcopy(source), ports, seed=17, backend="cpu", delay=6, replan=3)
    else:
        torch.manual_seed(71)
        source = small_model()
        torch.nn.init.normal_(source.player_projection.weight, std=0.1)

        def loaded() -> EvaluationCheckpoint:
            return EvaluationCheckpoint(copy.deepcopy(source), stats(), "a" * 64, "b" * 64, {})

        conditioned = LocalPolicy(loaded(), ports, seed=17, backend="cpu", player_ids=player_ids)
        masked = LocalPolicy(loaded(), ports, seed=17, backend="cpu")
    try:
        for at in range(6):
            rows = {Slot(0, p): [row(at)] for p in ports}
            conditioned.plan_rows(rows)
            masked.plan_rows(rows)
        if conditioned.pending is not None:
            conditioned.pending.result()
        if masked.pending is not None:
            masked.pending.result()
        actual = conditioned.cache.hidden[: len(ports)]
        expected = masked.cache.hidden[: len(ports)]
        assert not torch.allclose(actual, expected)
        if isinstance(conditioned, O59Policy):
            assert conditioned.batch.player.cpu().flatten().tolist() == list(player_ids)
            snapshots = tuple(t.clone() for t in conditioned.cache.buffers())
            from hal.play.o59_inference import O59Step

            eager = O59Step(conditioned.model, conditioned.cache, conditioned.batch.layout, 6, 3).eval()
            expected_actions = eager(*conditioned._arguments()).clone()
            expected_hidden = conditioned.cache.hidden.clone()
            for target, saved in zip(conditioned.cache.buffers(), snapshots, strict=True):
                target.copy_(saved)
            torch.testing.assert_close(conditioned.step(*conditioned._arguments()), expected_actions)
            torch.testing.assert_close(conditioned.cache.hidden, expected_hidden)
        else:
            assert conditioned.identities.tolist() == list(player_ids)
    finally:
        conditioned.close()
        masked.close()


@pytest.mark.parametrize("player_ids", [(True,), (-1,), (4,), (), (0, 1)])
def test_player_ids_reject_wrong_type_size_or_range(player_ids: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="player IDs"):
        O59Policy(checkpoint(), (2,), seed=0, backend="cpu", delay=4, replan=2, player_ids=player_ids)
