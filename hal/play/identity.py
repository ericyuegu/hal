"""Resolve desktop selections against the model's recorded player vocabulary."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from hal.data.schema import Rank
from hal.representation.player_identity import PlayerVocabulary
from hal.representation.player_identity import vocabulary_from_checkpoint_buffer

if TYPE_CHECKING:
    from torch import Tensor

    from hal.models.action_sequence import ActionSequenceTransformer

RANK_CHOICES = (Rank.PLATINUM, Rank.DIAMOND, Rank.MASTER)


def validate_identity_selection(value: str) -> None:
    if not isinstance(value, str):
        raise ValueError("player identity must be a string")
    if value == "masked" or value in tuple(f"rank:{rank.name}" for rank in RANK_CHOICES):
        return
    if value.startswith("code:") and len(value) > 5 and value == value.strip() and not any(ord(c) < 32 for c in value):
        return
    raise ValueError("choose masked, a supported rank, or an exact checkpoint connect code")


def model_vocabulary(model: ActionSequenceTransformer) -> PlayerVocabulary:
    return vocabulary_from_checkpoint_buffer(cast("Tensor", model.player_code_bytes).detach().cpu().numpy())


def identity_choices(model: ActionSequenceTransformer) -> tuple[tuple[str, str], ...]:
    vocabulary = model_vocabulary(model)
    return (
        ("masked", "Off (masked)"),
        *((f"rank:{rank.name}", rank.name.title()) for rank in RANK_CHOICES),
        *((f"code:{code}", code) for code in vocabulary.codes),
    )


def resolve_identity(model: ActionSequenceTransformer, selection: str) -> int:
    validate_identity_selection(selection)
    if selection == "masked":
        return 0
    if selection.startswith("rank:"):
        result = int(Rank[selection.removeprefix("rank:")])
    else:
        result = model_vocabulary(model).id_for_code(selection.removeprefix("code:"))
    if not 0 <= result < model.cfg.player_vocab_size:
        raise ValueError("selected player identity exceeds the model vocabulary")
    return result


def validate_player_ids(
    player_ids: tuple[int, ...] | None, ports: tuple[int, ...], vocabulary_size: int
) -> tuple[int, ...]:
    values = (0,) * len(ports) if player_ids is None else player_ids
    if len(values) != len(ports) or any(
        type(value) is not int or not 0 <= value < vocabulary_size for value in values
    ):
        raise ValueError("player IDs must match the controlled ports and model vocabulary")
    return values
