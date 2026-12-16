"""Describe the bundled models and menu selections for the native window."""

import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

from hal.eval.self_play_checkpoint import read_training_manifest
from hal.play.checkpoint import verified_checkpoint
from hal.play.identity import identity_choices
from hal.play.settings import CHARACTERS
from hal.play.settings import STAGES


@dataclass(frozen=True, slots=True)
class Choice:
    id: str
    title: str


@dataclass(frozen=True, slots=True)
class ModelOption:
    id: str
    title: str
    detail: str
    manifest: str
    identities: tuple[Choice, ...]


@dataclass(frozen=True, slots=True)
class Catalog:
    version: int
    models: tuple[ModelOption, ...]
    characters: tuple[Choice, ...]
    stages: tuple[Choice, ...]


_NAMES = {
    "CPTFALCON": "Captain Falcon",
    "POPO": "Ice Climbers",
    "DOC": "Dr. Mario",
    "YLINK": "Young Link",
    "DK": "Donkey Kong",
    "GAMEANDWATCH": "Mr. Game & Watch",
    "JIGGLYPUFF": "Jigglypuff",
    "MEWTWO": "Mewtwo",
    "DREAMLAND": "Dream Land",
    "FOUNTAIN_OF_DREAMS": "Fountain of Dreams",
    "POKEMON_STADIUM": "Pokémon Stadium",
    "YOSHIS_STORY": "Yoshi's Story",
}


def write_catalog(root: Path) -> Path:
    manifests = list((root / "checkpoint").glob("update-*.json"))
    if len(manifests) != 1:
        raise ValueError("stage a single O65 checkpoint pair")
    trained = manifests[0]
    metadata = read_training_manifest(trained)
    trained_checkpoint = verified_checkpoint(trained)
    reference = root / "reference/reference.json"
    reference_checkpoint = verified_checkpoint(reference)
    from hal.play.o59_checkpoint import load_o59

    o59 = load_o59(root / "o59/o59.json")
    catalog = Catalog(
        3,
        (
            ModelOption(
                "o59",
                "059 247M",
                "Original pretrained, update 131,072",
                "o59/o59.json",
                tuple(Choice(*choice) for choice in identity_choices(o59.model)),
            ),
            ModelOption(
                "pi_ref",
                "pi_ref",
                "Original pretrained policy",
                "reference/reference.json",
                tuple(Choice(*choice) for choice in identity_choices(reference_checkpoint.model)),
            ),
            ModelOption(
                "o65",
                "O65",
                f"Self-play, update {metadata['update']:,}",
                f"checkpoint/{trained.name}",
                tuple(Choice(*choice) for choice in identity_choices(trained_checkpoint.model)),
            ),
            ModelOption(
                "u3584",
                "O65 193M · U3584",
                "Self-play with ledge penalty",
                "u3584/actor.pt",
                tuple(
                    Choice(*choice) for choice in identity_choices(verified_checkpoint(root / "u3584/actor.pt").model)
                ),
            ),
        ),
        tuple(Choice(name, _NAMES.get(name, name.replace("_", " ").title())) for name in CHARACTERS),
        tuple(Choice(name, _NAMES.get(name, name.replace("_", " ").title())) for name in STAGES),
    )
    target = root / "models.json"
    target.write_text(json.dumps(asdict(catalog), indent=2) + "\n")
    return target
