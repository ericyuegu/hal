"""Read and save the desktop selections in the user's application directory."""

import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Mode = Literal["play", "watch"]
CHARACTERS = (
    "FOX",
    "FALCO",
    "MARTH",
    "SHEIK",
    "CPTFALCON",
    "JIGGLYPUFF",
    "PEACH",
    "POPO",
    "PIKACHU",
    "SAMUS",
    "DOC",
    "YOSHI",
    "LUIGI",
    "GANONDORF",
    "MARIO",
    "YLINK",
    "DK",
    "LINK",
    "GAMEANDWATCH",
    "ROY",
    "MEWTWO",
    "ZELDA",
    "NESS",
    "PICHU",
    "BOWSER",
    "KIRBY",
)
STAGES = ("BATTLEFIELD", "FINAL_DESTINATION", "DREAMLAND", "YOSHIS_STORY", "FOUNTAIN_OF_DREAMS", "POKEMON_STADIUM")


@dataclass(frozen=True, slots=True)
class Settings:
    slippi: str = ""
    iso: str = ""
    mode: Mode = "play"
    character: str = "FOX"
    stage: str = "BATTLEFIELD"

    def __post_init__(self) -> None:
        if not isinstance(self.slippi, str) or not isinstance(self.iso, str):
            raise ValueError("Slippi and ISO paths must be strings")
        if self.mode not in ("play", "watch") or self.character not in CHARACTERS or self.stage not in STAGES:
            raise ValueError("unsupported match selection")


def application_directory() -> Path:
    return Path.home() / "Library/Application Support/HAL Play"


def save_settings(path: Path, settings: Settings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps({"version": 1, **asdict(settings)}, indent=2) + "\n")
    temporary.replace(path)


def load_settings(path: Path) -> Settings:
    if not path.exists():
        return Settings()
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != {"version", "slippi", "iso", "mode", "character", "stage"}:
        raise ValueError("unsupported HAL Play settings fields")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unsupported HAL Play settings version")
    return Settings(data["slippi"], data["iso"], data["mode"], data["character"], data["stage"])
