"""Read and save the desktop selections in the user's application directory."""

import json
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from hal.play.conditioning import Conditioning
from hal.play.identity import validate_identity_selection

Mode = Literal["play", "watch"]
Model = Literal["o65", "pi_ref", "o59"]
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
    model: Model = "o65"
    lambda_value: float = 1.0
    percentile: float = 0.95
    player1_character: str = "FOX"
    player1_sd_stocks: int = 0
    player2_sd_stocks: int = 0
    o59_timing: str = "6/3"
    player1_identity: str = "masked"
    player2_identity: str = "masked"

    @property
    def timing(self) -> tuple[int, int]:
        if self.model != "o59":
            return (8, 4)
        return (4, 2) if self.o59_timing == "4/2" else (6, 3)

    def __post_init__(self) -> None:
        Conditioning(self.lambda_value, self.percentile)
        validate_identity_selection(self.player1_identity)
        validate_identity_selection(self.player2_identity)
        if any(type(n) is not int or not 0 <= n <= 4 for n in (self.player1_sd_stocks, self.player2_sd_stocks)):
            raise ValueError("starting stock losses must be integers in [0, 4]")
        if self.o59_timing not in ("4/2", "6/3"):
            raise ValueError("unsupported 059 timing")
        if self.model not in ("o65", "pi_ref", "o59"):
            raise ValueError("unsupported model selection")
        if not isinstance(self.slippi, str) or not isinstance(self.iso, str):
            raise ValueError("Slippi and ISO paths must be strings")
        if (
            self.mode not in ("play", "watch")
            or self.character not in CHARACTERS
            or self.player1_character not in CHARACTERS
            or self.stage not in STAGES
        ):
            raise ValueError("unsupported match selection")


def application_directory() -> Path:
    return Path.home() / "Library/Application Support/HAL Play"


def save_settings(path: Path, settings: Settings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps({"version": 5, **asdict(settings)}, indent=2) + "\n")
    temporary.replace(path)


def load_settings(path: Path) -> Settings:
    if not path.exists():
        return Settings()
    data = json.loads(path.read_text())
    fields = {"version", "slippi", "iso", "mode", "character", "stage"}
    if not isinstance(data, dict) or type(data.get("version")) is not int:
        raise ValueError("unsupported HAL Play settings fields")
    version = data["version"]
    expected = fields
    if version >= 2:
        expected |= {"model", "lambda_value", "percentile"}
    if version >= 3:
        expected |= {"player1_character", "player1_sd_stocks", "player2_sd_stocks"}
    if version >= 4:
        expected |= {"o59_timing"}
    if version >= 5:
        expected |= {"player1_identity", "player2_identity"}
    if version not in (1, 2, 3, 4, 5):
        raise ValueError("unsupported HAL Play settings version")
    if set(data) != expected:
        raise ValueError("unsupported HAL Play settings fields")
    return Settings(
        data["slippi"],
        data["iso"],
        data["mode"],
        data["character"],
        data["stage"],
        data.get("model", "o65"),
        data.get("lambda_value", 1.0),
        data.get("percentile", 0.95),
        data.get("player1_character", data["character"]),
        data.get("player1_sd_stocks", 0),
        data.get("player2_sd_stocks", 0),
        data.get("o59_timing", "6/3"),
        data.get("player1_identity", "masked"),
        data.get("player2_identity", "masked"),
    )
