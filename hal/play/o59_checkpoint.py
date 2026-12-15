"""Export the original 059 tensors, return samples, replay-weighted statistics."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import Tensor

from hal.data.feature_stats import FeatureStats
from hal.eval.self_play_checkpoint import sha256
from hal.inference.action_sequence_artifact import read_checkpoint
from hal.models.action_sequence import ActionSequenceTransformer
from hal.representation.features import FLOAT_FEATURES
from hal.representation.features import ITEM_FLOATS
from hal.representation.player_identity import PlayerVocabulary

ORIGINAL_SHA256 = "52b5233ed506f59f514f7e90a6a6111206152db7413f451dc35be5c30d1e671b"
SOURCE_SHA = "f05d41502a429b399fe9b64d534c442d1a9a6379"
FORMAT = "hal.play.o59.v1"


@dataclass(frozen=True, slots=True)
class O59Checkpoint:
    model: ActionSequenceTransformer
    statistics: dict[str, FeatureStats]
    positive_returns: np.ndarray
    checkpoint_sha256: str
    policy_sha256: str
    provenance: dict[str, object]


def load_o59(manifest: Path) -> O59Checkpoint:
    data = json.loads(manifest.read_text())
    if not isinstance(data, dict) or set(data) != {
        "format",
        "original_sha256",
        "actor",
        "actor_sha256",
        "statistics",
        "statistics_sha256",
    }:
        raise ValueError("invalid 059 manifest fields")
    if (data["format"], data["original_sha256"]) != (FORMAT, ORIGINAL_SHA256):
        raise ValueError("059 checkpoint identity differs")
    if any(
        not isinstance(data[key], str) or re.fullmatch(r"[0-9a-f]{64}", data[key]) is None
        for key in ("actor_sha256", "statistics_sha256")
    ):
        raise ValueError("invalid 059 member hash")
    if data["actor"] != f"{data['actor_sha256']}.actor.pt" or data["statistics"] != "statistics.json":
        raise ValueError("invalid 059 member filename")
    actor = manifest.parent / data["actor"]
    statistics = manifest.parent / data["statistics"]
    if sha256(actor) != data["actor_sha256"] or sha256(statistics) != data["statistics_sha256"]:
        raise ValueError("059 member hash mismatch")
    raw, config, codes, _ = read_checkpoint(actor)
    provenance = cast(dict[str, object], raw["provenance"])
    if provenance["git_sha"] != SOURCE_SHA or raw["step"] != 131071:
        raise ValueError("059 source revision or update differs")
    stats_data = json.loads(statistics.read_text())
    if (
        not isinstance(stats_data, dict)
        or set(stats_data) != {"format", "source_stats_sha256", "statistics"}
        or stats_data["format"] != "hal.play.o59.statistics.v1"
    ):
        raise ValueError("invalid 059 statistics format")
    if stats_data["source_stats_sha256"] != provenance["source_statistics_sha256"]:
        raise ValueError("059 statistics source hashes differ")
    expected_stats = {
        *FLOAT_FEATURES,
        *(f"nana_{name}" for name in FLOAT_FEATURES),
        *(f"item_{name}" for name in ITEM_FLOATS),
    }
    if not isinstance(stats_data["statistics"], dict) or set(stats_data["statistics"]) != expected_stats:
        raise ValueError("059 statistics feature names differ")
    stats: dict[str, FeatureStats] = {}
    for name, values in stats_data["statistics"].items():
        if (
            not isinstance(values, dict)
            or set(values) != {"mean", "std", "min", "max"}
            or not all(type(v) in (int, float) and np.isfinite(v) for v in values.values())
        ):
            raise ValueError("invalid 059 feature statistics")
        if values["std"] < 0 or not values["min"] <= values["mean"] <= values["max"]:
            raise ValueError("invalid 059 feature spread")
        stats[name] = FeatureStats(**values)
    with torch.device("meta"):
        model = ActionSequenceTransformer(config.model, PlayerVocabulary(codes), live_horizons=(3, 4, 6, 9, 12))
    model.load_state_dict(cast(dict[str, Tensor], raw["model"]), strict=True, assign=True)
    calibration = cast(dict[str, list], raw["return_calibration"])
    values = np.asarray(calibration["values"], dtype=np.float64)
    positive = np.sort(values[np.asarray(calibration["valid"], dtype=bool) & (values > 0)])
    positive.flags.writeable = False
    return O59Checkpoint(
        model.eval(),
        stats,
        positive,
        data["actor_sha256"],
        ORIGINAL_SHA256,
        {**provenance, "update": 131072, "original_sha256": ORIGINAL_SHA256},
    )


def export_o59(checkpoint: Path, prepared: Path, evidence: Path, destination: Path) -> Path:
    if sha256(checkpoint) != ORIGINAL_SHA256:
        raise ValueError("059 original checkpoint hash mismatch")
    raw, _, _, _ = read_checkpoint(checkpoint)
    meta = json.loads(evidence.read_text())
    if sha256(prepared) != meta["profile_model_sha256"] or meta["checkpoint_sha256"] != ORIGINAL_SHA256:
        raise ValueError("059 prepared input hashes differ")
    payload = torch.load(prepared, map_location="cpu", weights_only=False, mmap=True)
    if payload["format"] != "hal.o59.mps-profile-input.v1":
        raise ValueError("unsupported prepared 059 inputs")
    for name, tensor in cast(dict[str, Tensor], raw["model"]).items():
        if not torch.equal(tensor, payload["state"][name]):
            raise ValueError(f"059 prepared tensor differs: {name}")
    hashes = {name: value["sha256"] for name, value in meta["source_stats"].items()}
    if hashes != cast(dict, raw["provenance"])["source_statistics_sha256"]:
        raise ValueError("059 statistics hashes differ from training")
    destination.mkdir(parents=True, exist_ok=False)
    actor = destination / "actor.pt"
    fields = (
        "step",
        "model",
        "cfg",
        "wandb_id",
        "conditioning_protocol",
        "return_masker",
        "return_calibration",
        "provenance",
    )
    torch.save({name: raw[name] for name in fields}, actor)
    digest = sha256(actor)
    actor.rename(destination / f"{digest}.actor.pt")
    statistics = destination / "statistics.json"
    statistics.write_text(
        json.dumps(
            {"format": "hal.play.o59.statistics.v1", "source_stats_sha256": hashes, "statistics": payload["stats"]},
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    manifest = destination / "o59.json"
    manifest.write_text(
        json.dumps(
            {
                "format": FORMAT,
                "original_sha256": ORIGINAL_SHA256,
                "actor": f"{digest}.actor.pt",
                "actor_sha256": digest,
                "statistics": statistics.name,
                "statistics_sha256": sha256(statistics),
            },
            indent=2,
        )
        + "\n"
    )
    load_o59(manifest)
    return manifest
