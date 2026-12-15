"""Export the recorded pretrained policy with its verified feature statistics."""

import json
import re
from pathlib import Path

import torch

from hal.eval.self_play_checkpoint import EvaluationCheckpoint
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint
from hal.eval.self_play_checkpoint import save_evaluation_checkpoint
from hal.eval.self_play_checkpoint import sha256

PROXY_SHA256 = "65e7e43e5cbb18a365a005922ec1cfd026ad807c045eae13b331f487b4ec82e6"
STATISTICS_SHA256 = "6870bda6c0970826f6467407647cf9bb5901ef246b6947d87518db67252cdde3"
REFERENCE_FORMAT = "hal.play.reference.v1"


def load_reference(manifest: Path) -> EvaluationCheckpoint:
    metadata = json.loads(manifest.read_text())
    if not isinstance(metadata, dict) or set(metadata) != {
        "format",
        "reference_sha256",
        "statistics_sha256",
        "actor_sha256",
        "actor",
        "policy_sha256",
    }:
        raise ValueError("invalid pretrained manifest fields")
    if (metadata["format"], metadata["reference_sha256"], metadata["statistics_sha256"]) != (
        REFERENCE_FORMAT,
        PROXY_SHA256,
        STATISTICS_SHA256,
    ):
        raise ValueError("pretrained checkpoint or statistics identity differs")
    for name in ("actor_sha256", "policy_sha256"):
        if not isinstance(metadata[name], str) or re.fullmatch("[0-9a-f]{64}", metadata[name]) is None:
            raise ValueError("invalid pretrained actor hash")
    if metadata["actor"] != f"{metadata['actor_sha256']}.actor.pt":
        raise ValueError("invalid pretrained actor filename")
    actor = manifest.parent / metadata["actor"]
    if sha256(actor) != metadata["actor_sha256"]:
        raise ValueError("pretrained actor hash mismatch")
    checkpoint = load_evaluation_checkpoint(actor, device=torch.device("cpu"))
    if (
        checkpoint.provenance["reference_sha256"] != PROXY_SHA256
        or checkpoint.provenance.get("statistics_sha256") != STATISTICS_SHA256
        or checkpoint.policy_sha256 != metadata["policy_sha256"]
        or checkpoint.model.decoder_precision != "bf16"
    ):
        raise ValueError("pretrained actor identity or precision differs")
    return checkpoint


def export_reference(checkpoint: Path, statistics: Path, destination: Path) -> Path:
    if sha256(checkpoint) != PROXY_SHA256 or sha256(statistics) != STATISTICS_SHA256:
        raise ValueError("pretrained checkpoint or statistics hash mismatch")
    loaded = load_evaluation_checkpoint(checkpoint, device=torch.device("cpu"), decoder_precision="bf16")
    if loaded.provenance["statistics_sha256"] != STATISTICS_SHA256:
        raise ValueError("pretrained loader used different statistics")
    destination.mkdir(parents=True, exist_ok=False)
    actor = destination / "reference.actor.pt"
    save_evaluation_checkpoint(actor, loaded.model, loaded.statistics, provenance=loaded.provenance)
    digest = sha256(actor)
    actor = actor.rename(destination / f"{digest}.actor.pt")
    manifest = destination / "reference.json"
    manifest.write_text(
        json.dumps(
            {
                "format": REFERENCE_FORMAT,
                "reference_sha256": PROXY_SHA256,
                "statistics_sha256": STATISTICS_SHA256,
                "actor_sha256": digest,
                "actor": actor.name,
                "policy_sha256": loaded.policy_sha256,
            },
            indent=2,
        )
        + "\n"
    )
    exported = load_reference(manifest)
    if exported.policy_sha256 != loaded.policy_sha256:
        raise ValueError("pretrained policy changed during export")
    return manifest
