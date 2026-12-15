"""Retrieve a published manifest and its actor before validating the pair."""

import json
import re
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch

from hal.eval.self_play_checkpoint import EvaluationCheckpoint
from hal.eval.self_play_checkpoint import evaluation_actor_path
from hal.eval.self_play_checkpoint import load_evaluation_checkpoint
from hal.eval.self_play_checkpoint import read_training_manifest
from hal.eval.self_play_checkpoint import sha256
from hal.play.settings import Model

U3584_ACTOR = "6dd71e3aab3266bdccd1a32397a1ac9b164b2e997197432f0783c9514e765e09"
U3584_POLICY = "926413a6480c233d410272e1c4436161ebb99cba617913f72f2da142cffba712"

SOURCE_SHA = "7965557b273b255e5fe07b6ec889ec36d8132782"
VOLUME = "hal-o65-profile"
DIRECTORY = "o65-fixed-resume/pilot/train/checkpoints"


def checkpoint_kind(manifest: Path) -> Model:
    if manifest.name == "actor.pt":
        return "u3584"
    metadata = json.loads(manifest.read_text())
    if isinstance(metadata, dict) and metadata.get("format") == "hal.play.o59.v1":
        return "o59"
    if isinstance(metadata, dict) and metadata.get("format") == "hal.play.reference.v1":
        return "pi_ref"
    read_training_manifest(manifest)
    return "o65"


def verified_checkpoint(manifest: Path) -> EvaluationCheckpoint:
    if manifest.name == "actor.pt":
        if sha256(manifest) != U3584_ACTOR:
            raise ValueError("unexpected U3584 actor")
        checkpoint = load_evaluation_checkpoint(manifest, device=torch.device("cpu"))
        if checkpoint.policy_sha256 != U3584_POLICY or checkpoint.provenance["update"] != 3584:
            raise ValueError("U3584 policy differs from the evaluated actor")
        return checkpoint
    metadata = json.loads(manifest.read_text())
    if isinstance(metadata, dict) and metadata.get("format") == "hal.play.reference.v1":
        from hal.play.reference import load_reference

        return load_reference(manifest)
    metadata = read_training_manifest(manifest)
    if manifest.name != f"update-{metadata['update']:08d}.json":
        raise ValueError("checkpoint filename and update disagree")
    if metadata["provenance"]["git_sha"] != SOURCE_SHA:
        raise ValueError("checkpoint source revision differs from the bundled O65 source")
    actor = evaluation_actor_path(manifest)
    checkpoint = load_evaluation_checkpoint(actor, device=torch.device("cpu"))
    if checkpoint.model.decoder_precision != "bf16":
        raise ValueError("HAL Play requires the published BF16 O65 actor")
    return checkpoint


def retrieve_checkpoint(
    destination: Path,
    list_names: Callable[[], list[str]],
    download: Callable[[str, Path], None],
    *,
    attempts: int = 5,
) -> Path:
    if attempts < 1:
        raise ValueError("checkpoint retrieval needs a positive attempt count")
    destination.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        names = list_names()
        candidates = [(int(match[1]), name) for name in names if (match := re.fullmatch(r"update-(\d+)\.json", name))]
        if not candidates:
            raise FileNotFoundError("no published O65 update manifests")
        update, name = max(candidates)
        with tempfile.TemporaryDirectory(dir=destination) as temporary:
            staging = Path(temporary)
            manifest = staging / name
            try:
                download(name, manifest)
                metadata = read_training_manifest(manifest)
                if metadata["update"] != update:
                    raise ValueError("checkpoint filename and update disagree")
                actors = [shard for shard in metadata["shards"] if shard["role"] == "actor"]
                if len(actors) != 1:
                    raise ValueError("checkpoint needs a published actor")
                actor_name = actors[0]["name"]
                download(actor_name, staging / actor_name)
                after = staging / "after.json"
                download(name, after)
                if after.read_bytes() != manifest.read_bytes():
                    continue
                after.unlink()
                verified_checkpoint(manifest)
            except FileNotFoundError:
                if attempt + 1 == attempts:
                    raise
                continue
            target = destination / f"update-{update}"
            if target.exists():
                raise FileExistsError(target)
            staging.rename(target)
            # TemporaryDirectory cleans its original path after the rename.
            return target / name
    raise RuntimeError("O65 checkpoint rotated during every retrieval attempt")


def download_latest(destination: Path) -> Path:
    import modal

    volume = modal.Volume.from_name(VOLUME)

    def list_names() -> list[str]:
        return [Path(entry.path).name for entry in volume.iterdir(DIRECTORY)]

    def download(name: str, target: Path) -> None:
        from modal.exception import NotFoundError

        try:
            with target.open("wb") as output:
                for chunk in volume.read_file(f"{DIRECTORY}/{name}"):
                    output.write(chunk)
        except NotFoundError as error:
            raise FileNotFoundError(name) from error

    return retrieve_checkpoint(destination, list_names, download)
