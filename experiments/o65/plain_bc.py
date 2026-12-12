"""Export the frozen O62 XY control for O65 cross-play."""

import math
from dataclasses import replace
from pathlib import Path

import torch

from hal.data.feature_stats import load_consolidated_mixture_stats
from hal.data.schema import SCHEMA_VERSION
from hal.eval.self_play_checkpoint import save_evaluation_checkpoint
from hal.eval.self_play_checkpoint import sha256
from hal.inference.action_sequence_artifact import source_stats_paths
from hal.models.action_sequence import ActionSequenceConfig
from hal.models.action_sequence import ActionSequenceTransformer
from hal.models.conditioning import ConditioningRanges
from hal.models.self_play import DecoderPrecision
from hal.models.self_play import SelfPlayTransformer
from hal.representation.player_identity import vocabulary_from_checkpoint_buffer

O62_SHA256 = "7d21ebb0b416af2e0d11ecbf0a5ecedd24348b8bc74636b7167762498844cfbd"
STATS_SHA256 = "6870bda6c0970826f6467407647cf9bb5901ef246b6947d87518db67252cdde3"


def as_opponent(bc: ActionSequenceTransformer, *, precision: DecoderPrecision = "bf16") -> SelfPlayTransformer:
    """Add the O65 interface with zero modulation, preserving every BC action weight."""
    if bc.cfg.return_conditioning or bc.cfg.return_embed_dim:
        raise ValueError("expected plain BC without a return embedding")
    state = bc.state_dict()
    vocabulary = vocabulary_from_checkpoint_buffer(state["player_code_bytes"].numpy())
    policy = SelfPlayTransformer(
        replace(bc.cfg, return_conditioning=True, return_embed_dim=1),
        ConditioningRanges((math.log(0.01), math.log(100)), (8, 20), (2, 4)),
        vocabulary,
        max_opponent_queue=24,
        critic_hidden_dim=128,
        critic_kind="residual_scalar",
        decoder_precision=precision,
    )
    added = ("percentile_head.", "temporal.return_conditioner.")
    converted = {k: torch.zeros_like(v) for k, v in policy.state_dict().items() if k.startswith(added)}
    converted.update({k: v for k, v in policy.state_dict().items() if k.startswith("critic.")})
    policy.load_state_dict(state | converted, strict=True)
    return policy.eval().requires_grad_(False)


def export(source: Path, output: Path) -> None:
    if sha256(source) != O62_SHA256:
        raise ValueError("expected O62 XY update 16384")
    raw = torch.load(source, map_location="cpu", weights_only=False)
    saved = raw["cfg"]
    paths = source_stats_paths(tuple(saved["source_names"]), None)
    if len(paths) != 1 or sha256(paths[0]) != STATS_SHA256:
        raise ValueError("O62 statistics mismatch")
    stats = load_consolidated_mixture_stats(paths, (1.0,), expected_mds_schema_version=SCHEMA_VERSION)
    cfg = ActionSequenceConfig(
        **saved["architecture"],
        player_vocab_size=saved["player_vocab_size"],
        player_vocab_sha256=saved["player_vocab_sha256"],
        depth_alpha=saved["depth_alpha"],
        hidden_std_multiplier=saved["hidden_std_multiplier"],
        return_conditioning=saved["return_conditioning"],
    )
    state = raw["model"]
    vocab = vocabulary_from_checkpoint_buffer(state["player_code_bytes"].numpy())
    bc = ActionSequenceTransformer(cfg, vocab, live_horizons=())
    bc.load_state_dict(state, strict=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(65)
        opponent = as_opponent(bc)
    save_evaluation_checkpoint(
        output,
        opponent,
        stats,
        provenance={
            "reference_sha256": O62_SHA256,
            "git_sha": raw["provenance"]["git_sha"],
            "update": raw["step"] + 1,
            "data_manifests": raw["provenance"]["source_manifest_sha256"],
            "statistics_sha256": STATS_SHA256,
            "source": "O62 plain BC XY with zero O65 modulation",
        },
    )


if __name__ == "__main__":
    import tyro

    tyro.cli(export)
