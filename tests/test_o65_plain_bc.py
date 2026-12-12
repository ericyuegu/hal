from dataclasses import replace

import pytest
import torch
from test_o65_evaluation import small_model

from experiments.o65.plain_bc import as_opponent
from hal.inference.decision_decoder import DecisionDecoder
from hal.models.action_sequence import ActionSequenceTransformer
from hal.representation.player_identity import PlayerVocabulary
from hal.wire import ACTION_DIM


@pytest.mark.parametrize("delay", [8, 18])
@torch.inference_mode()
def test_plain_opponent_preserves_unconditional_probabilities(delay: int) -> None:
    torch.manual_seed(413)
    cfg = replace(small_model().cfg, return_conditioning=False, return_embed_dim=0, head_offsets=tuple(range(1, 29)))
    horizon = delay + 4
    bc = ActionSequenceTransformer(cfg, PlayerVocabulary(()), live_horizons=(horizon,)).eval()
    policy = as_opponent(bc, precision="fp32")
    hidden = torch.randn(1, 16, cfg.d_model)
    observed = bc.codec.quantize(torch.rand(1, ACTION_DIM))
    queue = bc.codec.quantize(torch.rand(1, delay, ACTION_DIM))
    draws = torch.rand(horizon, 4, 1)
    indices, logits = bc.temporal.sample_indices_with_logits(
        hidden,
        observed,
        tuple(range(1, horizon + 1)),
        torch.zeros(1),
        torch.tensor([False]),
        argmax=False,
        uniforms=draws,
        forced_prefix=queue,
    )
    decoder = DecisionDecoder(policy, ((delay, 4),), compiled=False)
    for u in (0.1, 0.95):
        result = decoder(
            hidden,
            observed,
            queue,
            torch.tensor([u]),
            torch.tensor([delay]),
            torch.tensor([4]),
            draws[delay:],
            sampled_offsets=4,
            percentile=torch.tensor([u]),
        )
        torch.testing.assert_close(result.actions, indices[:, delay:])
        for group, scores in enumerate(logits):
            torch.testing.assert_close(
                result.distributions[group], scores[:, delay:].float().softmax(-1), atol=1e-5, rtol=1e-4
            )


def test_zero_modulation_is_independent_of_conditions_in_bfloat16() -> None:
    cfg = replace(small_model().cfg, return_conditioning=False, return_embed_dim=0)
    policy = as_opponent(ActionSequenceTransformer(cfg, PlayerVocabulary(())))
    decoder = DecisionDecoder(policy, ((8, 4),), compiled=False)
    hidden = torch.randn(1, 16, cfg.d_model)
    observed = policy.codec.quantize(torch.rand(1, ACTION_DIM))
    queue = policy.codec.quantize(torch.rand(1, 8, ACTION_DIM))
    draws = torch.rand(4, 4, 1)
    with torch.inference_mode():
        a, b = [
            decoder(
                hidden,
                observed,
                queue,
                torch.tensor([v]),
                torch.tensor([8]),
                torch.tensor([4]),
                draws,
                sampled_offsets=4,
                percentile=torch.tensor([v]),
            )
            for v in (0.1, 0.95)
        ]
    torch.testing.assert_close(a.actions, b.actions, rtol=0, atol=0)
    torch.testing.assert_close(a.log_probs, b.log_probs, rtol=0, atol=0)
