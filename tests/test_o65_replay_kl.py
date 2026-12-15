import importlib.util
from pathlib import Path

import pytest
import torch
from test_self_play_model import model

from hal.eval.self_play_policy import PlayerCondition
from hal.inference.decision_decoder import DecisionDecoder
from hal.inference.kv_cache import DualBlockRestartCache
from hal.models.controller_codec import CONTROLLER_DECODE_ORDER
from hal.models.controller_codec import CONTROLLER_GROUP_INDEX
from hal.models.window_replay import replay_windows
from hal.models.window_replay import validate_replay_inputs
from hal.wire import ACTION_DIM

_SPEC = importlib.util.spec_from_file_location(
    "o65_replay_kl", Path(__file__).parents[1] / "notebooks/o65_replay_kl.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
block_slots = _MODULE.block_slots
factor_kl = _MODULE.factor_kl
summary = _MODULE.summary


@pytest.mark.parametrize("replan", [2, 4])
@torch.inference_mode()
def test_replay_queue_tail_masks_and_block_history_match_live_decoder(replan: int) -> None:
    torch.manual_seed(73)
    policy = model()
    condition = PlayerCondition(replan=replan)
    length = 403
    commands = policy.codec.quantize(torch.rand(length, ACTION_DIM))
    tokens = torch.randn(1, length, policy.cfg.d_model)
    observed = torch.zeros(1, length, 4, dtype=torch.long)
    frame_count, decision_count = 0, 0
    blocks = {}
    for block in range(0, length - condition.delay - 1, 128):
        slots = block_slots(policy, commands, condition, block)
        start, end = max(0, block - 128), min(length, block + 128)
        hidden = policy.trunk.forward_dense(tokens[:, start:end], torch.zeros(1, dtype=torch.long), force_dense=True)
        validate_replay_inputs(policy, hidden, observed[:, start:end], slots)
        output = replay_windows(policy, hidden, observed[:, start:end], slots, grad=False)
        positions = slots.positions_WK[0] + start
        for slot, position in enumerate(positions.tolist()):
            torch.testing.assert_close(slots.forced_queue_WKD4[0, slot], commands[position + 1 : position + 9])
            for offset in range(4):
                executed = offset < replan and position + 9 + offset < length
                assert bool(slots.executed_WKF[0, slot, 4 * offset : 4 * offset + 4].all()) == executed
                if executed:
                    torch.testing.assert_close(
                        slots.sampled_actions_WK44[0, slot, offset], commands[position + 9 + offset]
                    )
        torch.testing.assert_close(
            slots.condition_WK4[..., 3], torch.full_like(slots.delay_WK, 0.9, dtype=torch.float32)
        )
        assert not bool(factor_kl(output, output).any())
        frame_count += int(output.factor_mask_WKF[..., ::4].sum())
        decision_count += positions.numel()
        blocks[block] = slots, output
    assert frame_count == length - condition.delay - 1
    assert decision_count == (frame_count + replan - 1) // replan
    result = summary(decision_count, frame_count, torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert result["kl_per_frame"] == pytest.approx(10 / frame_count)
    assert result["kl_per_head"] == pytest.approx(
        dict(zip(CONTROLLER_DECODE_ORDER, [value / frame_count for value in (1, 2, 3, 4)], strict=True))
    )

    cache = DualBlockRestartCache(policy, 1, torch.device("cpu"))
    decoder = DecisionDecoder(policy, ((8, replan),), compiled=False)
    order = [CONTROLLER_GROUP_INDEX[name] for name in CONTROLLER_DECODE_ORDER]
    for frame in range(385):
        hidden = cache.append(tokens[:, frame : frame + 1])
        if frame not in (0, 124, 128, 252, 256, 384):
            continue
        block = frame // 128 * 128
        slots, output = blocks[block]
        slot = (frame - block) // replan
        live = decoder(
            hidden,
            observed[:, frame],
            slots.forced_queue_WKD4[:, slot],
            torch.zeros(1),
            slots.delay_WK[:, slot],
            slots.replan_WK[:, slot],
            torch.full((replan, 4, 1), 0.5),
            sampled_offsets=replan,
            sampled_actions=slots.sampled_actions_WK44[:, slot, :replan],
            history=cache.memory(),
            percentile=torch.tensor([condition.percentile]),
        )
        expected = live.log_probs[..., order].flatten(-2)
        torch.testing.assert_close(output.log_probs_WKF[:, slot, : 4 * replan], expected, atol=2e-5, rtol=2e-5)
