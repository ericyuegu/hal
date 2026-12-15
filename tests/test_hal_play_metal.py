"""Replay the same match twice on Metal after staging the U3584 release actor."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from hal.play.checkpoint import verified_checkpoint
from hal.play.conditioning import U3584_CONDITION
from hal.play.o59_inference import O59Policy
from hal.sim.native import OBSERVATION_FIELDS
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import Slot

# PyTorch FP32 with block restarts, seed 42, player two, masked identity.
REFERENCE = {
    1: "875704b1ce25173329175f63c5a04f91e20de268e3182b0e88659e19eb39d0a6",
    2: "0c65e7ba78c894dba8146be8d7d2dd2b959aed093616a887cf9b935550f32561",
    3: "7110a2fb04ba09eb063c3b7e203c6cfe0c99243a54c9b737ac8359833c539287",
    4: "8edddb68f12ae223ac6cdc243f108da61fc0eb7d652cb7c4f04b6a0619a9c5b9",
}


@pytest.mark.integration
@pytest.mark.parametrize("interval", REFERENCE)
@torch.inference_mode()
def test_u3584_metal_decisions_and_rematch(interval: int) -> None:
    with np.load(Path(__file__).parent / "fixtures/hal_play_frames.npz", allow_pickle=False) as loaded:
        data = dict(loaded)
    slot = Slot(0, 2)
    checkpoint = verified_checkpoint(Path("hal/play/u3584/actor.pt"))
    policy = O59Policy(checkpoint, (2,), seed=42, backend="mps", delay=18, replan=interval)
    try:
        policy.set_conditioning(U3584_CONDITION)
        policy.warmup()
        for game in range(2):
            if game:
                policy.restart(42, (0,))
            outputs = []
            for frame, action in enumerate(data["input"]):
                flat = {name: data[name][frame].item() for name in OBSERVATION_FIELDS}
                outputs.append(policy.due_actions()[slot][0].copy())
                policy.plan_rows({slot: [ObservationRow(frame, flat, action, reset=frame == 0)]})
            policy.finish_game()
            assert hashlib.sha256(np.stack(outputs).astype("<f4").tobytes()).hexdigest() == REFERENCE[interval]
    finally:
        policy.close()
