import pytest
import torch

from experiments.o65 import ledge
from experiments.o65.policy import LANE
from experiments.o65.policy import LENGTH
from experiments.o65.policy import NATIVE_COLUMN_LAYOUT
from experiments.o65.policy import SIDE
from experiments.o65.policy import START
from experiments.o65.policy import DenseRollout
from experiments.o65.policy import FrameStore
from experiments.o65.trainer import TrainConfig
from experiments.o65.trainer import training_frame_rewards
from hal.sim import native


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_rapid_catches_and_reward(device: str) -> None:
    dev = torch.device(device)
    prev = ledge.history(8, dev)
    offsets = torch.tensor([1, 5, 9, 1, 7, 3, 20, 10], device=dev)
    store = FrameStore(280, 8, dev)

    def col(name: str) -> torch.Tensor:
        return store.records[..., :284].view(torch.int32)[..., NATIVE_COLUMN_LAYOUT[name][0]]

    col("p1_position_x").view(torch.float32).fill_(-70)
    col("p2_position_x").view(torch.float32).fill_(70)
    for i, k in enumerate(offsets.tolist()):
        col("p1_action")[[k, k + 80, k + 160, k + 240], i] = 252
    col("p1_action")[1, 3] = 0
    col("p1_action")[1:3, 0] = 252
    col("p1_percent").view(torch.float32)[100:, 1] = 0.5
    col("p2_stock")[90:, 2] = 1
    col("p2_hurtbox_state")[7 + 239, 4] = 2
    col("p2_position_x").view(torch.float32)[3 + 239, 5] = -80
    store.flags[200, 6, 1] = True
    fields = native.FRAME_DTYPE.fields
    assert fields
    store.records[180, 7, fields["reset"][1]] = 1
    store.lengths.copy_(offsets + 241)
    orig = store.records.clone()
    mask, carry = ledge.repeated_catches(store, offsets, prev)
    assert mask.nonzero().tolist() == [[241, 0, 0]]
    assert torch.equal(orig, store.records)
    assert carry[:, 0, 0].sum() == 3
    # Re-evaluate the last frame across a rollout boundary.
    store.lengths -= 1
    before, h = ledge.repeated_catches(store, offsets, prev)
    assert not before.any()
    start = store.lengths.clone()
    store.lengths += 1
    after, h2 = ledge.repeated_catches(store, start, h)
    assert torch.equal(after, mask) and torch.equal(carry, h2)
    table = DenseRollout(64, store)
    ids = torch.tensor([0, 1], device=dev)
    table.integers[ids, SIDE] = ids
    table.integers[ids, START] = 237
    table.integers[ids, LENGTH] = 2
    table.integers[ids, LANE] = 0
    table.duration[ids] = 4
    table.ledge_cost = mask.float() * 0.6
    expected = torch.tensor([[0, 0, -0.6, 0], [0, 0, 0.6, 0]], device=dev)
    torch.testing.assert_close(training_frame_rewards(table, ids, 0.1), expected)
    table.duration[ids] = 2
    assert not training_frame_rewards(table, ids, 0.1).any()


@pytest.mark.parametrize("cost", [-0.1, float("nan"), float("inf")])
def test_bad_penalty(cost: float) -> None:
    with pytest.raises(ValueError, match="ledge_penalty"):
        TrainConfig(ledge_penalty=cost)
