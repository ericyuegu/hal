"""Count rapid edge catches across rollout boundaries without using future frames."""

from __future__ import annotations

import torch
from torch import Tensor

from experiments.o65.policy import NATIVE_COLUMN_LAYOUT
from experiments.o65.policy import FrameStore
from hal.sim import native

WINDOW = 240
EDGE_CATCH = 252


def history(matches: int, device: torch.device) -> Tensor:
    return torch.zeros(WINDOW, matches, 2, dtype=torch.bool, device=device)


@torch.no_grad()
def repeated_catches(store: FrameStore, first: Tensor, previous: Tensor) -> tuple[Tensor, Tensor]:
    """Return event flags in store coordinates and the last 240 frames of eligible history.

    first is the index of the first newly appended frame for each match.
    Past catches count toward the threshold regardless of opponent position.
    Only the catch being charged requires a vulnerable opponent toward center.
    """
    records = store.records
    device = records.device
    capacity, matches = records.shape[:2]
    fields = native.FRAME_DTYPE.fields
    if fields is None:
        raise RuntimeError("missing native record fields")
    columns = records[..., : 4 * len(native.OBSERVATION_FIELDS)].view(torch.int32)

    def pair(suffix: str) -> Tensor:
        return torch.stack([columns[..., NATIVE_COLUMN_LAYOUT[f"p{s}_{suffix}"][0]] for s in (1, 2)], -1)

    t = torch.arange(capacity, device=device)[:, None]
    active = (t >= first) & (t < store.lengths)
    reset = records[..., fields["reset"][1]].bool().clone()
    reset[1:] |= store.flags[:-1].any(-1)
    state = pair("action")
    x = pair("position_x").view(torch.float32)
    percent = pair("percent").view(torch.float32)
    stock = pair("stock")
    changed = reset.clone()
    changed[1:] |= ((percent[1:] != percent[:-1]) | (stock[1:] != stock[:-1])).any(-1)
    # A change erases earlier catches. A new catch on that same frame still counts.
    barrier = torch.where(active & changed, t + WINDOW, 0).cummax(0).values
    caught = torch.zeros_like(state, dtype=torch.bool)
    caught[1:] = (state[1:] == EDGE_CATCH) & (state[:-1] != EDGE_CATCH)
    caught &= (active & ~reset)[..., None]
    # Offset the time axis to place each lane's history directly before its first frame.
    events = torch.zeros(capacity + WINDOW, matches, 2, device=device, dtype=torch.bool)
    events[WINDOW:] = caught
    offsets = torch.arange(WINDOW, device=device)[:, None]
    lanes = torch.arange(matches, device=device)[None]
    events[first + offsets, lanes] = previous
    sums = torch.zeros(len(events) + 1, matches, 2, dtype=torch.int32, device=device)
    torch.cumsum(events, 0, dtype=torch.int32, out=sums[1:])
    count = sums[WINDOW + 1 :] - sums[torch.maximum(t, barrier), lanes]
    # Window is inclusive. Four catches exactly 240 frames apart qualify.
    eligible = caught & (count >= 4)
    center = (x < x.flip(-1)) == (x < 0)
    vulnerable = pair("hurtbox_state").flip(-1) == 0
    eligible[1:] &= center[:-1] & vulnerable[:-1]
    tail = store.lengths + offsets
    carry = events[tail, lanes] & (tail >= barrier[-1])[..., None]
    return eligible, carry
