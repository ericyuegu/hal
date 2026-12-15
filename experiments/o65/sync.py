"""Single-node synchronous PPO. Each rank owns whole simulator shards."""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import Tensor


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def shard_range(count: int, worker: int, size: int) -> range:
    if not 0 <= worker < size or count <= 0 or count % size:
        raise ValueError("each rank needs the same positive number of simulator shards")
    width = count // size
    return range(worker * width, (worker + 1) * width)


def global_sum(value: Tensor) -> Tensor:
    if world_size() > 1:
        dist.all_reduce(value)
    return value


def step_count(local: int, device: torch.device) -> int:
    if world_size() == 1:
        return local
    # Reset gaps can change the number of live windows. All ranks must enter
    # the same optimizer steps, even when local counts differ.
    bounds = torch.tensor([local, -local], device=device)
    dist.all_reduce(bounds, op=dist.ReduceOp.MAX)
    maximum, negative_min = bounds.tolist()
    if negative_min == 0:
        raise ValueError("distributed learner has no local windows")
    return maximum


@torch.no_grad()
def sum_gradients(parameters: tuple[torch.nn.Parameter, ...]) -> None:
    """Losses already use global decision counts. Sum once before clipping."""
    if world_size() == 1:
        return
    grads = [p.grad for p in parameters if p.grad is not None]
    if len(grads) != len(parameters):
        raise ValueError("synchronous PPO requires a dense gradient for each parameter")
    buffer = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(buffer)
    for grad, part in zip(grads, buffer.split([g.numel() for g in grads]), strict=True):
        grad.copy_(part.view_as(grad))


@torch.no_grad()
def verify_replicas(model: torch.nn.Module, update: int, steps: int) -> None:
    """Check exact agreement at startup and each checkpoint without overwriting a peer."""
    if world_size() == 1:
        return
    parameters = tuple(model.parameters())
    device = parameters[0].device
    cursor = torch.tensor([update, steps], device=device)
    valid = torch.ones((), device=device, dtype=torch.int32)
    for local in (cursor, torch.cat([p.reshape(-1) for p in parameters])):
        reference = local.clone()
        dist.broadcast(reference, src=0)
        valid.mul_((reference == local).all())
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not bool(valid):
        raise ValueError("model weights or training cursors differ across PPO ranks")
