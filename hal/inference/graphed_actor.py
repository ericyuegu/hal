"""Capture window replay, the actor objective and backward at fixed shapes."""

from collections.abc import Callable
from dataclasses import fields

import torch
from torch import Tensor
from torch import nn

from hal.inference.cuda_graph import CapturedCall
from hal.inference.cuda_graph import CapturePool
from hal.models.replay_actor import ActorLoss
from hal.models.replay_actor import ActorTargets
from hal.models.replay_actor import actor_loss
from hal.models.replay_actor import validate_actor_targets
from hal.models.window_replay import ReplayCriticFeatures
from hal.models.window_replay import ReplayOutput

type ValueLogits = Callable[[ReplayCriticFeatures], Tensor | None]


def _target_tensors(targets: ActorTargets, *, use_log_ref: bool, use_weights: bool) -> tuple[Tensor, ...]:
    reference = targets.reference_log_distributions if use_log_ref else targets.reference_distributions
    if reference is None or len(reference) != 4:
        raise ValueError("actor capture requires four reference distributions")
    weights = (
        targets.opponent_weights_WK
        if use_weights and targets.opponent_weights_WK is not None
        else torch.ones_like(targets.kl_coefficient_WK)
    )
    return (
        targets.behavior_log_probs_WKF,
        targets.advantages_WK,
        targets.selected_WK,
        targets.kl_coefficient_WK,
        *reference,
        targets.advantage_mean,
        targets.advantage_sigma,
        targets.denominator,
        targets.value_targets_WK,
        targets.value_coefficient,
        weights,
    )


def _targets(tensors: tuple[Tensor, ...], *, use_log_ref: bool, use_weights: bool) -> ActorTargets:
    reference = tensors[4:8]
    return ActorTargets(
        tensors[0],
        tensors[1],
        tensors[2],
        tensors[3],
        () if use_log_ref else reference,
        tensors[8],
        tensors[9],
        tensors[10],
        tensors[11],
        tensors[12],
        opponent_weights_WK=tensors[13] if use_weights else None,
        reference_log_distributions=reference if use_log_ref else None,
    )


class GraphedActorStep:
    """Capture replay and backward with persistent inputs and gradient buffers.

    Compile the decoder with triton.cudagraphs=False and
    emulate_precision_casts=True. Keep the trunk eager to meet Torch 2.11 proxy
    precision limits. Release earlier eager autograd graphs before capture,
    because their leaf gradient nodes retain the original CUDA stream.
    Capture validates initial targets; backward checks input shapes, dtypes and
    gradient storage before replaying the graph.
    """

    def __init__(
        self,
        forward: Callable[[tuple[Tensor, ...]], ReplayOutput],
        value_logits: ValueLogits,
        inputs: tuple[Tensor, ...],
        targets: ActorTargets,
        parameters: tuple[nn.Parameter, ...],
        *,
        clip_epsilon: float = 0.2,
        pool: CapturePool | None = None,
    ) -> None:
        if not 0 < clip_epsilon < 1:
            raise ValueError("clip epsilon must be finite and between zero and one")
        if torch.is_inference_mode_enabled():
            raise ValueError("actor capture requires autograd outside inference_mode")
        if not inputs or not inputs[0].is_cuda or not parameters:
            raise ValueError("actor capture requires CUDA inputs and actor parameters")
        self.use_log_ref = targets.reference_log_distributions is not None
        self.use_weights = targets.opponent_weights_WK is not None
        reference = targets.reference_log_distributions if self.use_log_ref else targets.reference_distributions
        if reference is None or len(reference) != 4:
            raise ValueError("actor capture requires four reference distributions")
        device = inputs[0].device
        if any(not p.requires_grad or p.device != device for p in parameters):
            raise ValueError("actor parameters must require gradients on the input device")
        self.parameters = parameters
        self.input_count = len(inputs)
        self._has_run = False
        static = tuple(
            t.detach().clone()
            for t in (*inputs, *_target_tensors(targets, use_log_ref=self.use_log_ref, use_weights=self.use_weights))
        )
        self.static_inputs = static
        with torch.no_grad():
            validate_actor_targets(
                forward(static[: self.input_count]),
                _targets(static[self.input_count :], use_log_ref=self.use_log_ref, use_weights=self.use_weights),
            )
        # Graph replay writes into these gradient buffers at fixed addresses.
        original_gradients = tuple(p.grad for p in parameters)
        self.gradients = tuple(torch.zeros_like(p) for p in parameters)
        for parameter, gradient in zip(parameters, self.gradients, strict=True):
            parameter.grad = gradient

        def backward() -> tuple[ActorLoss, ReplayOutput]:
            for gradient in self.gradients:
                gradient.zero_()
            with torch.enable_grad():
                output = forward(static[: self.input_count])
                result = actor_loss(
                    output,
                    value_logits(output.features),
                    _targets(static[self.input_count :], use_log_ref=self.use_log_ref, use_weights=self.use_weights),
                    clip_epsilon=clip_epsilon,
                )
                result.loss.backward()
            detached = ReplayOutput(
                output.log_probs_WKF.detach(),
                tuple(p.detach() for p in output.log_distributions),
                output.factor_mask_WKF,
                output.features.detached(),
            )
            return ActorLoss(*(getattr(result, field.name).detach() for field in fields(result))), detached

        ready = False
        try:
            self.captured = CapturedCall(backward, static, self.gradients, device=device, pool=pool)
            ready = True
        finally:
            if not ready:
                for parameter, gradient in zip(parameters, original_gradients, strict=True):
                    parameter.grad = gradient

    def backward(self, inputs: tuple[Tensor, ...], targets: ActorTargets) -> ActorLoss:
        if len(inputs) != self.input_count:
            raise ValueError("actor input count differs from capture")
        if (targets.reference_log_distributions is not None) != self.use_log_ref:
            raise ValueError("actor target reference representation differs from capture")
        if (targets.opponent_weights_WK is not None) != self.use_weights:
            raise ValueError("actor target opponent-weight mode differs from capture")
        values = (*inputs, *_target_tensors(targets, use_log_ref=self.use_log_ref, use_weights=self.use_weights))
        if any(
            source.shape != target.shape or source.dtype != target.dtype or source.device != target.device
            for source, target in zip(values, self.static_inputs, strict=True)
        ):
            raise ValueError("actor input shape, dtype or device differs from capture")
        if any(
            parameter.grad is not gradient for parameter, gradient in zip(self.parameters, self.gradients, strict=True)
        ):
            raise ValueError("captured actor gradient storage changed; do not set gradients to None")
        result, _ = self.captured(values)
        self._has_run = True
        return ActorLoss(*(getattr(result, field.name).clone() for field in fields(result)))

    def evaluation(self) -> ReplayOutput:
        """Copy the most recent replay's outputs without another model pass."""
        if not self._has_run:
            raise RuntimeError("actor evaluation requires a completed backward pass")
        if self.captured.pool is not None:
            self.captured.pool.check_stream()
        output = self.captured.output[1]
        return ReplayOutput(
            output.log_probs_WKF.clone(),
            tuple(p.clone() for p in output.log_distributions),
            output.factor_mask_WKF.clone(),
            ReplayCriticFeatures(*(getattr(output.features, field.name).clone() for field in fields(output.features))),
        )
