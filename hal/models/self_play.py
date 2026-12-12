"""Condition a percentile policy on episode settings and fit a distributional critic."""

import math
from collections.abc import Mapping
from typing import Literal

import torch
from torch import Tensor
from torch import nn

from hal.models.action_sequence import ActionSequenceConfig
from hal.models.action_sequence import ActionSequenceTransformer
from hal.models.action_sequence import ReturnConditioner
from hal.models.action_sequence import SwiGLU
from hal.models.action_sequence import decoder_rmsnorm
from hal.models.conditioning import ConditioningRanges
from hal.models.controller_codec import CONTROLLER_GROUP_COUNT
from hal.representation.player_identity import PlayerVocabulary

type CriticKind = Literal["hl_gauss", "residual_scalar"]

type DecoderPrecision = Literal["bf16", "fp32"]


def validate_decoder_precision(value: str) -> DecoderPrecision:
    if value == "bf16":
        return "bf16"
    if value == "fp32":
        return "fp32"
    raise ValueError("decoder precision must be bf16 or fp32")


def validate_critic(kind: str, hidden_dim: int, depth: int) -> CriticKind:
    if kind not in ("hl_gauss", "residual_scalar"):
        raise ValueError("critic must be hl_gauss or residual_scalar")
    if type(hidden_dim) is not int or hidden_dim < 1:
        raise ValueError("critic hidden width must be a positive integer")
    if type(depth) is not int or depth < 0:
        raise ValueError("critic depth must be a nonnegative integer")
    return "hl_gauss" if kind == "hl_gauss" else "residual_scalar"


# The critic predicts a categorical distribution over evenly spaced returns and
# trains on HL-Gauss targets (Farebrother et al., 2024). Symmetric support over
# [-2400, 2400] preserves zero-mean uniform initialization while covering
# high-lambda discounted KL costs and shaped 4-stock returns without clipping.
VALUE_LIMIT = 2400.0
VALUE_MIN = -VALUE_LIMIT
VALUE_MAX = VALUE_LIMIT
VALUE_BINS = 120
VALUE_SIGMA = 0.75 * ((VALUE_MAX - VALUE_MIN) / VALUE_BINS)


def value_edges(device: torch.device) -> Tensor:
    # Built on the target device, because CUDA graph capture forbids host copies.
    return torch.linspace(VALUE_MIN, VALUE_MAX, VALUE_BINS + 1, device=device)


def value_centers(device: torch.device) -> Tensor:
    edges = value_edges(device)
    return (edges[1:] + edges[:-1]) / 2


def value_mean(logits: Tensor) -> Tensor:
    """Return the expected value of each categorical value distribution."""
    if logits.shape[-1] != VALUE_BINS:
        raise ValueError("value logits must end in the value bins")
    return (logits.float().softmax(-1) * value_centers(logits.device)).sum(-1)


def value_targets(values: Tensor) -> Tensor:
    """Spread each clipped target as a Gaussian over the bins, then normalize."""
    edges = value_edges(values.device)
    target = values.detach().float().clamp(VALUE_MIN, VALUE_MAX)
    cdf = torch.erf((edges - target[..., None]) / (math.sqrt(2) * VALUE_SIGMA))
    mass = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0)
    return mass / mass.sum(-1, keepdim=True)


def value_cross_entropy(logits: Tensor, values: Tensor) -> Tensor:
    """Return the per-row cross-entropy between logits and HL-Gauss targets."""
    if logits.shape[:-1] != values.shape or logits.shape[-1] != VALUE_BINS:
        raise ValueError("value logits must match targets plus the value bins")
    return -(value_targets(values) * logits.float().log_softmax(-1)).sum(-1)


# Deep residual heads predict in units of the scalar critic loss's value scale, so
# Adam's per-step change in the output layer moves values by useful amounts.
RESIDUAL_VALUE_SCALE = 150.0


class DeepHead(nn.Module):
    """Normalize each input group, then apply pre-norm residual SwiGLU blocks.

    The output layer starts at zero, so a new head adds nothing until it trains.
    """

    def __init__(self, input_widths: tuple[int, ...], hidden_dim: int, depth: int, output_dim: int) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("deep critic heads need at least one block")
        self.input_norms = nn.ModuleList(nn.RMSNorm(width, eps=1e-6) for width in input_widths)
        self.input_projection = nn.Linear(sum(input_widths), hidden_dim)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.RMSNorm(hidden_dim, eps=1e-6), SwiGLU(hidden_dim, 2 * hidden_dim, hidden_dim))
            for _ in range(depth)
        )
        self.output_norm = nn.RMSNorm(hidden_dim, eps=1e-6)
        self.output = nn.Linear(hidden_dim, output_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, groups: tuple[Tensor, ...]) -> Tensor:
        inputs = torch.cat(tuple(norm(group) for norm, group in zip(self.input_norms, groups, strict=True)), -1)
        hidden = self.input_projection(inputs)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output(self.output_norm(hidden))


class QueueResidualHead(nn.Module):
    """Predict a residual baseline from detached features before the ego draw.

    Depth 0 is the residual that run 84fafaef trained, which reads no trunk state.
    Deeper heads also read the normalized trunk state.
    """

    def __init__(self, cfg: ActionSequenceConfig, max_queue: int, hidden_dim: int, depth: int = 0) -> None:
        super().__init__()
        if max_queue < 1 or hidden_dim < 1:
            raise ValueError("critic queue capacity and hidden width must be positive")
        validate_critic("residual_scalar", hidden_dim, depth)
        self.max_queue = max_queue
        self.hidden_dim = hidden_dim
        self.depth = depth
        # The encoder reads the whole queue in order, so each action keeps its
        # firing offset; a pooled mean would keep only the set of actions.
        self.queue_encoder = SwiGLU(max_queue * (4 * cfg.action_embed_dim + 1), hidden_dim, hidden_dim)
        if depth == 0:
            self.residual = SwiGLU(cfg.temporal_d_model + 8 + hidden_dim, hidden_dim, 1, output_bias=True)
            nn.init.zeros_(self.residual.down.weight)
            nn.init.zeros_(self.residual.down.bias)
        else:
            self.deep = DeepHead((cfg.d_model, cfg.temporal_d_model, 8, hidden_dim), hidden_dim, depth, 1)

    def forward(
        self,
        trunk_state: Tensor,
        decoder_state: Tensor,
        condition: Tensor,
        opponent_condition: Tensor,
        queue_embeddings: Tensor,
        queue_lengths: Tensor,
        *,
        validate: bool = True,
    ) -> Tensor:
        batch = decoder_state.shape[0]
        if condition.shape != (batch, 4) or opponent_condition.shape != condition.shape:
            raise ValueError("critic conditions must be [B, 4]")
        if queue_embeddings.ndim != 3 or queue_embeddings.shape[:2] != (batch, self.max_queue):
            raise ValueError("opponent queue must match the critic capacity")
        if queue_lengths.shape != (batch,) or queue_lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("opponent queue lengths must be integer [B]")
        if (
            validate
            and not torch.compiler.is_compiling()
            and bool(((queue_lengths < 0) | (queue_lengths > self.max_queue)).any())
        ):
            raise ValueError("opponent queue length is outside its capacity")
        offsets = torch.arange(self.max_queue, device=decoder_state.device)
        valid = (offsets[None] < queue_lengths[:, None])[..., None]
        frames = torch.cat((torch.where(valid, queue_embeddings.detach(), 0), valid.to(queue_embeddings.dtype)), -1)
        queue = self.queue_encoder(frames.flatten(1))
        if self.depth == 0:
            inputs = torch.cat((decoder_state.detach(), condition, opponent_condition, queue), dim=-1)
            return self.residual(inputs).squeeze(-1).float()
        groups = (trunk_state.detach(), decoder_state.detach(), torch.cat((condition, opponent_condition), -1), queue)
        return RESIDUAL_VALUE_SCALE * self.deep(groups).squeeze(-1).float()


class QueueCritic(nn.Module):
    """Predict a value distribution from trunk and decoder state before the ego draw."""

    def __init__(self, cfg: ActionSequenceConfig, max_queue: int, hidden_dim: int, depth: int = 0) -> None:
        super().__init__()
        validate_critic("hl_gauss", hidden_dim, depth)
        if max_queue < 1:
            raise ValueError("critic queue capacity must be positive")
        self.max_queue = max_queue
        self.hidden_dim = hidden_dim
        self.depth = depth
        # Preserve firing offsets by encoding the whole queue in order.
        self.queue_encoder = SwiGLU(max_queue * (4 * cfg.action_embed_dim + 1), hidden_dim, hidden_dim)
        input_dim = cfg.d_model + cfg.temporal_d_model + 8 + hidden_dim
        if depth == 0:
            # These names and shapes are the v11 checkpoint contract.
            self.head = SwiGLU(input_dim, hidden_dim, VALUE_BINS, output_bias=True)
            nn.init.zeros_(self.head.down.weight)
            nn.init.zeros_(self.head.down.bias)
        else:
            self.deep = DeepHead((cfg.d_model, cfg.temporal_d_model, 8, hidden_dim), hidden_dim, depth, VALUE_BINS)

    def forward(
        self,
        trunk_state: Tensor,
        decoder_state: Tensor,
        condition: Tensor,
        opponent_condition: Tensor,
        queue_embeddings: Tensor,
        queue_lengths: Tensor,
        *,
        validate: bool = True,
    ) -> Tensor:
        batch = decoder_state.shape[0]
        if condition.shape != (batch, 4) or opponent_condition.shape != condition.shape:
            raise ValueError("critic conditions must be [B, 4]")
        if queue_embeddings.ndim != 3 or queue_embeddings.shape[:2] != (batch, self.max_queue):
            raise ValueError("opponent queue must match the critic capacity")
        if queue_lengths.shape != (batch,) or queue_lengths.dtype not in (torch.int32, torch.int64):
            raise ValueError("opponent queue lengths must be integer [B]")
        if (
            validate
            and not torch.compiler.is_compiling()
            and bool(((queue_lengths < 0) | (queue_lengths > self.max_queue)).any())
        ):
            raise ValueError("opponent queue length is outside its capacity")
        offsets = torch.arange(self.max_queue, device=decoder_state.device)
        valid = (offsets[None] < queue_lengths[:, None])[..., None]
        frames = torch.cat((torch.where(valid, queue_embeddings, 0), valid.to(queue_embeddings.dtype)), -1)
        queue = self.queue_encoder(frames.flatten(1))
        if self.depth == 0:
            inputs = torch.cat((trunk_state, decoder_state, condition, opponent_condition, queue), dim=-1)
            return self.head(inputs).float()
        groups = (trunk_state, decoder_state, torch.cat((condition, opponent_condition), -1), queue)
        return self.deep(groups).float()


class SelfPlayTransformer(ActionSequenceTransformer):
    def __init__(
        self,
        cfg: ActionSequenceConfig,
        ranges: ConditioningRanges,
        vocabulary: PlayerVocabulary | None = None,
        *,
        max_opponent_queue: int,
        critic_hidden_dim: int,
        critic_kind: CriticKind = "hl_gauss",
        critic_depth: int = 0,
        decoder_precision: DecoderPrecision = "bf16",
    ) -> None:
        precision = validate_decoder_precision(decoder_precision)
        kind = validate_critic(critic_kind, critic_hidden_dim, critic_depth)
        super().__init__(cfg, vocabulary, live_horizons=())
        self._decoder_precision = precision
        self.ranges = ranges
        self.critic_kind = kind
        with torch.random.fork_rng(devices=[]):
            self.temporal.return_conditioner = ReturnConditioner(cfg, ranges)
            self.percentile_head = SwiGLU(cfg.d_model, cfg.value_hidden_dim, 65, output_bias=True)
            self.critic = (
                QueueCritic(cfg, max_opponent_queue, critic_hidden_dim, critic_depth)
                if kind == "hl_gauss"
                else QueueResidualHead(cfg, max_opponent_queue, critic_hidden_dim, critic_depth)
            )
        self.percentile_head.requires_grad_(False)
        # The residual critic retains and trains the BC baseline.
        self.value_head.requires_grad_(kind == "residual_scalar")

    @property
    def decoder_precision(self) -> DecoderPrecision:
        return self._decoder_precision

    def load_bc_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Add zero conditioner columns while loading BC weights.

        Validate BC keys and tensor sizes before applying the converted state.
        """
        expected = {name for name in self.state_dict() if not name.startswith("critic.")}
        if state.keys() != expected:
            raise ValueError(
                f"BC tensor keys mismatch: missing={sorted(expected - state.keys())}, extra={sorted(state.keys() - expected)}"
            )
        name = "temporal.return_conditioner.embedding.weight"
        old = state[name]
        if old.shape != (self.cfg.return_embed_dim, 1):
            raise ValueError("BC conditioner must have exactly one input column")
        converted = dict(state)
        converted[name] = torch.cat((old, old.new_zeros(old.shape[0], 3)), dim=1)
        converted.update({key: value for key, value in self.state_dict().items() if key.startswith("critic.")})
        self.load_state_dict(converted, strict=True)

    def critic_parameters(self) -> tuple[nn.Parameter, ...]:
        if self.critic_kind == "residual_scalar":
            return (*self.value_head.parameters(), *self.critic.parameters())
        return tuple(self.critic.parameters())

    def actor_parameters(self) -> tuple[nn.Parameter, ...]:
        excluded = {id(parameter) for parameter in self.critic_parameters()}
        return tuple(
            parameter for parameter in self.parameters() if parameter.requires_grad and id(parameter) not in excluded
        )

    def critic_logits(
        self,
        trunk_state: Tensor,
        decoder_state: Tensor,
        condition: Tensor,
        opponent_condition: Tensor,
        opponent_queue: Tensor,
        opponent_queue_lengths: Tensor,
        *,
        fixed_critic: bool = False,
        validate: bool = True,
    ) -> Tensor:
        """Return value logits; gradients reach the policy network through the given states.

        Callers detach both states for critic fitting and the decoder state for the
        actor's value loss. With fixed_critic, the critic's own parameters receive no
        gradient, so that value loss trains only the trunk.
        """
        if not isinstance(self.critic, QueueCritic):
            raise ValueError("value logits require an HL-Gauss critic")
        if trunk_state.ndim != 2 or trunk_state.shape[1] != self.cfg.d_model:
            raise ValueError("critic trunk state must be [B, d_model]")
        if decoder_state.shape != (trunk_state.shape[0], self.cfg.temporal_d_model):
            raise ValueError("critic decoder state must be [B, temporal_d_model]")
        if opponent_queue.shape != (trunk_state.shape[0], self.critic.max_queue, CONTROLLER_GROUP_COUNT):
            raise ValueError("opponent queue must be [B, max_queue, controller_groups]")
        if opponent_queue.dtype not in (torch.int32, torch.int64):
            raise ValueError("opponent queue must contain integer controller factors")
        with torch.autocast(device_type=trunk_state.device.type, enabled=False):
            dtype = self.critic.queue_encoder.up.weight.dtype
            inputs = (
                decoder_rmsnorm(trunk_state.float()).to(dtype),
                decoder_state.to(dtype),
                condition.to(dtype),
                opponent_condition.to(dtype),
                self.codec.embed_frame(opponent_queue).detach().to(dtype),
                opponent_queue_lengths,
            )
            if not fixed_critic:
                return self.critic(*inputs, validate=validate)
            parameters = {name: value.detach() for name, value in self.critic.named_parameters()}
            return torch.func.functional_call(self.critic, parameters, inputs, {"validate": validate})

    def self_play_value(
        self,
        trunk_state: Tensor,
        decoder_state: Tensor,
        condition: Tensor,
        opponent_condition: Tensor,
        opponent_queue: Tensor,
        opponent_queue_lengths: Tensor,
        *,
        validate: bool = True,
    ) -> Tensor:
        if not isinstance(self.critic, QueueResidualHead):
            return value_mean(
                self.critic_logits(
                    trunk_state,
                    decoder_state,
                    condition,
                    opponent_condition,
                    opponent_queue,
                    opponent_queue_lengths,
                    validate=validate,
                )
            )
        if trunk_state.ndim != 2 or trunk_state.shape[1] != self.cfg.d_model:
            raise ValueError("critic trunk state must be [B, d_model]")
        if decoder_state.shape != (trunk_state.shape[0], self.cfg.temporal_d_model):
            raise ValueError("critic decoder state must be [B, temporal_d_model]")
        if opponent_queue.shape != (trunk_state.shape[0], self.critic.max_queue, CONTROLLER_GROUP_COUNT):
            raise ValueError("opponent queue must be [B, max_queue, controller_groups]")
        if opponent_queue.dtype not in (torch.int32, torch.int64):
            raise ValueError("opponent queue must contain integer controller factors")
        with torch.autocast(device_type=trunk_state.device.type, enabled=False):
            features = decoder_rmsnorm(trunk_state.detach().float()).to(self.value_head.up.weight.dtype)
            base = self.value_head(features).squeeze(-1).float()
            queue = self.codec.embed_frame(opponent_queue).detach().to(features.dtype)
            residual = self.critic(
                features,
                decoder_state.detach().to(features.dtype),
                condition.to(features.dtype),
                opponent_condition.to(features.dtype),
                queue,
                opponent_queue_lengths,
                validate=validate,
            )
        return base + residual


def validate_executed_offsets(
    supervised_offsets: tuple[int, ...],
    configurations: tuple[tuple[int, int], ...],
) -> None:
    if (
        not supervised_offsets
        or any(isinstance(offset, bool) or not isinstance(offset, int) or offset < 1 for offset in supervised_offsets)
        or tuple(sorted(set(supervised_offsets))) != supervised_offsets
    ):
        raise ValueError("supervised offsets must be positive, sorted, and unique")
    if not configurations or len(set(configurations)) != len(configurations):
        raise ValueError("decision configurations must be nonempty and unique")
    for delay, replan in configurations:
        if (
            isinstance(delay, bool)
            or not isinstance(delay, int)
            or delay < 0
            or isinstance(replan, bool)
            or not isinstance(replan, int)
            or replan not in (2, 4)
        ):
            raise ValueError("decision delay must be nonnegative and replan must be 2 or 4")
        missing = set(range(delay + 1, delay + replan + 1)) - set(supervised_offsets)
        if missing:
            raise ValueError(f"D={delay}, R={replan} executes unsupervised offsets {sorted(missing)}")
