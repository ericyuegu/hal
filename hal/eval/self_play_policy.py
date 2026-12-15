"""Run conditioned actors frame by frame in synchronous Dolphin and MSL matches."""

import hashlib
import math
from collections import deque
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from scipy.special import betaincinv
from scipy.special import ndtr
from torch import Tensor

from hal.data.feature_stats import FeatureStats
from hal.data.schema import MDS_PER_FRAME_DTYPES
from hal.inference.column_context import ColumnContextBuilder
from hal.inference.decision_decoder import DecisionDecoder
from hal.inference.kv_cache import DualBlockRestartCache
from hal.models.self_play import SelfPlayTransformer
from hal.representation.observations import project_observation_columns
from hal.sim.native import OBSERVATION_FIELDS
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import PolicyRuntimeSpec
from hal.sim.rollout import Slot
from hal.wire import ACTION_DIM


@dataclass(frozen=True, slots=True)
class PercentileProcess:
    """Drift the return percentile with a Beta(alpha, beta) marginal.

    A Gaussian AR(1) latent decorrelates over time_constant frames, and the Beta
    quantile of its normal CDF, rescaled from [0, 1] onto [low, high], gives u.
    Each game starts from the stationary law.
    """

    alpha: float
    beta: float
    time_constant: float
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.alpha, self.beta, self.time_constant)):
            raise ValueError("percentile process parameters must be finite and positive")
        if not 0 <= self.low < self.high <= 1:
            raise ValueError("percentile process range must satisfy 0 <= low < high <= 1")


class PercentileWalk:
    def __init__(self, process: PercentileProcess, seed: int, logical_player: int) -> None:
        key = f"o65-evaluation-percentile-v1/{seed}/{logical_player}".encode()
        self.rng = np.random.Generator(np.random.Philox(int.from_bytes(hashlib.sha256(key).digest()[:16], "little")))
        self.process = process
        self.decay = math.exp(-1 / process.time_constant)
        self.latent = float(self.rng.standard_normal())

    def reset(self) -> None:
        self.latent = float(self.rng.standard_normal())

    def step(self) -> float:
        self.latent = self.decay * self.latent + math.sqrt(1 - self.decay**2) * float(self.rng.standard_normal())
        process = self.process
        u = process.low + (process.high - process.low) * float(
            betaincinv(process.alpha, process.beta, ndtr(self.latent))
        )
        return min(max(u, 0.1), 0.999)


@dataclass(frozen=True, slots=True)
class PlayerCondition:
    lambda_value: float = 1.0
    delay: int = 8
    replan: int = 4
    player_id: int = 0
    percentile: float = 0.95
    # When set, u follows this process during play and percentile is unused.
    percentile_process: PercentileProcess | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.lambda_value) or self.lambda_value <= 0:
            raise ValueError("lambda must be finite and positive")
        if type(self.delay) is not int or self.delay < 0 or type(self.replan) is not int or self.replan not in (2, 4):
            raise ValueError("delay must be nonnegative and replan must be 2 or 4")
        if type(self.player_id) is not int or self.player_id < 0:
            raise ValueError("player identity must be a nonnegative integer")
        if not 0.1 <= self.percentile <= 0.999:
            raise ValueError("return percentile must be in [0.1, 0.999]")


def evaluation_uniforms(seed: int, logical_player: int, frame: int, count: int) -> np.ndarray:
    """Counter-keyed draws are independent of ports, batching, and simulator choice."""
    key = f"o65-evaluation-actions-v1/{seed}/{logical_player}/{frame}".encode()
    counter_seed = int.from_bytes(hashlib.sha256(key).digest()[:16], "little")
    return np.random.Generator(np.random.Philox(counter_seed)).random((count, 4, 1), dtype=np.float32)


class SelfPlayPlayer:
    """Read consecutive observations, update caches, and commit delayed action chunks.

    At frame t, sample offsets delay+1 through delay+replan. Return the queued action
    at offset 1 for execution at t+1. Include transport and compute in delay.
    """

    def __init__(
        self,
        model: SelfPlayTransformer,
        stats: dict[str, FeatureStats],
        condition: PlayerCondition,
        *,
        port: int,
        seed: int,
        logical_player: int,
        compiled: bool = False,
        history_mode: Literal["block", "sliding"] = "block",
    ) -> None:
        if history_mode not in ("block", "sliding"):
            raise ValueError("unknown history mode")
        if condition.player_id >= model.cfg.player_vocab_size:
            raise ValueError("player identity is outside the checkpoint vocabulary")
        if type(seed) is not int or seed < 0 or type(logical_player) is not int or logical_player < 0:
            raise ValueError("sampling seed and logical player must be nonnegative integers")
        self.model = model
        self.condition = condition
        self.device = next(model.parameters()).device
        self.builder = ColumnContextBuilder(stats, port)
        self.decoder = DecisionDecoder(model, ((condition.delay, condition.replan),), compiled=compiled)
        self.model.ranges.normalize(
            torch.tensor([math.log(condition.lambda_value)], device=self.device),
            torch.tensor([condition.delay], device=self.device),
            torch.tensor([condition.replan], device=self.device),
        )
        cache_dtype = torch.bfloat16 if self.device.type == "cuda" else next(model.parameters()).dtype
        history_dtype = (
            torch.bfloat16 if self.device.type == "cuda" and model.decoder_precision == "bf16" else torch.float32
        )
        self.cache = DualBlockRestartCache(model, 1, self.device, dtype=cache_dtype, history_dtype=history_dtype)
        self.history_mode = history_mode
        self.tokens: deque[Tensor] = deque(maxlen=model.cfg.L_ctx)
        self.queue: deque[Tensor] = deque()
        self.frame = 0
        self.last_frame: int | None = None
        self.seed = seed
        self.logical_player = logical_player
        self.neutral = model.codec.quantize(torch.zeros(1, ACTION_DIM, device=self.device))[0]
        self.last_sampled: Tensor | None = None
        self.last_log_probs: Tensor | None = None
        process = condition.percentile_process
        self.walk = None if process is None else PercentileWalk(process, seed, logical_player)
        self.percentile = condition.percentile

    def reset(self) -> None:
        self.cache.reset()
        self.tokens.clear()
        self.queue = deque(self.neutral.clone() for _ in range(self.condition.delay))
        self.frame = 0
        self.last_frame = None
        self.last_sampled = None
        self.last_log_probs = None

    @torch.inference_mode()
    def step(self, row: ObservationRow) -> np.ndarray:
        reset = row.reset or self.last_frame is None
        if reset:
            self.reset()
            if self.walk is not None:
                self.walk.reset()
        elif row.frame_id != self.last_frame + 1:
            raise ValueError("O65 observations must be consecutive; mark episode resets explicitly")
        if self.walk is not None:
            self.percentile = self.walk.step()
        self.last_frame = row.frame_id
        values = project_observation_columns(row.flat, OBSERVATION_FIELDS)
        columns = {
            name: torch.tensor(
                [[values[name]]],
                device=self.device,
                dtype=torch.int64 if np.dtype(MDS_PER_FRAME_DTYPES[name]).kind == "i" else torch.float32,
            )
            for name in OBSERVATION_FIELDS
        }
        actions = torch.zeros(1, 1, 2, ACTION_DIM, device=self.device)
        action = torch.as_tensor(np.array(row.action, copy=True), device=self.device, dtype=torch.float32)
        if action.shape != (ACTION_DIM,) or not bool(torch.isfinite(action).all()):
            raise ValueError("observed controller must be a finite HAL action vector")
        actions[0, 0, self.builder.port - 1] = action
        context = self.builder(
            columns,
            actions,
            torch.zeros(1, 1, device=self.device, dtype=torch.long),
            torch.tensor([[reset]], device=self.device),
            torch.tensor([self.condition.player_id], device=self.device),
        )
        with torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda", cache_enabled=False
        ):
            token = self.model.context_tokens(context.features)
            if self.history_mode == "block":
                hidden = self.cache.append(token)
                memory = self.cache.memory()
            else:
                self.tokens.append(token)
                hidden = self.model.trunk.forward_dense(
                    torch.cat(tuple(self.tokens), dim=1), context.ctx_pad, force_dense=True
                )
                memory = None
        if self.frame % self.condition.replan == 0:
            if len(self.queue) != self.condition.delay:
                raise RuntimeError("O65 queue length disagrees with D at a decision")
            queue = torch.stack(tuple(self.queue))[None] if self.queue else self.neutral.new_empty(1, 0, 4)
            # Decoder variants reserve four slots even when only two execute.
            uniforms = torch.as_tensor(
                evaluation_uniforms(self.seed, self.logical_player, self.frame, self.condition.replan),
                device=self.device,
            )
            output = self.decoder(
                hidden,
                self.model.codec.quantize(action[None] if not reset else torch.zeros_like(action[None])),
                queue,
                torch.tensor([math.log(self.condition.lambda_value)], device=self.device),
                torch.tensor([self.condition.delay], device=self.device),
                torch.tensor([self.condition.replan], device=self.device),
                uniforms,
                sampled_offsets=self.condition.replan,
                history=memory,
                percentile=torch.tensor([self.percentile], device=self.device),
            )
            self.last_sampled = output.actions[0].clone()
            self.last_log_probs = output.log_probs[0].clone()
            self.queue.extend(output.actions[0, : self.condition.replan].unbind())
        due = self.queue.popleft()
        self.frame += 1
        return self.model.codec.dequantize(due).float().cpu().numpy()


class SelfPlayPolicy:
    """Use the same per-frame path on both simulators, including mixed cadence."""

    def __init__(self, players: Mapping[int, SelfPlayPlayer]) -> None:
        if not players or any(type(port) is not int or port not in (1, 2) for port in players):
            raise ValueError("O65 evaluation requires a nonempty subset of ports 1 and 2")
        if any(player.builder.port != port for port, player in players.items()):
            raise ValueError("O65 player port differs from its policy port")
        self.players = dict(players)

    @property
    def runtime_spec(self) -> PolicyRuntimeSpec:
        # Synchronous stepping makes the D-frame queue the complete delay.
        context = next(iter(self.players.values())).model.cfg.L_ctx
        return PolicyRuntimeSpec(context, 1, 1, 0, ACTION_DIM, observed_actions=True)

    def plan_rows(self, rows: Mapping[Slot, Sequence[ObservationRow]]) -> Mapping[Slot, np.ndarray]:
        result = {}
        for slot, observations in rows.items():
            if slot.match != 0 or slot.port not in self.players or len(observations) != 1:
                raise ValueError("O65 evaluation accepts one match and one observation per player")
            result[slot] = self.players[slot.port].step(observations[0])[None]
        return result
