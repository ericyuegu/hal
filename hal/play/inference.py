"""Batch a local match while decoding delayed actions on a CPU worker."""

import copy
import math
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn

from hal.data.schema import MDS_PER_FRAME_DTYPES
from hal.eval.self_play_checkpoint import EvaluationCheckpoint
from hal.eval.self_play_policy import evaluation_uniforms
from hal.inference.column_context import PackedColumnContextBuilder
from hal.inference.decision_decoder import DecisionDecoder
from hal.inference.kv_cache import KVCache
from hal.inference.kv_cache import forward_tokens_with_kv_cache
from hal.models.action_sequence import RETURN_SCALE
from hal.models.action_sequence import ReturnConditioner
from hal.models.attention import KVMemory
from hal.models.self_play import SelfPlayTransformer
from hal.play.conditioning import Conditioning
from hal.play.identity import validate_player_ids
from hal.representation.observations import project_observation_columns
from hal.sim.native import OBSERVATION_FIELDS
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import Slot
from hal.wire import ACTION_DIM

Backend = Literal["cpu", "mps"]
Append = Callable[[Tensor, tuple[Tensor, ...], Tensor, Tensor, Tensor], Tensor]


Decode = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]


class DynamicConditioner(ReturnConditioner):
    # PyTorch 2.11 tracing rejects Tensor & bool in ReturnConditioner. Keep the
    # enabled branch explicit until that trace passes the conditioner parity test.
    def __init__(self, source: ReturnConditioner) -> None:
        nn.Module.__init__(self)
        if source.omitted or not source.enabled or source.ranges is None:
            raise ValueError("local decoding requires the widened return conditioner")
        self.enabled = source.enabled
        self.omitted = source.omitted
        self.embedding = source.embedding
        self.projections = source.projections
        self.width = source.width
        self.ranges = source.ranges

    def forward(
        self, return_value: Tensor, condition_present: Tensor, policy_condition: Tensor | None = None
    ) -> tuple[Tensor, ...]:
        if policy_condition is None:
            raise ValueError("local decoding requires normalized conditioning")
        safe = torch.where(condition_present, return_value, 0.0)
        inputs = torch.cat(((safe / RETURN_SCALE)[..., None], policy_condition[..., :3]), dim=-1)
        embedded = F.silu(self.embedding(inputs))
        return tuple(
            torch.where(
                condition_present[..., None, None],
                projection(embedded).reshape(*return_value.shape, 4, self.width),
                0.0,
            ).float()
            for projection in self.projections
        )


class LocalDecoder(nn.Module):
    delay: Tensor
    replan: Tensor

    def __init__(self, source: SelfPlayTransformer, batch: int, delay: int = 8) -> None:
        super().__init__()
        self.model = copy.deepcopy(source)
        self.model.temporal.return_conditioner = DynamicConditioner(self.model.temporal.return_conditioner)
        self.register_buffer("delay", torch.full((batch,), delay, dtype=torch.long))
        self.register_buffer("replan", torch.full((batch,), 4, dtype=torch.long))
        self.decoder = DecisionDecoder(self.model, ((delay, 4),), compiled=False)

    def forward(
        self,
        hidden: Tensor,
        observed: Tensor,
        queue: Tensor,
        uniforms: Tensor,
        history: Tensor,
        positions: Tensor,
        query_position: Tensor,
        log_lambda: Tensor,
        percentile: Tensor,
    ) -> Tensor:
        output = self.decoder(
            hidden,
            observed,
            queue,
            log_lambda,
            self.delay,
            self.replan,
            uniforms,
            sampled_offsets=4,
            percentile=percentile,
            history=KVMemory(history, positions, query_position, self.model.cfg.L_ctx),
            validate=False,
        )
        return self.model.codec.dequantize(output.actions).float()


class CacheAppend(nn.Module):
    def __init__(self, model: SelfPlayTransformer, cache: KVCache) -> None:
        super().__init__()
        self.model = model
        self.cache = cache

    def forward(
        self, tokens: Tensor, layers: tuple[Tensor, ...], history: Tensor, positions: Tensor, next_position: Tensor
    ) -> Tensor:
        cache = copy.copy(self.cache)
        cache.layers = layers
        cache.history = history
        cache.positions = positions
        cache.next_position = next_position
        return forward_tokens_with_kv_cache(self.model, tokens, cache)


class LocalPolicy:
    def __init__(
        self,
        checkpoint: EvaluationCheckpoint,
        ports: tuple[int, ...],
        *,
        seed: int,
        backend: Backend,
        player_ids: tuple[int, ...] | None = None,
        delay: int = 8,
    ) -> None:
        if torch.__version__.split("+", 1)[0] != "2.11.0":
            raise RuntimeError("local graph execution requires tested PyTorch 2.11.0")
        if (
            not ports
            or len(set(ports)) != len(ports)
            or any(type(port) is not int or port not in (1, 2) for port in ports)
        ):
            raise ValueError("local policy needs distinct ports from 1 and 2")
        if backend not in ("cpu", "mps"):
            raise ValueError("unsupported local inference backend")
        if backend == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable on this Mac")
        if type(seed) is not int or seed < 0:
            raise ValueError("sampling seed must be nonnegative")
        self.ports, self.seed, self.backend = ports, seed, backend
        self.model = checkpoint.model
        self.device = torch.device(backend)
        self.device_model = self.model if backend == "cpu" else copy.deepcopy(self.model).to(self.device)
        self.batch = len(ports)
        self.cache = KVCache(self.device_model, 4, self.device, batch_size=2 * self.batch, dtype=torch.float32)
        self.builder = PackedColumnContextBuilder(checkpoint.statistics, OBSERVATION_FIELDS, torch.device("cpu"))
        self.sides = torch.tensor([port - 1 for port in ports])
        self.identities = torch.tensor(
            validate_player_ids(player_ids, ports, self.model.cfg.player_vocab_size), dtype=torch.long
        )
        self.lengths = torch.ones(self.batch, dtype=torch.long)
        self.delay = delay
        self.replan = torch.full((self.batch,), 4, dtype=torch.long)
        self.log_lambda = torch.zeros(self.batch)
        self.percentile = torch.full((self.batch,), 0.95)
        self.conditioning = Conditioning()
        decoder = LocalDecoder(self.model, self.batch, delay).eval()
        sample_cache = KVCache(self.model, 4, torch.device("cpu"), batch_size=self.batch)
        sample_positions = sample_cache.positions.clone()
        sample_positions[:, 0] = 0
        with torch.inference_mode():
            traced_decoder = torch.jit.trace(
                decoder,
                (
                    torch.zeros(self.batch, 1, self.model.cfg.d_model),
                    torch.zeros(self.batch, 4, dtype=torch.long),
                    torch.zeros(self.batch, self.delay, 4, dtype=torch.long),
                    torch.full((4, 4, self.batch), 0.5),
                    sample_cache.history,
                    sample_positions,
                    torch.zeros(self.batch, dtype=torch.long),
                    self.log_lambda,
                    self.percentile,
                ),
                check_trace=False,
            )
            self.decode = cast(Decode, torch.jit.freeze(traced_decoder))
        self.words = np.zeros((self.batch, 1, len(OBSERVATION_FIELDS)), dtype=np.uint32)
        self.actions = np.zeros((self.batch, 1, 2, ACTION_DIM), dtype=np.float32)
        self.integer_at = np.array(
            [i for i, name in enumerate(OBSERVATION_FIELDS) if np.dtype(MDS_PER_FRAME_DTYPES[name]).kind == "i"]
        )
        self.float_at = np.array(
            [i for i, name in enumerate(OBSERVATION_FIELDS) if np.dtype(MDS_PER_FRAME_DTYPES[name]).kind == "f"]
        )
        self.integer_names = tuple(OBSERVATION_FIELDS[i] for i in self.integer_at)
        self.float_names = tuple(OBSERVATION_FIELDS[i] for i in self.float_at)
        self.queue = np.zeros((self.batch, self.delay + 4, ACTION_DIM), dtype=np.float32)
        self.frame = 0
        self.last_frame: int | None = None
        self.pending: Future[np.ndarray] | None = None
        self.pending_start = 0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hal-decode")
        self.append: Append = CacheAppend(self.device_model, self.cache)
        try:
            if backend == "mps":
                with torch.inference_mode():
                    module = CacheAppend(self.device_model, self.cache).eval()
                    tokens = torch.zeros(2 * self.batch, 1, self.model.cfg.d_model, device=self.device)
                    traced = torch.jit.trace(
                        module,
                        (
                            tokens,
                            self.cache.layers,
                            self.cache.history,
                            self.cache.positions,
                            self.cache.next_position,
                        ),
                        check_trace=False,
                    )
                    self.append = cast(Append, torch.jit.freeze(traced))
                    self.cache.reset()
        except RuntimeError, ValueError:
            self.executor.shutdown(wait=True, cancel_futures=True)
            raise

    def close(self) -> None:
        try:
            self._accept(wait=True)
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)

    @torch.inference_mode()
    def warmup(self) -> None:
        if self.last_frame is not None:
            raise RuntimeError("warmup must precede match observations")
        tokens = torch.zeros(2 * self.batch, 1, self.model.cfg.d_model, device=self.device)
        for frame in range(16):
            hidden = self.append(
                tokens, self.cache.layers, self.cache.history, self.cache.positions, self.cache.next_position
            )
            if frame % 4 == 0:
                memory = self.cache.memory()
                self._decode(
                    hidden[: self.batch].cpu(),
                    torch.zeros(self.batch, 4, dtype=torch.long),
                    torch.zeros(self.batch, self.delay, 4, dtype=torch.long),
                    KVMemory(
                        memory.kv[:, : self.batch].cpu(),
                        memory.positions[: self.batch].cpu(),
                        memory.query_position[: self.batch].cpu(),
                        memory.window,
                    ),
                    torch.full((4, 4, self.batch), 0.5),
                    self.log_lambda,
                    self.percentile,
                )
        self.cache.reset()

    def set_conditioning(self, values: Conditioning) -> None:
        low, high = self.model.ranges.log_lambda
        if not low <= math.log(values.lambda_value) <= high:
            raise ValueError("lambda is outside the selected model's conditioning range")
        self.conditioning = values
        self.log_lambda.fill_(math.log(values.lambda_value))
        self.percentile.fill_(values.percentile)

    def _accept(self, *, wait: bool) -> None:
        if self.pending is None or (not wait and not self.pending.done()):
            return
        planned = self.pending.result()
        for offset in range(4):
            self.queue[:, (self.pending_start + offset) % self.queue.shape[1]] = planned[:, offset]
        self.pending = None

    def due_actions(self) -> Mapping[Slot, np.ndarray]:
        due = self.queue[:, self.frame % self.queue.shape[1]].copy()
        return {Slot(0, port): due[index : index + 1] for index, port in enumerate(self.ports)}

    @torch.inference_mode()
    def _decode(
        self,
        hidden: Tensor,
        observed: Tensor,
        queue: Tensor,
        memory: KVMemory,
        uniforms: Tensor,
        log_lambda: Tensor,
        percentile: Tensor,
    ) -> np.ndarray:
        return self.decode(
            hidden,
            observed,
            queue,
            uniforms,
            memory.kv,
            memory.positions,
            memory.query_position,
            log_lambda,
            percentile,
        ).numpy()

    @torch.inference_mode()
    def plan_rows(self, rows: Mapping[Slot, Sequence[ObservationRow]]) -> Mapping[Slot, np.ndarray]:
        if set(rows) != {Slot(0, port) for port in self.ports} or any(len(value) != 1 for value in rows.values()):
            raise ValueError("local policy needs a simultaneous observation for each configured port")
        observations = [rows[Slot(0, port)][0] for port in self.ports]
        frame_id = observations[0].frame_id
        reset = observations[0].reset or self.last_frame is None
        if any(row.frame_id != frame_id or row.reset != observations[0].reset for row in observations):
            raise ValueError("local observations must share frame and reset markers")
        if reset:
            self._accept(wait=True)
            self.cache.reset()
            self.queue.fill(0)
            self.frame = 0
        elif frame_id != self.last_frame + 1:
            raise ValueError("local observations must be consecutive")
        self.last_frame = frame_id
        self._accept(wait=self.frame % 4 == 0)
        self.actions.fill(0)
        for index, (port, row) in enumerate(zip(self.ports, observations, strict=True)):
            flat = project_observation_columns(row.flat, OBSERVATION_FIELDS)
            self.words.view(np.int32)[index, 0, self.integer_at] = np.fromiter(
                (flat[name] for name in self.integer_names), dtype=np.int32
            )
            self.words.view(np.float32)[index, 0, self.float_at] = np.fromiter(
                (flat[name] for name in self.float_names), dtype=np.float32
            )
            if row.action.shape != (ACTION_DIM,) or not np.isfinite(row.action).all():
                raise ValueError("observed controller must contain finite HAL channels")
            if not reset:
                self.actions[index, 0, port - 1] = row.action
        actions = torch.from_numpy(self.actions)
        features = self.builder(
            torch.from_numpy(self.words.view(np.uint8)), actions, self.sides, self.identities, self.lengths
        )
        observed = self.model.codec.quantize(actions[torch.arange(self.batch), 0, self.sides])
        tokens = self.model.context_tokens(features, observed[:, None])
        if self.frame and self.frame % 128 == 0:
            for buffer in self.cache.buffers():
                axis = 1 if buffer.ndim == 5 else 0
                first = buffer.narrow(axis, 0, self.batch)
                second = buffer.narrow(axis, self.batch, self.batch)
                first.copy_(second)
            self.cache.positions[self.batch :].fill_(-1)
            self.cache.next_position[self.batch :].zero_()
        device_tokens = torch.cat((tokens, tokens)).to(self.device)
        hidden = self.append(
            device_tokens, self.cache.layers, self.cache.history, self.cache.positions, self.cache.next_position
        )[: self.batch]
        if self.frame % 4 == 0:
            prefix = self.queue[:, (self.frame + np.arange(self.delay)) % self.queue.shape[1]]
            memory = self.cache.memory()
            cpu_memory = KVMemory(
                memory.kv[:, : self.batch].cpu().clone(),
                memory.positions[: self.batch].cpu().clone(),
                memory.query_position[: self.batch].cpu().clone(),
                memory.window,
            )
            uniforms = np.concatenate(
                [evaluation_uniforms(self.seed, port - 1, self.frame, 4) for port in self.ports], axis=2
            )
            self.pending_start = self.frame + self.delay
            self.pending = self.executor.submit(
                self._decode,
                hidden.cpu().clone(),
                observed.clone(),
                self.model.codec.quantize(torch.from_numpy(prefix.copy())),
                cpu_memory,
                torch.from_numpy(uniforms),
                self.log_lambda.clone(),
                self.percentile.clone(),
            )
        due = self.queue[:, self.frame % self.queue.shape[1]].copy()
        self.queue[:, self.frame % self.queue.shape[1]] = 0
        self.frame += 1
        return {Slot(0, port): due[index : index + 1] for index, port in enumerate(self.ports)}
