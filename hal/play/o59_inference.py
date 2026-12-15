"""Batch local 059 observations, retain transformer history, sample delayed controllers."""

import copy
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch import nn

from hal.data.schema import MDS_PER_FRAME_DTYPES
from hal.eval.self_play_policy import evaluation_uniforms
from hal.inference.gpu_observations import GpuObservationBatch
from hal.inference.gpu_observations import GpuObservationUpdates
from hal.inference.gpu_observations import packed_features
from hal.inference.kv_cache import KVCache
from hal.inference.kv_cache import forward_with_kv_cache
from hal.inference.observation_history import ObservationHistory
from hal.inference.observation_history import ObservationLayout
from hal.models.action_sequence import ActionSequenceTransformer
from hal.models.action_sequence import ReturnConditioner
from hal.play.conditioning import Conditioning
from hal.play.identity import validate_player_ids
from hal.play.inference import Backend
from hal.play.o59_checkpoint import O59Checkpoint
from hal.representation.features import BASE_ITEMS_PROJECTION
from hal.representation.features import ITEM_COLUMNS
from hal.representation.observations import project_observation_columns
from hal.sim.native import OBSERVATION_FIELDS
from hal.sim.rollout import ObservationRow
from hal.sim.rollout import Slot
from hal.wire import ACTION_DIM

if TYPE_CHECKING:
    from hal.play.apple import AppleStep
    from hal.play.ort import OrtStep


class ScalarConditioner(ReturnConditioner):
    # PyTorch 2.11 tracing rejects Tensor & bool. Keep the enabled branch explicit
    # until ReturnConditioner passes the scalar tracing parity test.
    def __init__(self, source: ReturnConditioner) -> None:
        nn.Module.__init__(self)
        if source.omitted or not source.enabled or source.ranges is not None:
            raise ValueError("059 requires its original scalar return conditioner")
        self.embedding, self.projections = source.embedding, source.projections
        self.width = source.width
        self.ranges = None
        self.enabled, self.omitted = True, False

    def forward(
        self, return_value: Tensor, condition_present: Tensor, policy_condition: Tensor | None = None
    ) -> tuple[Tensor, ...]:
        if policy_condition is not None:
            raise ValueError("059 does not accept O65 conditioning")
        safe = torch.where(condition_present, return_value, 0.0)
        embedded = torch.nn.functional.silu(self.embedding((safe / 120.0)[..., None]))
        return tuple(
            torch.where(
                condition_present[..., None, None],
                projection(embedded).reshape(*return_value.shape, 4, self.width),
                0.0,
            )
            for projection in self.projections
        )


class O59Step(nn.Module):
    def __init__(
        self, model: ActionSequenceTransformer, cache: KVCache, layout: ObservationLayout, delay: int, replan: int
    ) -> None:
        super().__init__()
        self.model, self.cache, self.layout = model, cache, layout
        self.delay, self.horizon = delay, delay + replan

    def forward(
        self,
        floats: Tensor,
        cats: Tensor,
        player: Tensor,
        raw: Tensor,
        forced: Tensor,
        uniforms: Tensor,
        values: Tensor,
        layers: tuple[Tensor, ...],
        history: Tensor,
        positions: Tensor,
        next_position: Tensor,
        hidden: Tensor,
    ) -> Tensor:
        cache = copy.copy(self.cache)
        cache.layers, cache.history, cache.positions = layers, history, positions
        cache.next_position, cache.hidden = next_position, hidden
        features = packed_features(self.layout, floats, cats, player)
        observed = self.model.codec.quantize(raw)
        forward_with_kv_cache(self.model, features, observed, cache)
        indices = self.model.temporal.sample_indices(
            cache.hidden,
            observed[:, -1],
            self.model.head_offsets[: self.horizon],
            values,
            torch.ones_like(values, dtype=torch.bool),
            argmax=False,
            uniforms=uniforms,
            temperature=torch.ones_like(values[:, None]),
            forced_prefix=self.model.codec.quantize(forced),
            history=cache.memory(),
        )
        return self.model.codec.dequantize(indices[:, self.delay :]).float()


class O59Policy:
    def __init__(
        self,
        checkpoint: O59Checkpoint,
        ports: tuple[int, ...],
        *,
        seed: int,
        backend: Backend,
        delay: int,
        replan: int,
        player_ids: tuple[int, ...] | None = None,
    ) -> None:
        if torch.__version__.split("+", 1)[0] != "2.11.0":
            raise RuntimeError("059 tracing requires tested PyTorch 2.11.0")
        if (delay, replan) not in ((2, 1), (2, 2), (3, 3), (4, 2), (6, 3), (8, 4)):
            raise ValueError("unsupported 059 timing")
        if not ports or len(set(ports)) != len(ports) or any(type(p) is not int or p not in (1, 2) for p in ports):
            raise ValueError("059 requires distinct ports from 1 and 2")
        if backend not in ("cpu", "mps", "ort", "dml", "cuda") or (
            backend == "mps" and not torch.backends.mps.is_available()
        ):
            raise ValueError("selected 059 backend is unavailable")
        if type(seed) is not int or seed < 0:
            raise ValueError("sampling seed must be nonnegative")
        self.ports, self.seed, self.delay, self.replan = ports, seed, delay, replan
        self.player_ids = validate_player_ids(player_ids, ports, checkpoint.model.cfg.player_vocab_size)
        self.checkpoint = checkpoint
        self.backend = backend
        self.device = torch.device("cpu")
        self.model = checkpoint.model.to(self.device).eval()
        self.model.temporal.return_conditioner = ScalarConditioner(self.model.temporal.return_conditioner)
        self.cache = KVCache(self.model, replan, self.device, batch_size=len(ports))
        self.frame, self.last_frame = 0, None
        self.conditioning = Conditioning()
        self.return_value = 0.0
        self.queue = np.zeros((len(ports), 16, ACTION_DIM), dtype=np.float32)
        self.pending: Future[np.ndarray] | None = None
        self.pending_start = 0
        flat = {name: 0 if np.dtype(MDS_PER_FRAME_DTYPES[name]).kind == "i" else 0.0 for name in OBSERVATION_FIELDS}
        self.histories = tuple(
            ObservationHistory.from_frame(
                flat, f"p{p}", checkpoint.statistics, self.model.cfg.L_ctx, ITEM_COLUMNS, BASE_ITEMS_PROJECTION
            )
            for p in ports
        )
        self.stages = tuple(GpuObservationUpdates(h, self.model.codec, self.device, replan) for h in self.histories)
        self.batch = GpuObservationBatch(self.stages[0], len(ports), replan)
        self.forced = torch.zeros(len(ports), delay, ACTION_DIM, device=self.device)
        self.uniforms = torch.full((delay + replan, 4, len(ports)), 0.5, device=self.device)
        self.values = torch.zeros(len(ports), device=self.device)
        self.engine: AppleStep | OrtStep | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hal-o59")
        try:
            if backend == "mps":
                from hal.play.apple import AppleStep

                # MLX associates its Metal stream with the calling thread.
                self.engine = self.executor.submit(AppleStep, self.model, self.batch, delay, replan).result()
            elif backend in ("ort", "dml", "cuda"):
                from hal.play.ort import OrtStep

                if (delay, replan, ports) != (8, 4, (2,)):
                    raise ValueError("ONNX requires player 2 and 8/4 timing")
                self.engine = self.executor.submit(OrtStep, checkpoint, self.batch, backend).result()
            else:
                module = O59Step(self.model, self.cache, self.batch.layout, delay, replan).eval()
                with torch.inference_mode():
                    self.step = torch.jit.freeze(torch.jit.trace(module, self._arguments(), check_trace=False))
                    self.cache.reset()
        except BaseException:
            self.executor.shutdown()
            raise
        self.inference_seconds: list[float] = []

    def _arguments(self) -> tuple:
        return (
            self.batch.floats,
            self.batch.cats,
            self.batch.player,
            self.batch.raw_actions,
            self.forced,
            self.uniforms,
            self.values,
            self.cache.layers,
            self.cache.history,
            self.cache.positions,
            self.cache.next_position,
            self.cache.hidden,
        )

    @torch.inference_mode()
    def warmup(self) -> None:
        if self.engine is not None:
            for _ in range(8):
                self.executor.submit(
                    self.engine.step, self.batch, self.forced.numpy(), self.uniforms.numpy(), 0.0
                ).result()
            self.executor.submit(self.engine.reset).result()
            return
        for _ in range(8):
            self.step(*self._arguments()).cpu()
        self.cache.reset()

    def set_conditioning(self, values: Conditioning) -> None:
        self.conditioning = values
        self.return_value = float(np.quantile(self.checkpoint.positive_returns, values.percentile, method="linear"))

    def finish_game(self) -> None:
        self._accept(wait=True)

    @torch.inference_mode()
    def restart(self, seed: int, player_ids: tuple[int, ...]) -> None:
        if type(seed) is not int or seed < 0:
            raise ValueError("sampling seed must be nonnegative")
        self.finish_game()
        self.player_ids = validate_player_ids(player_ids, self.ports, self.model.cfg.player_vocab_size)
        self.seed = seed
        self.inference_seconds.clear()
        self.pending_start = 0
        # Dolphin requests input before the first observation resets the history.
        self.queue.fill(0)
        self.frame, self.last_frame = 0, None

    def close(self) -> None:
        try:
            self._accept(wait=True)
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)

    def _accept(self, *, wait: bool) -> None:
        if self.pending is None or (not wait and not self.pending.done()):
            return
        actions = self.pending.result()
        for offset in range(self.replan):
            self.queue[:, (self.pending_start + offset) % 16] = actions[:, offset]
        self.pending = None

    def due_actions(self) -> Mapping[Slot, np.ndarray]:
        self._accept(wait=self.pending is not None and self.frame >= self.pending_start)
        due = self.queue[:, self.frame % 16].copy()
        return {Slot(0, p): due[i : i + 1] for i, p in enumerate(self.ports)}

    @torch.inference_mode()
    def _infer(self, prefix: np.ndarray, uniforms: np.ndarray, value: float) -> np.ndarray:
        import time

        before = time.perf_counter()
        if self.engine is not None:
            actions = self.engine.step(self.batch, prefix, uniforms, value)
            self.inference_seconds.append(time.perf_counter() - before)
            return actions
        self.forced.copy_(torch.from_numpy(prefix))
        self.uniforms.copy_(torch.from_numpy(uniforms))
        self.values.fill_(value)
        result = self.step(*self._arguments()).cpu().numpy()
        self.inference_seconds.append(time.perf_counter() - before)
        return result

    def plan_rows(self, rows: Mapping[Slot, Sequence[ObservationRow]]) -> Mapping[Slot, np.ndarray]:
        if set(rows) != {Slot(0, p) for p in self.ports} or any(len(v) != 1 for v in rows.values()):
            raise ValueError("059 needs a simultaneous observation for each port")
        observations = [rows[Slot(0, p)][0] for p in self.ports]
        frame_id = observations[0].frame_id
        reset = observations[0].reset or self.last_frame is None
        if any(r.frame_id != frame_id or r.reset != observations[0].reset for r in observations):
            raise ValueError("059 observations must share frame and reset markers")
        if reset:
            self._accept(wait=True)
            self.cache.reset()
            if self.engine is not None:
                self.executor.submit(self.engine.reset).result()
            self.queue.fill(0)
            self.frame = 0
            for h, s in zip(self.histories, self.stages, strict=True):
                h.reset()
                s.reset()
        elif frame_id != self.last_frame + 1:
            raise ValueError("059 observations must be consecutive")
        self.last_frame = frame_id
        for h, s, row in zip(self.histories, self.stages, observations, strict=True):
            if row.action.shape != (ACTION_DIM,) or not np.isfinite(row.action).all():
                raise ValueError("observed controller must contain finite HAL channels")
            action = np.zeros(ACTION_DIM, dtype=np.float32) if reset else row.action
            h.gather(project_observation_columns(row.flat, OBSERVATION_FIELDS), action)
            h.push()
            s.push(action)
        if self.frame % self.replan == self.replan - 1:
            self._accept(wait=True)
            self.batch.gather(self.stages, self.player_ids)
            prefix = self.queue[:, (self.frame + np.arange(self.delay)) % 16].copy()
            uniforms = np.concatenate(
                [evaluation_uniforms(self.seed, p - 1, self.frame, self.delay + self.replan) for p in self.ports],
                axis=2,
            )
            self.pending_start = self.frame + self.delay
            self.pending = self.executor.submit(self._infer, prefix, uniforms, self.return_value)
        due = self.queue[:, self.frame % 16].copy()
        self.queue[:, self.frame % 16] = 0
        self.frame += 1
        return {Slot(0, p): due[i : i + 1] for i, p in enumerate(self.ports)}
