from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import mlx.core as mx
import numpy as np
import torch
from torch import Tensor

from hal.inference.gpu_observations import GpuObservationBatch
from hal.inference.gpu_observations import packed_features
from hal.inference.observation_history import ObservationLayout
from hal.models.action_sequence import ActionSequenceTransformer
from hal.models.action_sequence import TemporalBlock
from hal.models.attention import Block
from hal.models.controller_codec import CONTROLLER_DECODE_ORDER as ORDER
from hal.models.controller_codec import CONTROLLER_GROUP_NAMES as GROUPS
from hal.wire import ACTION_DIM


def array(t: torch.Tensor) -> mx.array:
    return mx.array(t.detach().numpy())


def norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x, None, eps)


def silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def split(x: mx.array) -> mx.array:
    return x.reshape(x.shape[0], -1, 16, 64).transpose(0, 2, 1, 3)


def rotate(x: mx.array, angles: tuple[mx.array, mx.array]) -> mx.array:
    a, b = mx.split(split(x), 2, axis=-1)
    c, s = angles
    return mx.concatenate([a * c + b * s, b * c - a * s], axis=-1)


def attention(q: mx.array, k: mx.array, v: mx.array, mask: mx.array | str | None = None) -> mx.array:
    return (
        mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
        .transpose(0, 2, 1, 3)
        .reshape(q.shape[0], -1, 1024)
    )


class Encoder(torch.nn.Module):
    def __init__(self, model: ActionSequenceTransformer, layout: ObservationLayout) -> None:
        super().__init__()
        self.model = model
        self.layout = layout

    def forward(
        self, floats: Tensor, cats: Tensor, player: Tensor, raw: Tensor, forced: Tensor
    ) -> tuple[Tensor, Tensor]:
        indices = self.model.codec.quantize(raw)
        x = self.model.context_tokens(packed_features(self.layout, floats, cats, player), indices)
        return x, torch.cat((indices[:, -1:], self.model.codec.quantize(forced)), 1).int()


class AppleStep:
    """Run the verified 059 transformer on Metal. Stage tokens and unpack actions on the CPU."""

    @torch.inference_mode()
    def __init__(self, model: ActionSequenceTransformer, batch: GpuObservationBatch, delay: int, replan: int) -> None:
        cfg = model.cfg
        if (
            cfg.d_model,
            cfg.n_layers,
            cfg.n_heads,
            cfg.L_ctx,
            cfg.attn_window,
            cfg.temporal_d_model,
            cfg.temporal_heads,
            cfg.temporal_layers,
            cfg.action_embed_dim,
        ) != (1024, 12, 16, 256, 0, 1024, 16, 6, 32):
            raise ValueError("unsupported 059 transformer dimensions")
        if mx.default_device() != mx.gpu:
            raise RuntimeError("MLX requires Metal for local 059 inference")
        self.b = batch.floats.shape[0]
        self.d = delay
        self.r = replan
        self.codec = model.codec
        self.encoder = torch.jit.freeze(
            torch.jit.trace(
                Encoder(model, batch.layout).eval(),
                (batch.floats, batch.cats, batch.player, batch.raw_actions, torch.zeros(self.b, delay, ACTION_DIM)),
                check_trace=False,
            )
        )
        t = model.temporal
        self.layers = [
            (
                array(m.attn.c_attn.weight),
                array(m.attn.c_proj.weight),
                array(m.mlp.c_fc.weight),
                array(m.mlp.c_proj.weight),
                m.attn_scale,
                m.mlp_scale,
            )
            for m in cast(Sequence[Block], model.trunk.blocks)
        ]
        self.decoder = [
            (array(m.qkv.weight), array(m.proj.weight), array(m.up.weight), array(m.down.weight), m.scale, m.mlp_scale)
            for m in cast(Sequence[TemporalBlock], t.blocks)
        ]
        self.emb = {
            g: array(model.codec.group_embedding(g, torch.arange(n)))
            for g, n in zip(GROUPS, model.codec.group_vocabs, strict=True)
        }
        self.valid = array(self.codec.button_valid_for_trigger)
        self.h = t.history_attention.scale
        self.w = {k: array(v) for k, v in t.named_parameters() if not k.startswith(("blocks.", "codec."))}
        self.bias, self.act, offset = mx.split(self.w["token_projection.weight"], [1024, 1152], axis=1)
        self.offset = self.w["offset_embedding.weight"][1 : delay + replan + 1] @ offset.T
        self.freq = array(cast(Block, model.trunk.blocks[0]).attn.rotary.inv_freq)
        self.compiled = mx.compile(self.forward)
        self.reset()

    def reset(self) -> None:
        self.pos = 0
        # Retain 255 prior frames. Each new query includes itself in the 256-frame window.
        self.kv = [mx.zeros((self.b, 16, 255, 64)) for _ in range(26)]

    def linear(self, x: mx.array, k: str) -> mx.array:
        y = x @ self.w[k + ".weight"].T
        if k + ".bias" in self.w:
            y = y + self.w[k + ".bias"]
        return y

    def head(self, x: mx.array, k: str) -> mx.array:
        return self.linear(silu(self.linear(x, k + ".up")), k + ".down")

    def angles(self, p: mx.array) -> tuple[mx.array, mx.array]:
        a = p[:, None] * self.freq
        return mx.cos(a), mx.sin(a)

    def forward(
        self, x: mx.array, previous: mx.array, uniforms: mx.array, value: mx.array, pos: mx.array, *cache: mx.array
    ) -> tuple[mx.array, ...]:
        r = self.r
        d = self.d
        positions = pos + mx.arange(r)
        angles = self.angles(positions)
        slots = mx.arange(255 + r) - 255
        mask = (slots >= -pos) & (slots <= mx.arange(r)[:, None]) & (slots > mx.arange(r)[:, None] - 256)
        updated = []

        def append(i: int, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
            key = mx.concatenate([cache[2 * i], rotate(k, angles)], axis=2)
            val = mx.concatenate([cache[2 * i + 1], split(v)], axis=2)
            updated.extend([mx.contiguous(key[:, :, r:]), mx.contiguous(val[:, :, r:])])
            return key, val

        for i, (qkv, proj, up, down, a, b) in enumerate(self.layers):
            q, k, v = mx.split(norm(x) @ qkv.T, 3, axis=-1)
            key, val = append(i, k, v)
            x = x + a * (attention(rotate(q, angles), key, val, mask) @ proj.T)
            f = norm(x) @ up.T
            x = x + b * ((f * (1 + mx.erf(f * 0.7071067811865476)) * 0.5) @ down.T)
        x = norm(x)
        hk, hv = append(12, *mx.split(self.linear(norm(x), "history_attention.key_value"), 2, axis=-1))
        last = x[:, -1]
        bias = norm(last) @ self.bias.T + self.w["token_projection.bias"]
        trunk = {g: self.head(norm(last), "trunk_outputs." + g) for g in GROUPS}
        ret = silu(self.linear(value / 120, "return_conditioner.embedding"))
        mods = [
            mx.split(self.linear(ret, "return_conditioner.projections." + str(i))[:, None], 4, axis=-1)
            for i in range(6)
        ]
        memory: list[tuple[mx.array, mx.array]] = []
        result = []
        embedded: dict[str, mx.array] = {}
        # The final queued action also supplies the input for the first new prediction.
        for depth in range(d, d + r):
            if depth == d:
                inputs = mx.concatenate([self.emb[g][previous[:, :, j]] for j, g in enumerate(GROUPS)], axis=-1)
                off = self.offset[: d + 1]
                rot = self.angles(mx.arange(d + 1))
            else:
                inputs = mx.concatenate([embedded[g] for g in GROUPS], axis=-1)[:, None]
                off = self.offset[depth : depth + 1]
                rot = self.angles(mx.arange(depth, depth + 1))
            x = norm(bias[:, None] + (inputs @ self.act.T + off))
            for i, (qkv, proj, up, down, a, b) in enumerate(self.decoder):
                s, t, u, v = mods[i]
                q, k, z = mx.split(((1 + s) * norm(x) + t) @ qkv.T, 3, axis=-1)
                key, val = rotate(k, rot), split(z)
                if depth == d:
                    memory.append((key, val))
                else:
                    key = mx.concatenate([memory[i][0], key], axis=2)
                    val = mx.concatenate([memory[i][1], val], axis=2)
                    memory[i] = (key, val)
                x = x + a * (attention(rotate(q, rot), key, val, "causal" if depth == d else None) @ proj.T)
                x = x + b * (silu(((1 + u) * norm(x) + v) @ up.T) @ down.T)
                if i == 0:
                    hq = rotate(self.linear(norm(x), "history_attention.query"), self.angles(positions[-1:]))
                    x = x + self.h * self.linear(attention(hq, hk, hv, mask[-1:]), "history_attention.output")
            state = norm(x[:, -1])
            picks = {}
            embedded = {}
            for g in ORDER:
                f = norm(state, 1e-5 if g == "buttons" else 1e-6)
                if embedded:
                    scale, shift = mx.split(
                        self.linear(mx.concatenate(list(embedded.values()), axis=-1), "group_condition." + g),
                        2,
                        axis=-1,
                    )
                    f = f * (1 + mx.tanh(scale)) + shift
                logits = self.head(f, "outputs." + g) + trunk[g]
                logits = logits - logits.mean(-1, keepdims=True)
                if g == "buttons":
                    logits = mx.where(self.valid[picks["triggers"]], logits, -float("inf"))
                probs = mx.softmax(logits, axis=-1)
                cdf = mx.cumsum(probs, axis=-1)
                idx = mx.arange(probs.shape[-1])
                positive = probs > 0
                end = mx.max(mx.where(positive, idx, -1), axis=-1, keepdims=True)
                crossed = (
                    cdf / cdf[:, -1:] > mx.minimum(uniforms[depth, GROUPS.index(g), :, None], 0.9999999403953552)
                ) | (idx == end)
                pick = mx.min(mx.where(positive & crossed, idx, probs.shape[-1]), axis=-1)
                picks[g] = pick
                embedded[g] = self.emb[g][pick]
            result.append(mx.stack([picks[g] for g in GROUPS], axis=-1))
        return mx.stack(result, axis=1), last, *updated

    @torch.inference_mode()
    def step(self, batch: GpuObservationBatch, prefix: np.ndarray, uniforms: np.ndarray, value: float) -> np.ndarray:
        x, previous = self.encoder(batch.floats, batch.cats, batch.player, batch.raw_actions, torch.from_numpy(prefix))
        actions, self.hidden, *self.kv = self.compiled(
            array(x),
            array(previous),
            mx.array(uniforms),
            mx.full((self.b, 1), value, mx.float32),
            mx.array(self.pos, mx.int32),
            *self.kv,
        )
        mx.eval(actions, self.hidden, *self.kv)
        self.pos += self.r
        return self.codec.dequantize(torch.from_numpy(np.array(actions)).long()).float().numpy()
