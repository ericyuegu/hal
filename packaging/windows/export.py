"""Export the fixed 059 practice planner with explicit rolling attention state."""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch import nn

from hal.inference.kv_cache import KVCache
from hal.models.action_sequence import ActionSequenceTransformer
from hal.models.attention import KVMemory
from hal.models.attention import rmsnorm
from hal.models.attention import rotate_positions
from hal.play.o59_checkpoint import load_o59
from hal.play.o59_inference import ScalarConditioner


class Planner(nn.Module):
    def __init__(self, model: ActionSequenceTransformer, cache: KVCache) -> None:
        super().__init__()
        self.model = model
        self.window = cache.window
        self.capacity = cache.capacity

    def forward(
        self,
        x: Tensor,
        previous: Tensor,
        uniforms: Tensor,
        values: Tensor,
        old: Tensor,
        offset: Tensor,
        *layers: Tensor,
    ) -> tuple[Tensor, ...]:
        model = self.model
        batch, count, _ = x.shape
        positions = offset[:, None] + torch.arange(count, device=x.device)[None]
        slots = positions % self.capacity
        updated = old.scatter(1, slots, positions)
        lookback = min(model.trunk.attn_window or self.window, self.window)
        valid = (
            (updated[:, None, :] <= positions[:, :, None])
            & (updated[:, None, :] > positions[:, :, None] - lookback)
            & (updated[:, None, :] >= 0)
        )
        outputs = []
        for block, kv in zip(model.trunk.blocks, layers[:-1], strict=True):
            attn = block.attn
            q, k, v = attn.c_attn(rmsnorm(x)).chunk(3, dim=-1)
            shape = (batch, count, attn.n_heads, attn.head_dim)
            q = rotate_positions(q.view(shape), positions, attn.rotary).transpose(1, 2)
            k = rotate_positions(k.view(shape), positions, attn.rotary).transpose(1, 2)
            v = v.view(shape).transpose(1, 2)
            pair = torch.stack((k, v))
            kv = kv.scatter(3, slots[None, :, None, :, None].expand_as(pair), pair)
            outputs.append(kv)
            attended = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=valid[:, None])
            attended = attended.transpose(1, 2).reshape(batch, count, attn.d_model)
            x = x + block.attn_scale * attn.c_proj(attended)
            x = x + block.mlp_scale * block.mlp(rmsnorm(x))
        hidden = rmsnorm(x)
        history = model.temporal.history_attention
        key, value = history.key_value(F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)).chunk(2, dim=-1)
        shape = (batch, count, history.n_heads, history.head_dim)
        key = rotate_positions(key.view(shape), positions, history.rotary).transpose(1, 2)
        value = value.view(shape).transpose(1, 2)
        pair = torch.stack((key, value))
        memory = layers[-1].scatter(3, slots[None, :, None, :, None].expand_as(pair), pair)
        next_offset = offset + count
        indices = model.temporal.sample_indices(
            hidden[:, -1:],
            previous[:, 0].long(),
            model.head_offsets[:12],
            values,
            torch.ones_like(values, dtype=torch.bool),
            argmax=False,
            uniforms=uniforms,
            temperature=torch.ones_like(values[:, None]),
            forced_prefix=previous[:, 1:].long(),
            history=KVMemory(memory, updated, next_offset - 1, self.window),
        )
        return (indices[:, 8:].int(), updated, next_offset, *outputs, memory)


# The PyTorch 2.11 legacy exporter lacks an aten::rms_norm symbolic at opset 18.
# Keep this local to the export process until the recorded controller test passes natively.
def norm(g, x, shape, weight, eps):
    from torch.onnx import symbolic_helper

    if not symbolic_helper._is_none(weight):
        raise ValueError("059 requires unweighted RMS normalization")
    epsilon = symbolic_helper._get_const(eps, "f", "eps")
    sq = g.op("Mul", x, x)
    mean = g.op("ReduceMean", sq, g.op("Constant", value_t=torch.tensor([-1])), keepdims_i=1)
    return g.op("Div", x, g.op("Sqrt", g.op("Add", mean, g.op("Constant", value_t=torch.tensor(epsilon)))))


@torch.inference_mode()
def main() -> None:
    torch.set_num_threads(2)
    checkpoint = load_o59(Path("hal/play/o59/o59.json"))
    model = checkpoint.model.eval()
    if torch.__version__.split("+")[0] != "2.11.0":
        raise ValueError("Export requires torch 2.11.0")
    model.temporal.return_conditioner = ScalarConditioner(model.temporal.return_conditioner)
    cache = KVCache(model, 4, torch.device("cpu"))
    step = Planner(model, cache).eval()
    state = (cache.positions, cache.next_position, *cache.layers, cache.history)
    args = (
        torch.zeros(1, 4, model.cfg.d_model),
        torch.zeros(1, 9, 4, dtype=torch.int32),
        torch.full((12, 4, 1), 0.5),
        torch.zeros(1),
        *state,
    )
    names = [f"state{i}" for i in range(len(state))]
    torch.onnx.register_custom_op_symbolic("aten::rms_norm", norm, 18)
    torch.onnx.export(
        step,
        args,
        "hal/play/o59/plan.onnx",
        input_names=["tokens", "previous", "uniforms", "values", *names],
        output_names=["actions", *["new_" + n for n in names]],
        dynamo=False,
        opset_version=18,
    )
    graph = Path("hal/play/o59/plan.onnx")
    with graph.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    graph.with_suffix(".json").write_text(
        json.dumps({"format": "hal.059.plan.8.4.v1", "actor": checkpoint.checkpoint_sha256, "sha256": digest})
    )


if __name__ == "__main__":
    main()
