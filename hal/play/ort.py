"""Keep the recurrent state on the selected ONNX device between controller plans."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from hal.inference.gpu_observations import GpuObservationBatch
from hal.play.encoder import Encoder
from hal.play.o59_checkpoint import O59Checkpoint
from hal.wire import ACTION_DIM

PROVIDERS = {
    "ort": ("CPUExecutionProvider", "cpu"),
    "dml": ("DmlExecutionProvider", "dml"),
    "cuda": ("CUDAExecutionProvider", "cuda"),
}


def verify_graph(graph: Path, actor: str) -> None:
    with graph.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if json.loads(graph.with_suffix(".json").read_text()) != {
        "format": "hal.059.plan.8.4.v1",
        "actor": actor,
        "sha256": digest,
    }:
        raise ValueError("ONNX planner and actor do not match")


class OrtStep:
    @torch.inference_mode()
    def __init__(self, checkpoint: O59Checkpoint, batch: GpuObservationBatch, backend: str) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("Install the desktop practice dependencies to use ONNX Runtime.") from error

        self.ort = ort
        provider, self.device = PROVIDERS[backend]
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"{provider} is unavailable")
        graph = Path(__file__).parent / "o59/plan.onnx"
        verify_graph(graph, checkpoint.checkpoint_sha256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4 if backend == "ort" else 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if backend == "dml":
            options.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(graph), sess_options=options, providers=[provider])
        self.session.disable_fallback()
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"{provider} failed to initialize")
        self.codec = checkpoint.model.codec
        self.encoder = torch.jit.freeze(
            torch.jit.trace(
                Encoder(checkpoint.model, batch.layout).eval(),
                (batch.floats, batch.cats, batch.player, batch.raw_actions, torch.zeros(1, 8, ACTION_DIM)),
                check_trace=False,
            )
        )
        self.inputs = self.session.get_inputs()[4:]
        self.reset()

    def reset(self) -> None:
        self.state = [
            self.ort.OrtValue.ortvalue_from_numpy(
                np.full(i.shape, -1 if n == 0 else 0, dtype=np.int64 if n < 2 else np.float32)
            )
            for n, i in enumerate(self.inputs)
        ]

    @torch.inference_mode()
    def step(self, batch: GpuObservationBatch, prefix: np.ndarray, uniforms: np.ndarray, value: float) -> np.ndarray:
        x, previous = self.encoder(batch.floats, batch.cats, batch.player, batch.raw_actions, torch.from_numpy(prefix))
        binding = self.session.io_binding()
        binding.bind_cpu_input("tokens", x.contiguous().numpy())
        binding.bind_cpu_input("previous", previous.contiguous().numpy())
        binding.bind_cpu_input("uniforms", np.ascontiguousarray(uniforms, dtype=np.float32))
        binding.bind_cpu_input("values", np.array([value], dtype=np.float32))
        binding.bind_output("actions", "cpu")
        for spec, old in zip(self.inputs, self.state, strict=True):
            binding.bind_ortvalue_input(spec.name, old)
            binding.bind_output("new_" + spec.name, self.device)
        self.session.run_with_iobinding(binding)
        actions, *self.state = binding.get_outputs()
        return self.codec.dequantize(torch.from_numpy(actions.numpy()).long()).float().numpy()
