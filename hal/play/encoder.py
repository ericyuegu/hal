"""Encode the small controller and feature inputs before dispatching accelerator work."""

import torch
from torch import Tensor

from hal.inference.gpu_observations import packed_features
from hal.inference.observation_history import ObservationLayout
from hal.models.action_sequence import ActionSequenceTransformer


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
