"""Shared interface for conditional image generators."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from ..context import Context


@dataclass(frozen=True)
class TrainedGenerator:
    # sample(class_id, batch_size, rng) -> tensor uint8 CPU [B, C, 64, 64].
    sample: Callable[[int, int, np.random.Generator], torch.Tensor]
    weights: str


class Backend(Protocol):
    def gen_config(self, ctx: Context, seed: int, method: str) -> dict: ...
    def sampling_config(self, ctx: Context, method: str) -> dict: ...
    def prepare(self, ctx: Context, seed: int, method: str) -> TrainedGenerator: ...
