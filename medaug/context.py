"""Store per-dataset state without sharing global variables across runs."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Config

Split = tuple[torch.Tensor, np.ndarray, np.ndarray]


@dataclass
class Context:
    cfg: Config
    device: torch.device
    spec: dict = field(init=False)
    channels: int = field(init=False)
    image_mode: str = field(init=False)
    names: list[str] = field(init=False)
    class_names: list[str] = field(init=False)
    labels: np.ndarray = field(init=False)
    n_classes: int = field(init=False)
    cls_aug: str = field(init=False)
    class_alphas: tuple[float, ...] = field(init=False)
    root: Path = field(init=False)
    prior: Path | None = None
    npz: Path = field(init=False)
    man: Path | None = None
    images: torch.Tensor = field(init=False)
    targets: np.ndarray = field(init=False)
    ids: np.ndarray = field(init=False)
    val: Split = field(init=False)
    test: Split | None = None
    counts: np.ndarray = field(init=False)
    pool: list[np.ndarray] = field(init=False)
    plan: pd.DataFrame = field(init=False)
    extra: np.ndarray = field(init=False)
    flow_extra: np.ndarray = field(init=False)
    ros_extra: np.ndarray = field(init=False)
    quota: dict[int, int] = field(init=False)
    ros_quota: dict[int, int] = field(init=False)
    mean: torch.Tensor = field(init=False)
    std: torch.Tensor = field(init=False)
    data: dict = field(init=False)
    train_hashes: set[str] = field(init=False)
    oct_val_clean: np.ndarray | None = None
