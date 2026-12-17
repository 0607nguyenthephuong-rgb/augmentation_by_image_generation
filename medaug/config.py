"""Default run settings. Each Config describes one dataset."""

import json
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SPECS = json.loads(Path(__file__).with_name("datasets.json").read_text(encoding="utf-8"))
BASELINES = ("E0", "B1", "B2")
CONDITIONS = {"E0": "B0", "ACGAN": "G3_v5", "CDDPM": "G4"}
METHODS = {
    "E0": "Real",
    "B1": "Real + class-weighted cross-entropy",
    "B2": "Real + quota-matched random oversampling",
    "E9": "Latent CFM",
    "E12": "Pixel CFM",
    "E14": "Pixel CFM + adversarial + class",
    "CGAN": "Conditional GAN (logistic loss, spectral normalization)",
    "ACGAN": "ReACGAN v5 + SLERP-SMOTE",
    "CDCGAN": "Conditional DCGAN (projection)",
    "CDDPM": "Conditional DDPM",
}
PHASES = ("all", "plan", "train_ae", "train_gen", "generate", "train_resnet", "fid", "assets")
LATENT_SHAPE = (16, 16, 16)
# Specify only the classes to override. Other classes use auto mode and the default alpha.
CLASS_MODE = {name: {} for name in SPECS}
ALPHA_BY_CLASS = {name: {} for name in SPECS}
# CLASS_MODE["bloodmnist"] = {5: "ros"}
# CLASS_MODE["dermamnist"] = {3: "ros", 6: "none"}
# ALPHA_BY_CLASS["retinamnist"] = {1: 0.97, 2: 0.99}
POOL_CAP_BY_DATASET = {"pneumoniamnist": None}
CLS_AUG_BY_DATASET = {
    name: "d4" if name in {"bloodmnist", "dermamnist", "pathmnist", "tissuemnist"} else "rot7"
    for name in SPECS
}


@dataclass(frozen=True)
class Config:
    dataset: str
    methods: tuple[str, ...] = tuple(METHODS)
    phase: str = "all"
    seeds: tuple[int, ...] = (42,)
    sampling_seed: int = 2026
    protocol: str = "project"
    with_assets: bool = False
    train_missing_b0: bool = False
    fid_batch: int = 32
    fid_weights: str | None = None
    legacy_root: str | None = None
    ddpm_steps: int = 30000
    ddpm_batch: int = 16
    ddpm_sample_batch: int = 32
    ddpm_timesteps: int = 1000
    ddpm_ckpt_every: int = 2000
    cgan_steps: int = 10000
    cgan_best_after: int = 5000
    cgan_batch: int = 64
    cgan_save_every: int = 500
    cdcgan_epochs: int = 60
    cdcgan_min_steps: int = 6000
    cdcgan_batch: int = 32
    gan_epochs: int = 90
    gan_min_steps: int = 9000
    gan_batch: int = 32
    gan_filter_steps: int = 1500
    gan_invert_steps: int = 120
    gan_invert_batch: int = 128
    gan_bank: int = 2048
    gan_candidates: int = 8

    data_root: Path = PROJECT / "data"
    work_root: Path = PROJECT / "outputs"
    resume_root: Path | None = None
    allow_download: bool = True
    require_shared: bool = False
    smoke: bool = False
    run_test: bool = False
    export_train_npz: bool = True
    device: str = "auto"

    # Data augmentation rules
    gen_ratio: float = 0.5
    ros_ratio: float = 0.5
    min_real_for_flow: int = 100
    pool_cap: int | None = 800
    class_mode: dict = field(default_factory=lambda: deepcopy(CLASS_MODE))
    alpha_by_class: dict = field(default_factory=lambda: deepcopy(ALPHA_BY_CLASS))
    pool_cap_by_dataset: dict = field(default_factory=lambda: deepcopy(POOL_CAP_BY_DATASET))
    cls_aug_by_dataset: dict = field(default_factory=lambda: deepcopy(CLS_AUG_BY_DATASET))
    filter_mode: str = "off"
    alpha: float = 0.98
    max_attempts_per_image: int = 300

    # Autoencoder, Flow Matching and the E14 critic
    ae_steps: int = 4000
    ae_lr: float = 3e-4
    ae_batch: int = 64
    flow_steps: int = 10000
    flow_lr: float = 2e-4
    flow_batch: int = 32
    unet_width: int = 32
    d_width: int = 32
    d_lr: float = 1e-4
    lambda_adv: float = 0.05
    lambda_cls: float = 0.05
    warmup_steps: int = 2000
    ramp_steps: int = 1000
    aux_t_min: float = 0.5
    ema_decay: float = 0.999
    ode_steps: int = 24
    gen_batch: int = 32
    check_every: int = 500

    # ResNet-18
    resnet_steps: int = 4000
    cls_lr: float = 1e-3
    cls_batch: int = 32
    cls_eval_every: int = 200
    eval_batch: int = 128
    preview_n: int = 6

    @property
    def run_root(self) -> Path:
        base = self.work_root / ("smoke" if self.smoke else "full")
        return base if self.protocol == "project" else base / self.protocol

    @property
    def generators(self):
        return [m for m in self.methods if m not in BASELINES]

    def resolved(self):
        cfg = replace(self, resnet_steps=3000) if self.protocol == "group05" else self
        if self.smoke:
            cfg = replace(
                self,
                ddpm_steps=2,
                ddpm_batch=2,
                ddpm_sample_batch=4,
                ddpm_timesteps=4,
                ddpm_ckpt_every=1,
                cgan_steps=2,
                cgan_best_after=0,
                cgan_batch=4,
                cgan_save_every=1,
                cdcgan_epochs=1,
                cdcgan_min_steps=1,
                cdcgan_batch=4,
                gan_epochs=1,
                gan_min_steps=1,
                gan_batch=4,
                gan_filter_steps=2,
                gan_invert_steps=2,
                gan_invert_batch=4,
                gan_bank=8,
                gan_candidates=2,
                ae_steps=2,
                flow_steps=4,
                resnet_steps=2,
                warmup_steps=1,
                ramp_steps=2,
                flow_batch=6,
                ae_batch=6,
                cls_batch=4,
                gen_batch=4,
                check_every=2,
                cls_eval_every=1,
                ode_steps=2,
                eval_batch=32,
                run_test=False,
                seeds=self.seeds[:1],
            )
        cfg.validate()
        return cfg

    def validate(self):
        if (
            self.protocol not in ("project", "group05")
            or self.gan_batch % 2
            or self.cdcgan_batch % 2
        ):
            raise ValueError("Check the protocol and use even batch sizes for ACGAN and cDCGAN.")
        if type(self.cgan_best_after) is not int or not 0 <= self.cgan_best_after < self.cgan_steps:
            raise ValueError("cgan_best_after must be an integer from 0 to cgan_steps - 1.")
        if self.with_assets and self.phase not in ("all", "train_resnet"):
            raise ValueError("--with-assets requires the all or train_resnet phase.")
        if self.train_missing_b0 and not (self.phase == "assets" or self.with_assets):
            raise ValueError("--train-missing-b0 requires --phase assets or --with-assets.")
        if self.legacy_root and not (self.phase in ("assets", "fid") or self.with_assets):
            raise ValueError("--legacy-root is available only for FID and asset packaging.")
        if (self.phase in ("fid", "assets") or self.with_assets) and not self.generators:
            raise ValueError("FID requires at least one generator.")
        if self.dataset not in SPECS or self.phase not in PHASES:
            raise ValueError("Check the dataset name and phase.")
        if (
            not self.methods
            or len(set(self.methods)) != len(self.methods)
            or set(self.methods) - METHODS.keys()
        ):
            raise ValueError(f"Choose distinct methods from {tuple(METHODS)}")
        if self.phase in ("train_gen", "generate") and not self.generators:
            raise ValueError("Select at least one generator, such as E14.")
        if self.phase == "train_ae" and "E9" not in self.methods:
            raise ValueError("Only E9 uses the autoencoder. Include E9 when running train_ae.")
        if self.filter_mode not in ("off", "audit", "strict") or self.device not in (
            "auto",
            "cuda",
            "cpu",
        ):
            raise ValueError("Check filter_mode and device.")
        for mapping in (
            self.class_mode,
            self.alpha_by_class,
            self.pool_cap_by_dataset,
            self.cls_aug_by_dataset,
        ):
            if set(mapping) - SPECS.keys():
                raise ValueError(f"Invalid dataset name {set(mapping) - SPECS.keys()}")
        if self.cls_aug_by_dataset.get(self.dataset) not in ("d4", "rot7", "none"):
            raise ValueError("Check CLS_AUG_BY_DATASET.")
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or not all(type(s) is int and 0 <= s < 2**32 - 1 for s in self.seeds)
            or self.sampling_seed < 0
        ):
            raise ValueError("Check seeds and sampling_seed.")
        if not all(
            math.isfinite(lr) and lr > 0
            for lr in (self.ae_lr, self.flow_lr, self.cls_lr, self.d_lr)
        ):
            raise ValueError("Learning rates must be positive and finite.")
        if not (
            0 <= self.ema_decay < 1
            and 0 <= self.aux_t_min < 1
            and 0 <= self.warmup_steps < self.flow_steps
        ):
            raise ValueError("Check ema_decay, aux_t_min, warmup_steps and flow_steps.")
        if not all(math.isfinite(w) and w >= 0 for w in (self.lambda_cls, self.lambda_adv)):
            raise ValueError("Loss weights must be nonnegative and finite.")
        if self.unet_width % 8 or self.d_width % 8 or self.flow_batch < 2:
            raise ValueError("Widths must be divisible by 8 and flow_batch must be at least 2.")
        for name in (
            "ddpm_steps",
            "ddpm_batch",
            "ddpm_sample_batch",
            "ddpm_timesteps",
            "ddpm_ckpt_every",
            "cgan_steps",
            "cgan_batch",
            "cgan_save_every",
            "cdcgan_epochs",
            "cdcgan_min_steps",
            "cdcgan_batch",
            "gan_epochs",
            "gan_min_steps",
            "gan_batch",
            "gan_filter_steps",
            "gan_invert_steps",
            "gan_invert_batch",
            "gan_bank",
            "gan_candidates",
            "fid_batch",
            "ae_steps",
            "flow_steps",
            "resnet_steps",
            "ae_batch",
            "flow_batch",
            "cls_batch",
            "gen_batch",
            "eval_batch",
            "check_every",
            "cls_eval_every",
            "ode_steps",
            "preview_n",
            "unet_width",
            "d_width",
            "max_attempts_per_image",
            "ramp_steps",
        ):
            n = getattr(self, name)
            if type(n) is not int or n < 1:
                raise ValueError(f"{name} must be a positive integer.")
