"""Offline tests. Run from the directory containing main.py."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from medaug.checkpoints import read_pt, save_pt
from medaug.cli import parse_args
from medaug.config import METHODS, SPECS, Config
from medaug.context import Context
from medaug.data import locate, selected_ids
from medaug.files import key
from medaug.filtering import ratio_test
from medaug.generators.registry import BACKENDS
from medaug.models.autoencoder import Autoencoder
from medaug.models.latent import Velocity
from medaug.models.pixel import ImageCritic, PixelUNet
from medaug.planning import plan_for, resolve_alphas
from medaug.pool import training_pool


class ProjectTests(unittest.TestCase):
    def test_defaults(self):
        (cfg,) = parse_args("DermaMNIST", [])
        self.assertEqual(cfg.dataset, "dermamnist")
        self.assertEqual(
            cfg.methods, ("E0", "B1", "B2", "E9", "E12", "E14", "CGAN", "ACGAN", "CDCGAN", "CDDPM")
        )
        self.assertEqual(set(BACKENDS), set(METHODS) - {"E0", "B1", "B2"})
        self.assertEqual((cfg.ae_steps, cfg.flow_steps, cfg.resnet_steps), (4000, 10000, 4000))
        self.assertFalse(cfg.run_test)
        (cfg,) = parse_args("DermaMNIST", ["--dataset", "OCTMNIST", "--methods", "e14", "--smoke"])
        self.assertEqual((cfg.dataset, cfg.methods, cfg.resnet_steps), ("octmnist", ("E14",), 2))

    def test_all_datasets(self):
        configs = parse_args("all", ["--phase", "plan"])
        self.assertEqual(len(configs), 11)
        for cfg in configs:
            with self.subTest(dataset=cfg.dataset):
                spec = SPECS[cfg.dataset]
                ids = selected_ids(spec)
                self.assertEqual(len(ids), sum(spec["counts"]))
                self.assertEqual(len(spec["codes"]), len(spec["labels"]))
                self.assertTrue(np.all(np.diff(ids) > 0))
                plan = plan_for(cfg)
                self.assertTrue((plan.flow * plan.ros == 0).all())
                self.assertTrue((plan.train + plan.flow + plan.ros == plan.augmented).all())
                self.assertEqual(plan.loc[plan.train.idxmax(), "extra"], 0)
                self.assertTrue((plan_for(cfg, smoke=True).extra <= 2).all())

    def test_reference_counts(self):
        for ds, expected in {
            "dermamnist": (7007, 345, 89),
            "pneumoniamnist": (4708, 607, 0),
            "retinamnist": (1080, 264, 33),
            "octmnist": (6000, 409, 0),
        }.items():
            plan = plan_for(Config(ds))
            self.assertEqual(tuple(plan[["train", "flow", "ros"]].sum()), expected)

    def test_class_modes_and_alpha(self):
        cfg = Config("dermamnist", filter_mode="audit")
        cfg.class_mode[cfg.dataset] = {0: "none", 1: "ros", 3: "generate"}
        cfg.alpha_by_class[cfg.dataset] = {3: 0.96}
        plan = plan_for(cfg)
        self.assertEqual(
            (plan.extra[0], plan.ros[1], plan.flow[3], plan.alpha[3]), (0, 179, 40, 0.96)
        )
        self.assertEqual(Config("dermamnist").class_mode["dermamnist"], {})
        with self.assertRaises(ValueError):
            resolve_alphas(0.99, {7: 1}, 7)
        with self.assertRaises(ValueError):
            resolve_alphas(1.01, {}, 7)

    def test_strict_threshold(self):
        pts = torch.tensor([[0.5, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
        centers = torch.tensor([[0.0, 0.0], [3.0, 0.0], [10.0, 0.0]])
        passed, *_, dist = ratio_test(pts, centers, 0, 0.5)
        self.assertEqual(passed.tolist(), [True, False, False, False])
        self.assertTrue(torch.equal(passed, (dist[:, 0:1] < 0.5 * dist[:, 1:]).all(1)))

    def test_pool_counts(self):
        ctx = Context(Config("breastmnist"), torch.device("cpu"))
        ctx.labels = np.arange(2)
        ctx.n_classes = 2
        ctx.names = ["A", "B"]
        ctx.ids = np.arange(6)
        ctx.targets = np.array([0, 0, 0, 0, 1, 1])
        ctx.images = torch.arange(6, dtype=torch.uint8).reshape(-1, 1, 1, 1)
        ctx.pool = [np.flatnonzero(ctx.targets == k) for k in ctx.labels]
        ctx.counts = np.array([4, 2])
        ctx.flow_extra = np.array([1, 0])
        ctx.ros_extra = np.array([0, 1])
        ctx.extra = ctx.flow_extra + ctx.ros_extra
        real = training_pool(ctx, 42, "E0")
        weighted = training_pool(ctx, 42, "B1")
        self.assertIs(weighted[0], ctx.images)
        np.testing.assert_array_equal(weighted[1], ctx.targets)
        self.assertTrue(weighted[3].empty)
        ros = training_pool(ctx, 42, "B2")
        with patch(
            "medaug.pool.verify_pngs",
            return_value=(torch.full((1, 1, 1, 1), 8, dtype=torch.uint8), np.array([0]), "hash"),
        ):
            mixed = training_pool(ctx, 42, "E14")
        self.assertEqual(len(real[0]), 6)
        np.testing.assert_array_equal(ros[1], mixed[1])
        self.assertEqual(len(ros[3]), 2)
        rng = np.random.default_rng(42)
        selected = [rng.choice(pool, size=1, replace=True)[0] for pool in ctx.pool]
        self.assertEqual(ros[3].train_original_id.tolist(), selected)
        self.assertFalse(ros[4].generated.any())
        self.assertIn(mixed[3].train_original_id.iloc[0], ctx.pool[1])

    def test_offline(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                locate(Config("bloodmnist", data_root=Path(tmp), allow_download=False))

    def test_checkpoint(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "best.pt"
            sig = {"seed": 42}
            save_pt(path, {"signature": key(sig), "step": 1})
            self.assertEqual(read_pt(path, sig)["step"], 1)
            with self.assertRaises(ValueError):
                read_pt(path, {"seed": 43})

    @torch.no_grad()
    def test_model_shapes(self):
        torch.set_num_threads(min(torch.get_num_threads(), 2))
        for channels, k in [(1, 2), (3, 7)]:
            x = torch.zeros(2, channels, 64, 64)
            y = torch.tensor([0, k - 1])
            t = torch.tensor([0.25, 0.75])
            ae = Autoencoder(channels)
            z = ae.enc(x)
            self.assertEqual(tuple(z.shape), (2, 16, 16, 16))
            self.assertEqual(ae.dec(z).shape, x.shape)
            self.assertEqual(Velocity(k, 16)(z, t, torch.full_like(y, k), y).shape, z.shape)
            self.assertEqual(PixelUNet(8, channels, k)(x, t, y).shape, x.shape)
            self.assertEqual(ImageCritic(8, channels, k)(x)[1].shape, (2, k))
