"""Offline tests for modules from notebooks 02, 03, 04–05 and 06."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from medaug.cli import parse_args
from medaug.config import Config
from medaug.fid import frechet
from medaug.generators.slerp import (
    select_zero_noise_diverse_anchor_balanced,
    slerp_batch,
)
from medaug.legacy import index_outputs, lookup
from medaug.models.ddpm import UNet
from medaug.models.reacgan import d2d_ce_loss_d, d2d_ce_loss_g
from medaug.planning import plan_for


class IntegrationTests(unittest.TestCase):
    def test_alias_and_protocol(self):
        (cfg,) = parse_args(
            "DermaMNIST",
            [
                "--protocol",
                "group05",
                "--methods",
                "B0",
                "G3_v5",
                "DDPM",
                "--seeds",
                "42",
                "43",
                "44",
            ],
        )
        self.assertEqual(cfg.methods, ("E0", "ACGAN", "CDDPM"))
        self.assertEqual(cfg.seeds, (42, 43, 44))
        self.assertEqual(
            (cfg.resnet_steps, cfg.ddpm_steps, cfg.ddpm_timesteps), (3000, 30000, 1000)
        )
        self.assertEqual(plan_for(cfg).flow.tolist(), [456, 0, 0, 160, 0, 0, 198])
        for c in parse_args("all", ["--protocol", "group05", "--phase", "plan"]):
            plan = plan_for(c)
            self.assertTrue((plan.ros == 0).all())
            self.assertGreater(plan.flow.sum(), 0)

    def test_separate_outputs(self):
        self.assertNotEqual(
            Config("bloodmnist").run_root, Config("bloodmnist", protocol="group05").run_root
        )
        with self.assertRaises(ValueError):
            Config("bloodmnist", methods=("B1", "B2"), phase="assets").resolved()

    def test_ddpm(self):
        torch.set_num_threads(2)
        model = UNet(1, 2, 8)
        imgs = torch.randn(2, 1, 64, 64)
        out = model(imgs, torch.tensor([1, 2]), torch.tensor([0, 1]))
        self.assertEqual(out.shape, imgs.shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_d2d_and_slerp(self):
        e = torch.eye(3, requires_grad=True)
        p = torch.eye(3, requires_grad=True)
        y = torch.arange(3)
        (d2d_ce_loss_d(e, p, y) + d2d_ce_loss_g(e, p, y)).backward()
        self.assertTrue(torch.isfinite(e.grad).all())
        z = slerp_batch(e.detach(), e.detach().roll(1, dims=0), torch.full((3, 1), 0.5))
        torch.testing.assert_close(z.norm(dim=1), torch.ones(3))
        selection = select_zero_noise_diverse_anchor_balanced(
            np.array([0, 1, 2]),
            np.array([-0.1, 0.4, 0.01]),
            np.ones(3),
            e.detach(),
            3,
            0.05,
            np.random.default_rng(42),
        )
        self.assertEqual(selection, [1, 2, 0])

    def test_fid(self):
        for shape in [(5, 8), (12, 3)]:
            a = np.random.default_rng(42).normal(size=shape)
            self.assertAlmostEqual(frechet(a, a), 0, places=6)
            self.assertAlmostEqual(frechet(a, a + 2), 4 * shape[1], places=6)
        self.assertTrue(np.isnan(frechet(a[:1], a)))

    def test_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in [
                "eval_runs/bloodmnist_B0_seed42/best_resnet18.pt",
                "eval_runs/bloodmnist_B1_seed42/best_resnet18.pt",
                "eval_runs/bloodmnist_B2_seed42/best_resnet18.pt",
                "cdcgan_runs/bloodmnist_cdcgan_train_seed42/synthetic_manifest.csv",
                "acgan_v5_runs/bloodmnist_acgan_v5_train_seed42/synthetic_manifest.csv",
                "cddpm_bloodmnist_seed42/cddpm_synthetic_manifest.csv",
            ]:
                p = Path(tmp) / name
                p.parent.mkdir(parents=True)
                p.touch()
            index = index_outputs(tmp)
            self.assertEqual(
                set(lookup(index, "bloodmnist", 42)),
                {"clf_B0", "clf_B1", "clf_B2", "G3_v5", "G4", "CDCGAN"},
            )
            self.assertFalse(lookup(index, "bloodmnist", 43))
