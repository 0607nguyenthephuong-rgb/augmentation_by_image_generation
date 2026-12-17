"""Test cDCGAN on CPU without downloading data."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from medaug.cli import parse_args
from medaug.config import Config
from medaug.generators import cdcgan


class CDCGANTests(unittest.TestCase):
    def test_cli(self):
        for name in ("cDCGAN", "DCGAN", "cdcgan"):
            (cfg,) = parse_args("RetinaMNIST", ["--methods", name, "--cdcgan-batch", "16"])
            self.assertEqual(cfg.methods, ("CDCGAN",))
            self.assertEqual(cfg.cdcgan_batch, 16)
        with self.assertRaises(ValueError):
            Config("retinamnist", cdcgan_batch=3).resolved()

    def test_schedule(self):
        for ds, n, epochs, flip in [
            ("octmnist", 6000, 60, True),
            ("retinamnist", 1080, 182, True),
            ("pneumoniamnist", 4708, 60, False),
            ("breastmnist", 320, 400, True),
        ]:
            ctx = SimpleNamespace(
                cfg=Config(ds), targets=range(n), data={}, channels=1, n_classes=2
            )
            cfg = cdcgan.gen_config(ctx, 42, "CDCGAN")
            self.assertEqual((cfg["epochs"], cfg["use_flip"]), (epochs, flip))
            self.assertEqual(cfg["steps"], epochs * (n // 32))

    def test_resume_exact(self):
        torch.set_num_threads(2)
        for ch in [1, 3]:
            ctx = SimpleNamespace(
                cfg=Config("breastmnist", cdcgan_epochs=2, cdcgan_min_steps=2, cdcgan_batch=2),
                prior=None,
                device=torch.device("cpu"),
                targets=np.array([0, 1]),
                data={},
                channels=ch,
                n_classes=2,
                images=torch.randint(256, (2, ch, 64, 64), dtype=torch.uint8),
            )
            cfg = cdcgan.gen_config(ctx, 42, "CDCGAN")
            cfg.update(ngf=4, ndf=4)
            with TemporaryDirectory() as folder:
                out = Path(folder)
                with patch.object(cdcgan, "save_image", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        cdcgan.train(ctx, cfg, out)
                self.assertTrue((out / "latest_checkpoint.pt").is_file())
                resumed, digest = cdcgan.train(ctx, cfg, out)
                self.assertFalse((out / "latest_checkpoint.pt").exists())
                loaded, digest2 = cdcgan.train(ctx, cfg, out)
                self.assertEqual(digest, digest2)
                new = out / "fresh"
                new.mkdir()
                ref, _ = cdcgan.train(ctx, cfg, new)
                z = torch.randn(2, 100)
                y = torch.tensor([0, 1])
                self.assertEqual(ref(z, y).shape, (2, ch, 64, 64))
                self.assertTrue(torch.equal(ref(z, y), resumed(z, y)))
                self.assertTrue(torch.equal(ref(z, y), loaded(z, y)))
