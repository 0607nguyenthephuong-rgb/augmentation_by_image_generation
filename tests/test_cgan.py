"""Offline checks for the independent cGAN backend."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from medaug.checkpoints import read_pt
from medaug.cli import parse_args
from medaug.config import Config
from medaug.generators import cgan
from medaug.generators.registry import backend


def make_context(channels):
    cfg = Config(
        "breastmnist" if channels == 1 else "dermamnist",
        methods=("CGAN",),
        cgan_batch=4,
        cgan_steps=4,
        cgan_best_after=2,
        cgan_save_every=2,
    )
    return SimpleNamespace(
        cfg=cfg,
        prior=None,
        data={},
        channels=channels,
        device=torch.device("cpu"),
        n_classes=2,
        pool=[np.arange(3), np.arange(3, 5)],
        images=torch.randint(256, (5, channels, 64, 64), dtype=torch.uint8),
    )


class CganTests(unittest.TestCase):
    def test_cli_and_protocol(self):
        for proto in ("project", "group05"):
            configs = parse_args(
                "all", ["--protocol", proto, "--methods", "cGAN", "--phase", "plan"]
            )
            self.assertEqual(len(configs), 11)
            for cfg in configs:
                self.assertEqual(cfg.generators, ["CGAN"])
                self.assertEqual(
                    (cfg.cgan_steps, cfg.cgan_best_after, cfg.cgan_batch), (10000, 5000, 64)
                )
        self.assertIsNot(backend("CGAN"), backend("CDCGAN"))
        self.assertIsNot(backend("CGAN"), backend("ACGAN"))
        for threshold in (-1, 10000):
            with self.assertRaises(ValueError):
                Config("breastmnist", cgan_best_after=threshold).resolved()

    def test_score_every_step_and_strict_cutoff(self):
        ctx = make_context(1)
        cfg = cgan.gen_config(ctx, 42, "CGAN")
        cfg["width"] = 4
        with (
            TemporaryDirectory() as tmp,
            patch.object(
                cgan, "update", side_effect=[(0.3, 0.3), (0.1, 0.1), (1.0, 1.0), (0.1, 1.8)]
            ),
        ):
            out = Path(tmp)
            cgan.train(ctx, cfg, out)
            obj = read_pt(out / "gan_best.pt", cfg)
            self.assertEqual(obj["best_step"], 3)
            self.assertEqual(obj["best_score"], 2.0)
            rows = read_pt(out / "gan_last.pt", cfg)["history"]
            self.assertEqual([r["eligible"] for r in rows], [False, False, True, True])

    def test_resume_and_reload(self):
        torch.set_num_threads(2)
        for channels in (1, 3):
            ctx = make_context(channels)
            cfg = cgan.gen_config(ctx, 42, "CGAN")
            cfg["width"] = 4
            with TemporaryDirectory() as tmp:
                out = Path(tmp)

                def interrupt(path, obj):
                    real_save(path, obj)
                    raise InterruptedError()

                real_save = cgan.save_pt
                with patch.object(cgan, "save_pt", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        cgan.train(ctx, cfg, out)
                self.assertEqual(read_pt(out / "gan_last.pt", cfg)["step"], 2)
                resumed, digest = cgan.train(ctx, cfg, out)
                loaded, digest2 = cgan.train(ctx, cfg, out)
                self.assertEqual(digest, digest2)
                fresh = out / "fresh"
                fresh.mkdir()
                reference, _ = cgan.train(ctx, cfg, fresh)
                z, y = torch.randn(2, 128), torch.tensor([0, 1])
                expected = reference(z, y)
                self.assertEqual(expected.shape, (2, channels, 64, 64))
                self.assertTrue(torch.equal(expected, resumed(z, y)))
                self.assertTrue(torch.equal(expected, loaded(z, y)))
                self.assertTrue(torch.isfinite(expected).all())

    def test_generate_requires_trained_model(self):
        ctx = make_context(1)
        ctx.cfg = Config("breastmnist", methods=("CGAN",), phase="generate")
        cfg = cgan.gen_config(ctx, 42, "CGAN")
        cfg["width"] = 4
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            cgan.train(ctx, cfg, Path(tmp))
