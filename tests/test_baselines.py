"""The baselines in notebook 05 run independently of the image generators."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from medaug.cli import parse_args
from medaug.config import Config
from medaug.evaluation import resnet_config
from medaug.planning import plan_for
from medaug.pool import training_pool


class BaselineTests(unittest.TestCase):
    def test_independent_baselines(self):
        for protocol in ("project", "group05"):
            (cfg,) = parse_args(
                "DermaMNIST", ["--protocol", protocol, "--methods", "B0", "b1", "b2"]
            )
            self.assertEqual(cfg.methods, ("E0", "B1", "B2"))
            self.assertEqual(cfg.generators, [])
            for phase in ("train_gen", "generate", "fid", "assets"):
                with self.assertRaises(ValueError):
                    Config("dermamnist", methods=("B1", "B2"), phase=phase).resolved()

    def test_weights_use_real_counts(self):
        ctx = SimpleNamespace(
            cfg=Config("retinamnist"),
            data={},
            cls_aug="rot7",
            targets=np.array([0, 0, 0, 0, 1, 1, 2]),
            n_classes=3,
        )
        sig = resnet_config(ctx, 42, "B1", "pool")
        np.testing.assert_allclose(sig["class_weights"], [7 / 12, 7 / 6, 7 / 3])
        for method in ("E0", "B2", "E9"):
            self.assertNotIn("class_weights", resnet_config(ctx, 42, method, "pool"))

    def test_b2_exact_quotas_and_ids(self):
        for protocol, expected in (("project", 434), ("group05", 814)):
            cfg = Config("dermamnist", protocol=protocol).resolved()
            p = plan_for(cfg)
            labels = np.arange(len(p))
            y = np.repeat(labels, p.train.to_numpy())
            ctx = SimpleNamespace(
                labels=labels,
                n_classes=len(p),
                names=p.name.tolist(),
                counts=p.train.to_numpy(),
                ids=1000 + np.arange(len(y)),
                targets=y,
                pool=[np.flatnonzero(y == k) for k in labels],
                images=torch.arange(len(y))[:, None],
                extra=p.extra.to_numpy(),
            )
            for seed in (42, 43, 44):
                x, train_y, _, rows, counts = training_pool(ctx, seed, "B2")
                self.assertEqual(len(rows), expected)
                self.assertEqual(int(counts.generated.sum()), 0)
                np.testing.assert_array_equal(counts.ros, p.extra)
                rng = np.random.default_rng(seed)
                selected = np.concatenate(
                    [
                        rng.choice(np.flatnonzero(y == k), size=n, replace=True)
                        for k, n in enumerate(ctx.extra)
                        if n
                    ]
                )
                np.testing.assert_array_equal(ctx.ids[selected], rows.train_original_id)
                np.testing.assert_array_equal(x[len(y) :, 0].numpy(), selected)
                np.testing.assert_array_equal(train_y[len(y) :], y[selected])
