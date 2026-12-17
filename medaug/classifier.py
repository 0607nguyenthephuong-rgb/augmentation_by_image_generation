"""Train ResNet-18 on the selected training set and evaluate the best checkpoint."""

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoints import folder
from .config import BASELINES, CONDITIONS, METHODS
from .context import Context
from .data import read_split
from .evaluation import augment, classifier, evaluate, resnet_config
from .files import write_json
from .pool import training_pool
from .training import fit, seed_all


def run_resnet(ctx: Context, seed, method, allow_test=True):
    images, labels, ref, ros, counts = training_pool(ctx, seed, method)
    seed_all(seed)
    sig = resnet_config(ctx, seed, method, ref)
    out = folder(ctx, "resnet_" + method, sig)
    weights = None
    if method == "B1":
        counts["class_weight"] = sig["class_weights"]
        weights = torch.tensor(sig["class_weights"], dtype=torch.float32, device=ctx.device)
    ros.to_csv(out / "ros_manifest.csv", index=False)
    counts.to_csv(out / "pool_by_class.csv", index=False)
    print(method, "· ResNet training set\n", counts.to_string(index=False))
    batches = len(labels) // ctx.cfg.cls_batch
    if batches < 1:
        raise ValueError("CLS_BATCH exceeds the training set size")
    current, order = None, None

    def loss(net, rng, step):
        nonlocal current, order
        epoch, offset = divmod(step - 1, batches)
        if epoch != current:
            order = np.random.default_rng([seed, epoch, 778]).permutation(len(labels))
            current = epoch
        idx = order[offset * ctx.cfg.cls_batch : (offset + 1) * ctx.cfg.cls_batch]
        x = augment(ctx, images[idx], rng)
        y = torch.as_tensor(labels[idx], device=ctx.device, dtype=torch.long)
        return F.cross_entropy(net(x), y, weight=weights)

    def validation(net):
        score = evaluate(ctx, net, ctx.val)["macro_f1"]
        return score, {"val_macro_f1": score}

    net, step = fit(ctx, classifier(ctx), out, sig, loss, validation)
    val = evaluate(ctx, net, ctx.val, out, "val")
    description = METHODS[method]
    if method not in BASELINES:
        if not ctx.quota:
            description = "ROS only" if len(ros) else "Real only"
        elif len(ros):
            description += " + ROS"
    row = dict(
        dataset=ctx.cfg.dataset,
        seed=seed,
        method=method,
        condition=CONDITIONS.get(method, method),
        protocol=ctx.cfg.protocol,
        description=description,
        generated_classes=",".join(map(str, counts.loc[counts.generated > 0, "class_id"])),
        ros_classes=",".join(map(str, counts.loc[counts.ros > 0, "class_id"])),
        n_train=len(labels),
        n_generated=int(counts.generated.sum()),
        n_ros=len(ros),
        n_extra=len(labels) - len(ctx.targets),
        best_step=step,
        run_dir=str(out.relative_to(ctx.root)),
    )
    row.update({"val_" + k: v for k, v in val.items()})
    if ctx.cfg.run_test and allow_test:
        if ctx.test is None:
            ctx.test = read_split(ctx, "test")
        results = evaluate(ctx, net, ctx.test, out, "test")
        row.update({"test_" + k: v for k, v in results.items()})
    write_json(
        out / ("scores_test.json" if ctx.cfg.run_test and allow_test else "scores_val.json"), row
    )
    print(method, "· best step", step, "· val Macro-F1", round(val["macro_f1"], 4))
    return row
