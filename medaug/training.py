"""Train the autoencoder or ResNet with AdamW and save the best validation checkpoint."""

import math
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .checkpoints import cpu_dict, read_pt, recover, save_pt
from .context import Context
from .files import key


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit(ctx: Context, model, out, sig, loss_fn, validate, allow_train=True):
    # validate returns the score to maximize.
    max_grad_norm = sig.get("max_grad_norm", 5.0)
    final = out / "best.pt"
    last = out / "last.pt"
    if recover(ctx, final).is_file():
        ck = read_pt(final, sig)
        model.load_state_dict(ck["model"])
        pd.DataFrame(ck["history"]).to_csv(out / "history.csv", index=False)
        print("Reusing", final, "· step", ck["step"])
        return model.eval(), ck["step"]
    if not allow_train:
        raise FileNotFoundError(f"Missing {final}. Check --resume-root or use --phase all.")
    opt = torch.optim.AdamW(model.parameters(), lr=sig["lr"], weight_decay=1e-4)
    amp = sig.get("cls_aug") == "group05" and ctx.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start, best_score, best_step, best, history = 0, -math.inf, 0, None, []
    if recover(ctx, last).is_file():
        ck = read_pt(last, sig)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best_score, best_step, best, history = (
            ck[k] for k in ("step", "best_score", "best_step", "best", "history")
        )
        if amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        del ck
        print(f"Resuming {out.name} at step {start}")
    total, interval = sig["steps"], sig["interval"]
    t0, loss_sum, n = time.monotonic(), 0.0, 0
    print(out.name, "·", total, "step")
    for step in range(start + 1, total + 1):
        model.train()
        rng = np.random.default_rng([sig["seed"], step, sig["stream"]])
        lr = sig["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (step - 1) / total)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(ctx.device.type, enabled=amp):
            loss = loss_fn(model, rng, step)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite loss in {out.name}, step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        loss_sum += loss.item()
        n += 1
        if step % interval and step != total:
            continue
        row = dict(step=step, train_loss=loss_sum / n, lr=lr)
        model.eval()
        with torch.no_grad():
            score, details = validate(model)
        if not math.isfinite(score):
            raise FloatingPointError("Non-finite validation score.")
        row.update(details)
        if score > best_score:
            best_score, best_step, best = float(score), step, cpu_dict(model)
        history.append(row)
        print(
            "  ",
            "  ".join(f"{k}={v:.5g}" for k, v in row.items()),
            f" · {time.monotonic() - t0:.0f}s",
            flush=True,
        )
        loss_sum, n = 0.0, 0
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        save_pt(
            last,
            dict(
                signature=key(sig),
                step=step,
                model=model.state_dict(),
                opt=opt.state_dict(),
                scaler=scaler.state_dict(),
                history=history,
                best=best,
                best_step=best_step,
                best_score=best_score,
            ),
        )
    model.load_state_dict(best)
    save_pt(final, dict(signature=key(sig), step=best_step, model=best, history=history))
    # best.pt is ready. Remove the temporary optimizer state created by this run.
    if last.exists() and start < total:
        last.unlink()
    return model.eval(), best_step
