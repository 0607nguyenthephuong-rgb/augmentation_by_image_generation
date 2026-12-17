"""Plan per-class augmentation from the shared training counts."""

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SPECS, Config


def resolve_alphas(default, overrides, K):
    def checked(name, value):
        if type(value) not in (int, float) or not 0 < value <= 1:
            raise ValueError(f"{name} = {value!r} is invalid. Use a value in (0, 1].")
        return float(value)

    values = [checked("ALPHA", default)] * K
    if not isinstance(overrides, dict):
        raise ValueError("ALPHA_BY_CLASS must be a dictionary such as {4: 0.99}.")
    for k, value in overrides.items():
        if type(k) is not int or not 0 <= k < K:
            raise ValueError(f"ALPHA_BY_CLASS contains ID {k!r} outside the integer range from 0 to {K - 1}.")
        if value is not None:
            values[k] = checked(f"ALPHA_BY_CLASS[{k}]", value)
    return tuple(values)


def make_class_plan(counts, modes, min_real, gen_ratio, ros_ratio, cap, smoke):
    counts = np.asarray(counts, dtype=np.int64)
    if not isinstance(modes, dict):
        raise ValueError('CLASS_MODE must be a dictionary, for example {5: "ros"}.')
    for k, v in modes.items():
        if type(k) is not int or not 0 <= k < len(counts):
            raise ValueError(
                f"Invalid class ID {k!r}. Expected an integer from 0 to {len(counts) - 1}."
            )
        if not isinstance(v, str) or v.strip().lower() not in ("generate", "ros", "none", "auto"):
            raise ValueError(f'CLASS_MODE[{k}] = {v!r}. Use "generate", "ros", "none" or "auto".')
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("Use a positive integer POOL_CAP or None.")
    if type(min_real) is not int or min_real < 0:
        raise ValueError("MIN_REAL_FOR_FLOW must be a nonnegative integer.")
    for name, value in (("GEN_RATIO", gen_ratio), ("ROS_RATIO", ros_ratio)):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a number between 0 and 1.")
    rows = []
    for k, n in enumerate(counts.tolist()):
        requested = modes.get(k, "auto").strip().lower()
        mode = requested
        if mode == "auto":
            mode = "none" if n == counts.max() else ("ros" if n < min_real else "generate")
        ratio = {"generate": gen_ratio, "ros": ros_ratio, "none": 0.0}[mode]
        wanted = math.floor(n * ratio)
        planned = wanted if cap is None else min(wanted, max(0, cap - n))
        actual = min(2, planned) if smoke else planned
        rows.append(
            dict(
                class_id=k,
                train=n,
                requested=requested,
                mode=mode if actual else "none",
                capped=planned < wanted,
                planned_extra=planned,
                target_pool=n + planned,
                flow=actual if mode == "generate" else 0,
                ros=actual if mode == "ros" else 0,
                extra=actual,
                augmented=n + actual,
            )
        )
        if requested in ("ros", "generate") and not actual:
            print(f"Class {k}: {requested} requested but 0 additions. Check POOL_CAP and ratios.")
    return pd.DataFrame(rows)


def plan_for(cfg: Config, smoke=False):
    ds = cfg.dataset
    spec = SPECS[ds]
    cap = cfg.pool_cap_by_dataset.get(ds, cfg.pool_cap)
    table = make_class_plan(
        spec["counts"],
        cfg.class_mode.get(ds, {}),
        cfg.min_real_for_flow,
        cfg.gen_ratio,
        cfg.ros_ratio,
        cap,
        smoke,
    )
    if cfg.protocol == "group05":
        ref = pd.read_csv(Path(__file__).with_name("group_plan.csv"))
        ref = ref[ref.dataset == ds].sort_values("class_id")
        if (
            ref.class_id.tolist() != list(range(len(table)))
            or ref.real_train_count.tolist() != spec["counts"]
        ):
            raise ValueError(f"Shared quotas do not match the training set for {ds}")
        quota = ref.synthetic_quota.to_numpy(dtype=np.int64)
        table["requested"] = "group05"
        table["planned_extra"] = quota
        table["target_pool"] = table.train + quota
        table["flow"] = np.minimum(quota, 2) if smoke else quota
        table["ros"] = 0
        table["extra"] = table.flow
        table["augmented"] = table.train + table.extra
        table["mode"] = np.where(quota > 0, "generate", "none")
        table["capped"] = False
    table.insert(0, "dataset", ds)
    table.insert(2, "name", spec["codes"])
    table.insert(3, "class_name", spec["labels"])
    alphas = resolve_alphas(cfg.alpha, cfg.alpha_by_class.get(ds, {}), len(spec["counts"]))
    table["alpha"] = [
        alphas[k] if n and cfg.filter_mode != "off" else np.nan for k, n in enumerate(table.flow)
    ]
    return table
