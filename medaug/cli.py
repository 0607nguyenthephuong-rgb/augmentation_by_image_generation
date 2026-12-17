"""Terminal and VS Code entry point. The plan phase requires no image downloads or torch imports."""

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .config import METHODS, PHASES, SPECS, Config
from .files import key, write_json
from .planning import plan_for


def method_name(value):
    value = value.upper()
    return {
        "REACGAN": "ACGAN",
        "G3": "ACGAN",
        "G3_V5": "ACGAN",
        "DCGAN": "CDCGAN",
        "DDPM": "CDDPM",
        "G4": "CDDPM",
        "B0": "E0",
    }.get(value, value)


def parse_args(default_dataset, argv=None):
    parser = argparse.ArgumentParser(
        description="MedMNIST+ 64×64 • ResNet-18",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str.lower,
        choices=[*SPECS, "all"],
        default=default_dataset.lower(),
        help="Dataset name or all",
    )
    parser.add_argument(
        "--methods",
        type=method_name,
        nargs="+",
        choices=list(METHODS),
        default=list(Config.methods),
        help="Methods to run",
    )
    parser.add_argument("--phase", choices=PHASES, default=Config.phase, help="Phase")
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(Config.seeds), help="Training seeds"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a quick check with the first seed and skip test evaluation",
    )
    parser.add_argument(
        "--test",
        dest="run_test",
        action="store_true",
        help="Evaluate the best checkpoint on the test set",
    )
    parser.add_argument(
        "--device", choices=("auto", "cuda", "cpu"), default=Config.device, help="Device"
    )
    parser.add_argument(
        "--filter-mode",
        choices=("off", "audit", "strict"),
        default=Config.filter_mode,
        help="Filter images using E0 features",
    )
    parser.add_argument(
        "--alpha", type=float, default=Config.alpha, help="Default distance threshold"
    )
    parser.add_argument(
        "--data-root", type=Path, default=Config.data_root, help="Directory containing NPZ files"
    )
    parser.add_argument(
        "--output", dest="work_root", type=Path, default=Config.work_root, help="Output directory"
    )
    parser.add_argument(
        "--resume-root", type=Path, help="Previous output directory containing full/ or smoke/"
    )
    parser.add_argument(
        "--offline", dest="allow_download", action="store_false", help="Use local data only"
    )
    parser.add_argument("--require-shared", action="store_true", help="Require split_manifest.csv")
    parser.add_argument(
        "--no-export",
        dest="export_train_npz",
        action="store_false",
        help="Skip the additional training NPZ export",
    )
    parser.add_argument(
        "--protocol",
        choices=("project", "group05"),
        default=Config.protocol,
        help="Augmentation plan and ResNet evaluation protocol",
    )
    parser.add_argument(
        "--with-assets",
        action="store_true",
        help="Calculate FID and create the ZIP after evaluation",
    )
    parser.add_argument("--fid-weights", help="Local Inception weights file for torch-fidelity")
    parser.add_argument("--fid-batch", type=int, default=Config.fid_batch)
    parser.add_argument(
        "--legacy-root",
        help="Kaggle output directory for loading G3_v1/G3_v5/CDCGAN/G4 results and earlier checkpoints during the fid or assets phase",
    )
    parser.add_argument(
        "--cdcgan-batch",
        type=int,
        default=Config.cdcgan_batch,
        help="Even batch size for cDCGAN training",
    )
    parser.add_argument(
        "--cgan-steps", type=int, default=Config.cgan_steps, help="Total cGAN training steps"
    )
    parser.add_argument(
        "--cgan-best-after",
        type=int,
        default=Config.cgan_best_after,
        help="Only later cGAN steps qualify for best checkpoint selection",
    )
    parser.add_argument(
        "--cgan-batch", type=int, default=Config.cgan_batch, help="cGAN training batch size"
    )
    parser.add_argument("--ddpm-sample-batch", type=int, default=Config.ddpm_sample_batch)
    parser.add_argument(
        "--train-missing-b0",
        action="store_true",
        help="Train E0 if the B0 checkpoint is missing during asset packaging",
    )
    parser.set_defaults(
        smoke=Config.smoke,
        run_test=Config.run_test,
        allow_download=Config.allow_download,
        require_shared=Config.require_shared,
        export_train_npz=Config.export_train_npz,
        resume_root=Config.resume_root,
    )
    opts = vars(parser.parse_args(argv))
    ds = opts.pop("dataset")
    if ds != "all" and ds not in SPECS:
        parser.error(f"Dataset {ds!r} is unsupported. Choose from {', '.join(SPECS)}.")
    if opts["run_test"] and (
        opts["smoke"] or opts["phase"] not in ("all", "train_resnet", "assets")
    ):
        parser.error(
            "--test requires the all, assets or train_resnet phase and cannot be combined with --smoke."
        )
    for option in ("methods", "seeds"):
        opts[option] = tuple(opts[option])
    for option in ("data_root", "work_root", "resume_root"):
        if opts[option] is not None:
            opts[option] = opts[option].expanduser().resolve()
    try:
        return [
            Config(dataset=name, **opts).resolved() for name in (SPECS if ds == "all" else [ds])
        ]
    except ValueError as e:
        parser.error(str(e))


def main(default_dataset, argv=None):
    configs = parse_args(default_dataset, argv)
    cfg = configs[0]

    settings = asdict(cfg)
    for optional in ("fid_weights", "legacy_root"):
        settings.pop(optional)
    for name in ("work_root", "data_root", "resume_root"):
        settings.pop(name)
    dest = cfg.run_root / ("runs_" + key([[c.dataset for c in configs], settings]))
    dest.mkdir(parents=True, exist_ok=True)
    settings.pop("dataset")
    write_json(dest / "settings.json", {"datasets": [c.dataset for c in configs], **settings})
    print("Methods", ", ".join(cfg.methods), "· phase", cfg.phase, "· seeds", cfg.seeds)
    full_plan = pd.concat([plan_for(c) for c in configs], ignore_index=True)
    full_plan.to_csv(dest / "full_plan.csv", index=False)
    print("Full augmentation plan for each generator")
    print(
        full_plan.groupby("dataset", sort=False)[["train", "flow", "ros", "augmented"]]
        .sum()
        .to_string()
    )
    print("Per-class details", dest / "full_plan.csv")
    if cfg.phase == "plan":
        return
    import matplotlib

    matplotlib.use("Agg")
    from .pipeline import run_datasets

    result = run_datasets(configs, dest) if cfg.phase not in ("fid", "assets") else None
    if cfg.phase in ("fid", "assets") or cfg.with_assets:
        from .assets import build_assets

        build_assets(configs, dest, pack=cfg.phase != "fid")
    return result
