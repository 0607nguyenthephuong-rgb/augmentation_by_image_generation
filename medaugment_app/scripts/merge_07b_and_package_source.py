"""
1. Download & unpack `quyen2k6/07b-complete-fid-and-plugin-packer` (`plugin_assets_bundle.zip`)
   into `f:/Code/IntroDL/medaugment_app/assets/`.
2. Merge 06c + 07b FID tables into complete 11/11 `fid_scores.csv` & `fid_per_class.csv`
   (covering G3_v5 11/11, G3_v1 11/11, and Quang G4_cDDPM accessible datasets!).
3. Merge Quang's full `ALL_G4_EVAL_RESULTS.csv` (adding exact test_accuracy + auroc_std)
   into `eval_group_summary.csv`.
4. Build clean <500KB `f:/Code/IntroDL/G3_Quyen_SourceCode_Package.zip` for Phuong.

Set the KAGGLE_OUT_DIR environment variable to change the download folder
(default: `medaugment_app/scripts/_kaggle_out/k_out_07b`).
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(r"f:/Code/IntroDL")
APP_ROOT = ROOT / "medaugment_app"
ASSETS = APP_ROOT / "assets"
BENCH = ASSETS / "benchmarks"
DL_DIR = Path(
    os.environ.get(
        "KAGGLE_OUT_DIR",
        Path(__file__).resolve().parent / "_kaggle_out" / "k_out_07b",
    )
)
DL_DIR.mkdir(parents=True, exist_ok=True)

# 1. Download 07b bundle
res = subprocess.run(
    [sys.executable, "-m", "kaggle", "kernels", "output", "quyen2k6/07b-complete-fid-and-plugin-packer", "-p", str(DL_DIR)],
    capture_output=True, text=True,
)
print(res.stdout)
if res.returncode != 0:
    print("STDERR:", res.stderr)
    sys.exit(res.returncode)

zp = DL_DIR / "plugin_assets_bundle.zip"
assert zp.exists(), f"Missing {zp}; files={list(DL_DIR.glob('*'))}"
print(f"Unpacking {zp} ({zp.stat().st_size/(1024**2):.2f} MB) -> {ASSETS}")
with zipfile.ZipFile(zp) as zf:
    zf.extractall(ASSETS)

# 2. Merge 06c + 07b FID tables cleanly (deduplicating on dataset, condition, seed)
def merge_csvs(p1: Path, p2: Path, dedup_cols):
    dfs = [pd.read_csv(p) for p in [p1, p2] if p.exists() and p.stat().st_size > 10]
    if not dfs:
        return pd.DataFrame()
    out = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=dedup_cols, keep="last")
    return out.sort_values(dedup_cols).reset_index(drop=True)

df_runs = merge_csvs(BENCH / "fid_per_run.csv", BENCH / "fid_per_run_extra.csv", ["dataset", "condition", "seed"])
df_cls  = merge_csvs(BENCH / "fid_per_class.csv", BENCH / "fid_per_class_extra.csv", ["dataset", "condition", "seed", "class_id"])

df_runs.to_csv(BENCH / "fid_per_run.csv", index=False)
df_cls.to_csv(BENCH / "fid_per_class.csv", index=False)

df_agg = (
    df_runs.groupby(["dataset", "condition"], as_index=False)
    .agg(
        n_seeds=("seed", "count"),
        fid_minority_pool_mean=("fid_minority_pool", "mean"),
        fid_minority_pool_std=("fid_minority_pool", "std"),
        fid_macro_per_class_mean=("fid_macro_per_class", "mean"),
        fid_macro_per_class_std=("fid_macro_per_class", "std"),
    )
)
df_agg["fid_minority_pool_std"] = df_agg["fid_minority_pool_std"].fillna(0.0)
df_agg["fid_macro_per_class_std"] = df_agg["fid_macro_per_class_std"].fillna(0.0)
df_agg.to_csv(BENCH / "fid_scores.csv", index=False)
shutil.copy2(BENCH / "fid_scores.csv", ROOT / "fid_scores_summary.csv")

print("\n=== COMPLETE MERGED FID SUMMARY ===")
print(df_agg.round(2).to_string(index=False))
print("\nFID counts by condition:")
print(df_agg.groupby("condition")["dataset"].count().to_string())

# 3. Merge Quang's full ALL_G4_EVAL_RESULTS.csv (adds exact test_accuracy + auroc_std!)
q_csv = BENCH / "ALL_G4_EVAL_RESULTS.csv"
if q_csv.exists():
    qdf = pd.read_csv(q_csv)
    q_agg = (
        qdf.groupby("dataset", as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            test_balanced_accuracy_mean=("test_balanced_accuracy", "mean"),
            test_balanced_accuracy_std=("test_balanced_accuracy", "std"),
            test_accuracy_mean=("test_accuracy", "mean"),
            test_accuracy_std=("test_accuracy", "std"),
            test_macro_ovr_auroc_mean=("test_macro_ovr_auroc", "mean"),
            test_macro_ovr_auroc_std=("test_macro_ovr_auroc", "std"),
        )
    )
    q_agg["condition"] = "G4_cDDPM"
    base = pd.read_csv(ROOT / "eval_all_11_datasets_3seed_summary_v5.csv")
    for col in base.columns:
        if col not in q_agg.columns:
            q_agg[col] = float("nan")
    q_agg = q_agg[base.columns]
    merged = pd.concat([base, q_agg], ignore_index=True)
    ord_m = {"B0": 0, "B1": 1, "B2": 2, "G3": 3, "G3_v5": 4, "G4_cDDPM": 5}
    merged["_o"] = merged["condition"].map(ord_m).fillna(99)
    merged = merged.sort_values(["dataset", "_o"]).drop(columns=["_o"]).reset_index(drop=True)
    merged.to_csv(BENCH / "eval_group_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\nUpdated eval_group_summary.csv with full G4 test_accuracy & auroc_std ({len(merged)} rows).")

# 4. Build clean source-code package ZIP for Phuong (<1 MB, excludes .pt checkpoints & raw galleries)
pkg_zip = ROOT / "G3_Quyen_SourceCode_Package.zip"
with zipfile.ZipFile(pkg_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    top_files = [
        (ROOT / "02_acgan_v5_champion_3seed.ipynb", "notebooks/02_acgan_v5_champion_3seed.ipynb"),
        (APP_ROOT / "scripts" / "06_fid_and_app_assets_packer.ipynb", "notebooks/06_fid_and_app_assets_packer.ipynb"),
        (ROOT / "shared_dataset.py", "shared/shared_dataset.py"),
        (ROOT / "augmentation_plan.csv", "shared/augmentation_plan.csv"),
        (ROOT / "data_checks.json", "shared/data_checks.json"),
        (ROOT / "eval_all_11_datasets_3seed_summary_v5.csv", "results/eval_all_11_datasets_3seed_summary_v5.csv"),
        (BENCH / "eval_group_summary.csv", "results/eval_group_summary_B0_B1_B2_G3_G4.csv"),
        (ROOT / "fid_scores_summary.csv", "results/fid_scores_summary.csv"),
        (ROOT / "results_all_runs.csv", "results/results_all_runs_81runs.csv"),
        (ROOT / "RESULTS_BEST_CHAMPION.md", "results/RESULTS_BEST_CHAMPION.md"),
    ]
    for src, arc in top_files:
        if src.exists():
            zf.write(src, arc)

    # Add MedAugment Studio app source code (NO .pt checkpoints, NO gallery PNGs)
    for rel in ["web_server.py", "requirements.txt", "README.md"]:
        p = APP_ROOT / rel
        if p.exists():
            zf.write(p, f"medaugment_app/{rel}")
    for p in sorted((APP_ROOT / "core").glob("*.py")):
        zf.write(p, f"medaugment_app/core/{p.name}")
    for p in sorted((APP_ROOT / "web").glob("*")):
        if p.is_file():
            zf.write(p, f"medaugment_app/web/{p.name}")
    for p in sorted(BENCH.glob("*.csv")):
        if not p.name.endswith("_extra.csv"):
            zf.write(p, f"medaugment_app/assets/benchmarks/{p.name}")
    if (BENCH / "dataset_stats.json").exists():
        zf.write(BENCH / "dataset_stats.json", "medaugment_app/assets/benchmarks/dataset_stats.json")

    readme = (
        "G3 (ACGAN / ReACGAN v5) — Clean Source Code & Official Results Package (Quyen)\n"
        "==============================================================================\n"
        "1. notebooks/02_acgan_v5_champion_3seed.ipynb : Official G3_v5 unified training + SLERP + 05 eval code\n"
        "2. notebooks/06_fid_and_app_assets_packer.ipynb: Official Inception-v3 FID evaluation script\n"
        "3. results/eval_all_11_datasets_3seed_summary_v5.csv : 11-dataset x 3-seed summary (B0, B1, B2, G3_v1, G3_v5)\n"
        "4. results/eval_group_summary_B0_B1_B2_G3_G4.csv     : Merged 6-condition group table including G4 cDDPM\n"
        "5. results/fid_scores_summary.csv                    : Complete Inception-v3 FID scores\n"
        "6. results/results_all_runs_81runs.csv               : Full 33 official runs + 48 pilot ablation runs\n"
        "7. medaugment_app/                                   : MedAugment Studio web app source code (excludes .pt checkpoints)\n"
        "Note: Checkpoints (.pt) and gallery PNGs are excluded to keep archive lightweight.\n"
    )
    zf.writestr("README.txt", readme)

print(f"\nCreated clean teammate package: {pkg_zip} ({pkg_zip.stat().st_size/1024:.1f} KB)")
