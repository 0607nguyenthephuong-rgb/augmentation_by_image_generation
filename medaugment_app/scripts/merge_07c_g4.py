"""
Download & merge quyen2k6/07c-quang-g4-complete-fid (g4_complete_bundle.zip) into
f:/Code/IntroDL/medaugment_app/assets/, rebuild complete 11/11 FID tables for
G3_v1 + G3_v5 + G4_cDDPM, and refresh G3_Quyen_SourceCode_Package.zip.

Set the KAGGLE_OUT_DIR environment variable to change the download folder
(default: `medaugment_app/scripts/_kaggle_out/k_out_07c`).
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
        Path(__file__).resolve().parent / "_kaggle_out" / "k_out_07c",
    )
)
DL_DIR.mkdir(parents=True, exist_ok=True)

res = subprocess.run(
    [sys.executable, "-m", "kaggle", "kernels", "output", "quyen2k6/07c-quang-g4-complete-fid", "-p", str(DL_DIR)],
    capture_output=True, text=True,
)
print(res.stdout)
if res.returncode != 0:
    print("STDERR:", res.stderr)
    sys.exit(res.returncode)

zp = DL_DIR / "g4_complete_bundle.zip"
assert zp.exists(), f"Missing {zp}; files={list(DL_DIR.glob('*'))}"
print(f"Unpacking {zp} ({zp.stat().st_size/(1024**2):.2f} MB) -> {ASSETS}")
with zipfile.ZipFile(zp) as zf:
    zf.extractall(ASSETS)

def merge_csvs(p1: Path, p2: Path, dedup_cols):
    dfs = [pd.read_csv(p) for p in [p1, p2] if p.exists() and p.stat().st_size > 10]
    if not dfs:
        return pd.DataFrame()
    out = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=dedup_cols, keep="last")
    return out.sort_values(dedup_cols).reset_index(drop=True)

df_runs = merge_csvs(BENCH / "fid_per_run.csv", BENCH / "fid_per_run_g4_extra.csv", ["dataset", "condition", "seed"])
df_cls = merge_csvs(BENCH / "fid_per_class.csv", BENCH / "fid_per_class_g4_extra.csv", ["dataset", "condition", "seed", "class_id"])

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

print("\n=== COMPLETE 11/11 FID SUMMARY (G3_v1 + G3_v5 + G4_cDDPM) ===")
print(df_agg.round(2).to_string(index=False))
print("\nFID counts by condition:")
print(df_agg.groupby("condition")["dataset"].count().to_string())
print("\nMean FID by condition:")
print(df_agg.groupby("condition")["fid_minority_pool_mean"].mean().round(2).to_string())

# Also refresh G3_Quyen_SourceCode_Package.zip so it includes the updated 11/11 FID CSVs + web_server/web!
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

print(f"\nRefreshed teammate source zip: {pkg_zip} ({pkg_zip.stat().st_size/1024:.1f} KB)")
