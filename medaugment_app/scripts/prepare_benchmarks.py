"""
Build unified benchmark CSVs inside medaugment_app/assets/benchmarks/
combining B0, B1, B2, G3 (v1), G3_v5 (Champion), and G4_cDDPM (Quang).
"""

import io
import shutil
from pathlib import Path
import pandas as pd

ROOT = Path(r"f:/Code/IntroDL")
OUT = ROOT / "medaugment_app" / "assets" / "benchmarks"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Copy augmentation plan and 81-run ablation history
shutil.copy2(ROOT / "augmentation_plan.csv", OUT / "augmentation_plan.csv")
shutil.copy2(ROOT / "results_all_runs.csv", OUT / "results_all_runs.csv")
shutil.copy2(ROOT / "results_best_champion.csv", OUT / "results_best_champion.csv")

# 2. Merge eval_all_11_datasets_3seed_summary_v5.csv + Quang's G4_cDDPM results
base = pd.read_csv(ROOT / "eval_all_11_datasets_3seed_summary_v5.csv")

g4_raw = """dataset,n_seeds,test_macro_f1_mean,test_macro_f1_std,test_balanced_accuracy_mean,test_balanced_accuracy_std,test_macro_ovr_auroc_mean
bloodmnist,3,0.9805,0.0031,0.9805,0.0027,0.9990
breastmnist,3,0.8426,0.0395,0.8546,0.0382,0.9164
dermamnist,3,0.5115,0.0202,0.5168,0.0130,0.9209
octmnist,3,0.5986,0.0181,0.6613,0.0211,0.9634
organamnist,3,0.9405,0.0061,0.9415,0.0047,0.9977
organcmnist,3,0.9082,0.0039,0.9085,0.0037,0.9938
organsmnist,3,0.7517,0.0054,0.7510,0.0046,0.9793
pathmnist,3,0.8723,0.0056,0.8768,0.0060,0.9873
pneumoniamnist,3,0.8785,0.0306,0.8603,0.0337,0.9753
retinamnist,3,0.3307,0.0202,0.3596,0.0056,0.7416
tissuemnist,3,0.5026,0.0036,0.5017,0.0036,0.8967"""

g4 = pd.read_csv(io.StringIO(g4_raw))
g4["condition"] = "G4_cDDPM"
for col in base.columns:
    if col not in g4.columns:
        g4[col] = float("nan")
g4 = g4[base.columns]

merged = pd.concat([base, g4], ignore_index=True)
cond_order = {"B0": 0, "B1": 1, "B2": 2, "G3": 3, "G3_v5": 4, "G4_cDDPM": 5}
merged["_ord"] = merged["condition"].map(cond_order).fillna(99)
merged = merged.sort_values(["dataset", "_ord"]).drop(columns=["_ord"]).reset_index(drop=True)
merged.to_csv(OUT / "eval_group_summary.csv", index=False, encoding="utf-8-sig")
print(f"Wrote {len(merged)} rows to {OUT / 'eval_group_summary.csv'}")
print("Conditions:", merged["condition"].unique().tolist())
