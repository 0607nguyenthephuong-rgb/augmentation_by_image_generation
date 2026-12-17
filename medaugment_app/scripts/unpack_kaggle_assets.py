"""
Download output bundle from Kaggle kernel `quyen2k6/06-fid-and-app-assets-packer`
and unpack cleanly into `f:/Code/IntroDL/medaugment_app/assets/`.

Set the KAGGLE_OUT_DIR environment variable to change the download folder
(default: `medaugment_app/scripts/_kaggle_out/k_out_06_fid_packer`).
"""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

APP_ROOT = Path(r"f:/Code/IntroDL/medaugment_app")
ASSETS_DIR = APP_ROOT / "assets"
DL_DIR = Path(
    os.environ.get(
        "KAGGLE_OUT_DIR",
        Path(__file__).resolve().parent / "_kaggle_out" / "k_out_06_fid_packer",
    )
)
DL_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading Kaggle kernel output...")
res = subprocess.run(
    [sys.executable, "-m", "kaggle", "kernels", "output", "quyen2k6/06c-fid-and-app-assets-packer", "-p", str(DL_DIR)],
    capture_output=True,
    text=True,
)
print(res.stdout)
if res.returncode != 0:
    print("STDERR:", res.stderr)
    sys.exit(res.returncode)

zip_path = DL_DIR / "medaugment_assets_bundle.zip"
if not zip_path.exists():
    print("ERROR: medaugment_assets_bundle.zip not found in", DL_DIR)
    print("Files present:", [p.name for p in DL_DIR.glob("*")])
    sys.exit(1)

print(f"Unpacking {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB) -> {ASSETS_DIR}")
with zipfile.ZipFile(zip_path, "r") as zf:
    zf.extractall(ASSETS_DIR)

# Verify key outputs
fid_csv = ASSETS_DIR / "benchmarks" / "fid_scores.csv"
if fid_csv.exists():
    shutil.copy2(fid_csv, Path(r"f:/Code/IntroDL/fid_scores_summary.csv"))
    print("\n=== FID SCORES ===")
    print(fid_csv.read_text(encoding="utf-8"))

ckpts = sorted((ASSETS_DIR / "checkpoints").rglob("*.pt"))
print(f"\nUnpacked {len(ckpts)} checkpoint files:")
for c in ckpts:
    print(f"  - {c.relative_to(ASSETS_DIR)} ({c.stat().st_size / (1024**2):.1f} MB)")

gal_imgs = list((ASSETS_DIR / "gallery").rglob("*.png"))
print(f"Unpacked {len(gal_imgs)} gallery PNG images.")
