"""
Asset & plug-in auto-discovery loader for MedAugment Studio.
Automatically detects any teammate synthetic galleries or classifier checkpoints
dropped into assets/ without requiring code edits.
"""

import io
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

from core.metadata import MODEL_REGISTRY, CLASSIFIER_REGISTRY, DATASET_METADATA

APP_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = APP_ROOT / "assets"
BENCH_DIR = ASSETS_DIR / "benchmarks"
GALLERY_DIR = ASSETS_DIR / "gallery"
CKPT_DIR = ASSETS_DIR / "checkpoints"


def load_augmentation_plan() -> pd.DataFrame:
    path = BENCH_DIR / "augmentation_plan.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_group_benchmark() -> pd.DataFrame:
    path = BENCH_DIR / "eval_group_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_all_runs_ablation() -> pd.DataFrame:
    path = BENCH_DIR / "results_all_runs.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def load_fid_scores() -> Tuple[pd.DataFrame, pd.DataFrame]:
    agg_path = BENCH_DIR / "fid_scores.csv"
    cls_path = BENCH_DIR / "fid_per_class.csv"
    df_agg = pd.read_csv(agg_path) if agg_path.exists() else pd.DataFrame()
    df_cls = pd.read_csv(cls_path) if cls_path.exists() else pd.DataFrame()
    return df_agg, df_cls


def load_dataset_stats() -> Dict:
    path = BENCH_DIR / "dataset_stats.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def get_available_syn_models(dataset_flag: str) -> List[str]:
    """Auto-discover synthetic model IDs available via gallery PNGs or live checkpoint."""
    found = set()
    syn_root = GALLERY_DIR / dataset_flag / "syn"
    if syn_root.exists():
        for d in syn_root.iterdir():
            if d.is_dir() and any(d.rglob("*.png")):
                found.add(d.name)
    if (CKPT_DIR / dataset_flag / "generator_g3_v5.pt").exists():
        found.add("g3_v5")

    preferred_order = list(MODEL_REGISTRY.keys())
    ordered = [m for m in preferred_order if m in found]
    extras = sorted(m for m in found if m not in preferred_order)
    return ordered + extras


def get_available_classifiers(dataset_flag: str) -> List[str]:
    """Auto-discover ResNet-18 classifier checkpoints clf_<COND>.pt for a dataset."""
    cdir = CKPT_DIR / dataset_flag
    if not cdir.exists():
        return []
    found = []
    for p in sorted(cdir.glob("clf_*.pt")):
        cond = p.stem[len("clf_"):]
        found.append(cond)
    preferred = ["B0", "B1", "B2", "G1", "G2", "G3", "G3_v5", "G4_cDDPM", "E12", "E14"]
    ordered = [c for c in preferred if c in found]
    extras = sorted(c for c in found if c not in preferred)
    return ordered + extras


def has_live_generator(dataset_flag: str, model_id: str = "g3_v5") -> bool:
    return (CKPT_DIR / dataset_flag / f"generator_{model_id}.pt").exists()


def list_real_gallery_images(dataset_flag: str, class_id: int) -> List[Path]:
    cdir = GALLERY_DIR / dataset_flag / "real" / f"class_{class_id}"
    if not cdir.exists():
        return []
    return sorted(cdir.glob("*.png"))


def list_syn_gallery_images(dataset_flag: str, model_id: str, class_id: int) -> List[Path]:
    cdir = GALLERY_DIR / dataset_flag / "syn" / model_id / f"class_{class_id}"
    if not cdir.exists():
        return []
    return sorted(cdir.glob("*.png"))


def load_nn_audit(dataset_flag: str, model_id: str, class_id: int) -> List[Dict]:
    """Return Nearest Real Neighbor privacy/non-memorization audit entries for a class."""
    audit_path = GALLERY_DIR / dataset_flag / "syn" / model_id / "nn_audit.json"
    if not audit_path.exists():
        return []
    entries = json.loads(audit_path.read_text(encoding="utf-8"))
    base = audit_path.parent
    out = []
    for row in entries:
        if int(row.get("class_id", -1)) == int(class_id):
            syn_p = base / row["syn_file"]
            nn_p = base / row["nn_real_file"]
            if syn_p.exists() and nn_p.exists():
                out.append({
                    "syn_path": syn_p,
                    "nn_real_path": nn_p,
                    "nn_l2_distance": float(row["nn_l2_distance"]),
                })
    return out


def load_curated_test_manifest(dataset_flag: str) -> Tuple[pd.DataFrame, Path]:
    tdir = GALLERY_DIR / dataset_flag / "test_samples"
    mpath = tdir / "test_manifest.csv"
    if not mpath.exists():
        return pd.DataFrame(), tdir
    return pd.read_csv(mpath), tdir


def get_model_display(model_id: str) -> Dict:
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id]
    return {
        "display_name": f"{model_id} (Plug-in Model)",
        "short_name": model_id,
        "benchmark_condition": model_id,
        "owner": "Team Plug-in",
        "family": "Generative Model",
        "supports_live_gen": False,
        "color": "#0EA5E9",
        "description": "Auto-discovered teammate generative model plug-in.",
    }


def get_clf_display(cond: str) -> Dict:
    if cond in CLASSIFIER_REGISTRY:
        return CLASSIFIER_REGISTRY[cond]
    return {
        "display_name": f"{cond} — ResNet-18 Plug-in Classifier",
        "short_name": cond,
        "color": "#0284C7",
        "description": f"Auto-discovered ResNet-18 classifier checkpoint ({cond}).",
    }


def build_export_zip(
    dataset_flag: str,
    class_id: int,
    model_id: str,
    real_paths: List[Path],
    syn_images: List[Tuple[str, Image.Image]],
    include_real: bool = True,
) -> bytes:
    """Create an in-memory ZIP archive with PNGs + standard manifest CSV for download."""
    buf = io.BytesIO()
    rows = []
    cls_name = DATASET_METADATA[dataset_flag]["classes"][class_id]["name"]
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if include_real:
            for idx, p in enumerate(real_paths):
                arc = f"real/class_{class_id}/real_{idx:03d}.png"
                zf.write(p, arc)
                rows.append({"filepath": arc, "label": class_id, "class_name": cls_name, "source": "real", "model": "real_train"})
        for idx, (fname, img) in enumerate(syn_images):
            arc = f"synthetic/{model_id}/class_{class_id}/{fname}"
            ibuf = io.BytesIO()
            img.save(ibuf, format="PNG")
            zf.writestr(arc, ibuf.getvalue())
            rows.append({"filepath": arc, "label": class_id, "class_name": cls_name, "source": "synthetic", "model": model_id})

        df_man = pd.DataFrame(rows)
        zf.writestr("export_manifest.csv", df_man.to_csv(index=False))
        readme = (
            f"MedAugment Studio Export\n"
            f"Dataset : {dataset_flag}\n"
            f"Class   : {class_id} ({cls_name})\n"
            f"Model   : {model_id}\n"
            f"Real    : {len(real_paths) if include_real else 0}\n"
            f"Synth   : {len(syn_images)}\n"
            f"Note    : All synthetic images are 64x64 uint8 PNGs generated from train-only models.\n"
        )
        zf.writestr("README.txt", readme)
    return buf.getvalue()
