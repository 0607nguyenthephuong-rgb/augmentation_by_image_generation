"""
MedAugment Studio — Local Swiss-Clinical-Editorial Web Application Backend (Starlette + Uvicorn)
Reuses 100% of core/ PyTorch inference, Grad-CAM, gallery loaders, and 11-dataset benchmark data.

Run:
    python web_server.py
Open:
    http://localhost:8000
"""

import base64
import hashlib
import io
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from core.metadata import (
    ALL_DATASETS,
    SPOTLIGHT_DATASETS,
    DATASET_METADATA,
    MODEL_REGISTRY,
    CLASSIFIER_REGISTRY,
)
from core.data_loader import (
    APP_ROOT,
    GALLERY_DIR,
    load_augmentation_plan,
    load_group_benchmark,
    load_fid_scores,
    load_dataset_stats,
    get_available_syn_models,
    get_available_classifiers,
    has_live_generator,
    list_real_gallery_images,
    list_syn_gallery_images,
    load_nn_audit,
    load_curated_test_manifest,
    get_model_display,
    get_clf_display,
    build_export_zip,
)
from core.inference import (
    generate_live_images,
    classify_with_gradcam,
    classify_batch_fast,
)

WEB_DIR = APP_ROOT / "web"

# Preload static benchmark tables once at startup
PLAN_DF = load_augmentation_plan()
BENCH_DF = load_group_benchmark()
FID_AGG_DF, FID_CLS_DF = load_fid_scores()
DS_STATS = load_dataset_stats()


def _clean_json(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _clean_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_json(v) for v in val]
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def _media_url(path: Path) -> str:
    rel = path.resolve().relative_to(GALLERY_DIR.resolve()).as_posix()
    return f"/media/{rel}"


def _select_diverse_nn_pairs(nn_raw: List[Dict], limit: int = 12) -> List[Dict]:
    """Interleave authentic NN audit pairs round-robin by distinct real-neighbor hash
    so adjacent Prev/Next steps maximize visual variety without altering true L2 pairs."""
    if not nn_raw:
        return []
    buckets: Dict[str, List[Dict]] = {}
    order: List[str] = []
    for e in nn_raw:
        try:
            h = hashlib.md5(e["nn_real_path"].read_bytes()).hexdigest()[:12]
        except Exception:
            h = str(e["nn_real_path"])
        if h not in buckets:
            buckets[h] = []
            order.append(h)
        buckets[h].append(e)

    selected: List[Dict] = []
    while len(selected) < limit:
        added_any = False
        for h in order:
            if buckets[h]:
                selected.append(buckets[h].pop(0))
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
    return selected


def _pil_to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_hero_tiles() -> List[Dict]:
    """Select 4 real representative DermaMNIST tiles for the hero 2x2 clinical figure."""
    tiles = []
    specs = [
        ("real", "dermamnist", 0, None, "REAL · C0", "Actinic Keratoses", 1),
        ("syn", "dermamnist", 0, "g3_v5", "SYN · G3_v5", "ReACGAN v5 · C0", 2),
        ("syn", "dermamnist", 0, "g4_cddpm", "SYN · G4", "cDDPM · C0", 0),
        ("real", "dermamnist", 3, None, "REAL · C3", "Dermatofibroma", 0),
    ]
    for kind, ds, cid, mod, tag, sub, idx in specs:
        paths = (
            list_real_gallery_images(ds, cid)
            if kind == "real"
            else list_syn_gallery_images(ds, mod, cid)
        )
        if not paths:
            continue
        p = paths[min(idx, len(paths) - 1)]
        tiles.append({
            "url": _media_url(p),
            "tag": tag,
            "sub": sub,
            "kind": kind,
        })
    return tiles


async def index_page(request: Request) -> Response:
    return FileResponse(WEB_DIR / "index.html")


async def api_bootstrap(request: Request) -> Response:
    datasets_out = []
    for ds in ALL_DATASETS:
        meta = DATASET_METADATA[ds]
        ds_plan = PLAN_DF[PLAN_DF["dataset"] == ds]
        st_row = DS_STATS.get(ds, {})
        n_train = int(ds_plan["real_train_count"].sum()) if len(ds_plan) else int(st_row.get("n_train", 0))
        n_syn = int(ds_plan["synthetic_quota"].sum()) if len(ds_plan) else 0
        n_min = int((ds_plan["synthetic_quota"] > 0).sum()) if len(ds_plan) else 0
        imb = (
            float(ds_plan["real_train_count"].max() / max(1, ds_plan["real_train_count"].min()))
            if len(ds_plan)
            else 1.0
        )
        datasets_out.append({
            "id": ds,
            "title": meta["title"],
            "subtitle": meta["subtitle"],
            "anatomy": meta["anatomy"],
            "modality": meta["modality"],
            "source": meta["source"],
            "n_classes": meta["n_classes"],
            "is_spotlight": ds in SPOTLIGHT_DATASETS,
            "syn_models": get_available_syn_models(ds),
            "clf_models": get_available_classifiers(ds),
            "live_gen": has_live_generator(ds, "g3_v5"),
            "n_train": n_train,
            "n_val": st_row.get("n_val"),
            "n_test": st_row.get("n_test"),
            "n_syn_total": n_syn,
            "n_minority": n_min,
            "imbalance_ratio": round(imb, 1),
            "clinical_overview": meta["clinical_overview"],
            "augmentation_insight": meta["augmentation_insight"],
        })

    # Compute KPI metrics dynamically across all 10 conditions (B0..E14)
    kpis: Dict[str, Any] = {}
    if len(BENCH_DF):
        avg_tbl = (
            BENCH_DF.groupby("condition", as_index=False)
            .agg(
                n_ds=("dataset", "count"),
                macro_f1=("test_macro_f1_mean", "mean"),
                minority_f1=("minority_mean_f1_mean", "mean"),
                auroc=("test_macro_ovr_auroc_mean", "mean"),
            )
            .set_index("condition")
        )
        full_f1 = avg_tbl[avg_tbl["n_ds"] == len(ALL_DATASETS)] if len(avg_tbl) else avg_tbl
        best_f1_cond = str(full_f1["macro_f1"].idxmax())
        best_f1_val = float(full_f1.loc[best_f1_cond, "macro_f1"])
        b0_f1_val = float(avg_tbl.loc["B0", "macro_f1"]) if "B0" in avg_tbl.index else 0.0
        g3v5_f1 = float(avg_tbl.loc["G3_v5", "macro_f1"]) if "G3_v5" in avg_tbl.index else 0.0
        g3v1_f1 = float(avg_tbl.loc["G3", "macro_f1"]) if "G3" in avg_tbl.index else 0.0
        e14_f1 = float(avg_tbl.loc["E14", "macro_f1"]) if "E14" in avg_tbl.index else 0.0

        # Peak synthesis gain over strongest real-data control (max of B0, B1, B2)
        piv_f1 = BENCH_DF.pivot(index="dataset", columns="condition", values="test_macro_f1_mean")
        ctrl_cols = [c for c in ["B0", "B1", "B2"] if c in piv_f1.columns]
        syn_cols = [c for c in ["G1", "G2", "G3", "G3_v5", "G4_cDDPM", "E12", "E14"] if c in piv_f1.columns]
        peak_ds, peak_syn, peak_ctrl, peak_gain_ctrl, peak_gain_b0 = "octmnist", "E14", "B2", 4.90, 14.58
        best_gain = -1e9
        for ds_k, row_k in piv_f1.iterrows():
            c_best_k = row_k[ctrl_cols].idxmax()
            s_best_k = row_k[syn_cols].idxmax()
            g_ctrl = (float(row_k[s_best_k]) - float(row_k[c_best_k])) * 100.0
            if g_ctrl > best_gain:
                best_gain = g_ctrl
                peak_ds = str(ds_k)
                peak_syn = str(s_best_k)
                peak_ctrl = str(c_best_k)
                peak_gain_ctrl = g_ctrl
                peak_gain_b0 = (float(row_k[s_best_k]) - float(row_k["B0"])) * 100.0

        # #1 Avg AUROC across all 11 datasets
        # Exclude E14 if missing any dataset (TissueMNIST), or compute full 11/11 AUROC counts
        auroc_counts = BENCH_DF.dropna(subset=["test_macro_ovr_auroc_mean"]).groupby("condition")["dataset"].count()
        full_auroc_conds = [c for c, cnt in auroc_counts.items() if cnt == len(ALL_DATASETS)]
        best_auroc_cond = str(avg_tbl.loc[full_auroc_conds, "auroc"].idxmax()) if full_auroc_conds else "E12"
        best_auroc_val = float(avg_tbl.loc[best_auroc_cond, "auroc"])
        g4_auroc = float(avg_tbl.loc["G4_cDDPM", "auroc"]) if "G4_cDDPM" in avg_tbl.index else 0.0

        derma_b0 = BENCH_DF[(BENCH_DF["dataset"] == "dermamnist") & (BENCH_DF["condition"] == "B0")]
        derma_g5 = BENCH_DF[(BENCH_DF["dataset"] == "dermamnist") & (BENCH_DF["condition"] == "G3_v5")]
        derma_min_gain = (
            (float(derma_g5["minority_mean_f1_mean"].iloc[0]) - float(derma_b0["minority_mean_f1_mean"].iloc[0])) * 100.0
            if len(derma_b0) and len(derma_g5)
            else 9.33
        )
        kpis["best_f1_cond"] = best_f1_cond
        kpis["best_f1_mean"] = round(best_f1_val, 4)
        kpis["best_f1_vs_b0_pp"] = round((best_f1_val - b0_f1_val) * 100.0, 2)
        kpis["e14_macro_f1"] = round(e14_f1, 4)
        kpis["g3v5_macro_f1"] = round(g3v5_f1, 4)
        kpis["g3v5_vs_v1_pp"] = round((g3v5_f1 - g3v1_f1) * 100.0, 2)
        kpis["peak_gain_ds"] = DATASET_METADATA[peak_ds]["title"] if peak_ds in DATASET_METADATA else peak_ds
        kpis["peak_gain_syn"] = peak_syn
        kpis["peak_gain_ctrl"] = peak_ctrl
        kpis["peak_gain_vs_ctrl_pp"] = round(peak_gain_ctrl, 2)
        kpis["peak_gain_vs_b0_pp"] = round(peak_gain_b0, 2)
        kpis["derma_min_gain_pp"] = round(derma_min_gain, 2)
        kpis["best_auroc_cond"] = best_auroc_cond
        kpis["best_auroc_mean"] = round(best_auroc_val, 4)
        kpis["g4_auroc"] = round(g4_auroc, 4)

    if len(FID_AGG_DF):
        g5_fid = FID_AGG_DF[FID_AGG_DF["condition"] == "G3_v5"]
        g1_fid = FID_AGG_DF[FID_AGG_DF["condition"] == "G3_v1"]
        g2_fid = FID_AGG_DF[FID_AGG_DF["condition"] == "G2"]
        g4_fid = FID_AGG_DF[FID_AGG_DF["condition"] == "G4_cDDPM"]
        kpis["g3v5_fid_mean"] = round(float(g5_fid["fid_minority_pool_mean"].mean()), 1) if len(g5_fid) else None
        kpis["g3v1_fid_mean"] = round(float(g1_fid["fid_minority_pool_mean"].mean()), 1) if len(g1_fid) else None
        kpis["g2_fid_mean"] = round(float(g2_fid["fid_minority_pool_mean"].mean()), 1) if len(g2_fid) else None
        kpis["g3v5_fid_count"] = int(len(g5_fid))
        kpis["g4_fid_mean"] = round(float(g4_fid["fid_minority_pool_mean"].mean()), 1) if len(g4_fid) else None
        kpis["g4_fid_count"] = int(len(g4_fid))

    # Macro-F1 Delta table across all 11 datasets (B0 = 0.00 pp baseline)
    delta_methods = [
        {"id": "B0", "label": "B0"},
        {"id": "B1", "label": "B1"},
        {"id": "B2", "label": "B2"},
        {"id": "G1", "label": "G1"},
        {"id": "G2", "label": "G2"},
        {"id": "G3", "label": "G3_v1"},
        {"id": "G3_v5", "label": "G3_v5"},
        {"id": "G4_cDDPM", "label": "G4"},
        {"id": "E12", "label": "E12"},
        {"id": "E14", "label": "E14"},
    ]
    delta_table_rows = []
    if len(BENCH_DF):
        f1_lookup = {
            (str(r["dataset"]), str(r["condition"])): float(r["test_macro_f1_mean"])
            for _, r in BENCH_DF.iterrows()
        }
        method_deltas_acc: Dict[str, List[float]] = {m["id"]: [] for m in delta_methods}
        method_raw_acc: Dict[str, List[float]] = {m["id"]: [] for m in delta_methods}
        for ds in ALL_DATASETS:
            b0_val = f1_lookup.get((ds, "B0"))
            if b0_val is None:
                continue
            deltas_pp: Dict[str, Optional[float]] = {}
            raw_f1: Dict[str, Optional[float]] = {}
            best_other_val = -1e9
            best_other_keys: List[str] = []
            for m in delta_methods:
                cid = m["id"]
                val = f1_lookup.get((ds, cid))
                raw_f1[cid] = round(val, 4) if val is not None else None
                if val is None:
                    deltas_pp[cid] = None
                elif cid == "B0":
                    deltas_pp[cid] = 0.0
                    method_deltas_acc[cid].append(0.0)
                    method_raw_acc[cid].append(val)
                else:
                    d_pp = round((val - b0_val) * 100.0, 2)
                    deltas_pp[cid] = d_pp
                    method_deltas_acc[cid].append((val - b0_val) * 100.0)
                    method_raw_acc[cid].append(val)
                    if d_pp > best_other_val + 1e-9:
                        best_other_val = d_pp
                        best_other_keys = [cid]
                    elif abs(d_pp - best_other_val) <= 1e-9:
                        best_other_keys.append(cid)
            delta_table_rows.append({
                "dataset": ds,
                "title": DATASET_METADATA[ds]["title"],
                "b0_raw": round(b0_val, 4),
                "deltas": deltas_pp,
                "raw": raw_f1,
                "best_methods": best_other_keys if best_other_val > 0 else ["B0"],
                "is_mean": False,
            })

        if delta_table_rows:
            mean_deltas: Dict[str, Optional[float]] = {}
            mean_raw: Dict[str, Optional[float]] = {}
            mean_b0 = float(np.mean(method_raw_acc["B0"]))
            best_m_val = -1e9
            best_m_keys: List[str] = []
            for m in delta_methods:
                cid = m["id"]
                vals_d = method_deltas_acc[cid]
                vals_r = method_raw_acc[cid]
                mean_raw[cid] = round(float(np.mean(vals_r)), 4) if vals_r else None
                if cid == "B0":
                    mean_deltas[cid] = 0.0
                elif vals_d:
                    md = round(float(np.mean(vals_d)), 2)
                    mean_deltas[cid] = md
                    if md > best_m_val + 1e-9:
                        best_m_val = md
                        best_m_keys = [cid]
                    elif abs(md - best_m_val) <= 1e-9:
                        best_m_keys.append(cid)
                else:
                    mean_deltas[cid] = None
            delta_table_rows.append({
                "dataset": "mean_11",
                "title": "11-DS Mean",
                "b0_raw": round(mean_b0, 4),
                "deltas": mean_deltas,
                "raw": mean_raw,
                "best_methods": best_m_keys if best_m_val > 0 else ["B0"],
                "is_mean": True,
            })

    payload = {
        "datasets": datasets_out,
        "model_registry": MODEL_REGISTRY,
        "classifier_registry": CLASSIFIER_REGISTRY,
        "hero_tiles": _build_hero_tiles(),
        "benchmarks": {
            "kpis": kpis,
            "group_summary": BENCH_DF.to_dict(orient="records") if len(BENCH_DF) else [],
            "fid_scores": FID_AGG_DF.to_dict(orient="records") if len(FID_AGG_DF) else [],
            "delta_methods": delta_methods,
            "delta_table": delta_table_rows,
        },
    }
    return JSONResponse(_clean_json(payload))


async def api_dataset_detail(request: Request) -> Response:
    ds = request.path_params["ds"]
    if ds not in DATASET_METADATA:
        return JSONResponse({"error": f"Unknown dataset: {ds}"}, status_code=404)

    meta = DATASET_METADATA[ds]
    ds_plan = PLAN_DF[PLAN_DF["dataset"] == ds].sort_values("class_id")
    syn_models = get_available_syn_models(ds)
    clf_models = get_available_classifiers(ds)

    classes_out = []
    galleries_real: Dict[str, List[str]] = {}
    galleries_syn: Dict[str, Dict[str, List[str]]] = {m: {} for m in syn_models}
    nn_audit_out: Dict[str, Dict[str, List[Dict]]] = {m: {} for m in syn_models}

    for cid in range(meta["n_classes"]):
        cinfo = meta["classes"][cid]
        prow = ds_plan[ds_plan["class_id"] == cid]
        r_cnt = int(prow["real_train_count"].iloc[0]) if len(prow) else 0
        s_q = int(prow["synthetic_quota"].iloc[0]) if len(prow) else 0
        f_cnt = int(prow["final_train_count"].iloc[0]) if len(prow) else r_cnt

        # Per-class FID lookup across conditions
        cls_fids: Dict[str, float] = {}
        if len(FID_CLS_DF):
            sub_f = FID_CLS_DF[(FID_CLS_DF["dataset"] == ds) & (FID_CLS_DF["class_id"] == cid)]
            for cond_k, grp in sub_f.groupby("condition"):
                cls_fids[str(cond_k)] = round(float(grp["fid_class"].mean()), 1)

        classes_out.append({
            "id": cid,
            "name": cinfo["name"],
            "desc": cinfo["desc"],
            "real_count": r_cnt,
            "syn_quota": s_q,
            "final_count": f_cnt,
            "is_minority": s_q > 0,
            "fids": cls_fids,
        })

        galleries_real[str(cid)] = [_media_url(p) for p in list_real_gallery_images(ds, cid)]
        for m in syn_models:
            galleries_syn[m][str(cid)] = [_media_url(p) for p in list_syn_gallery_images(ds, m, cid)]
            nn_raw = load_nn_audit(ds, m, cid)
            nn_picked = _select_diverse_nn_pairs(nn_raw, limit=12)
            nn_audit_out[m][str(cid)] = [
                {
                    "syn_url": _media_url(e["syn_path"]),
                    "nn_real_url": _media_url(e["nn_real_path"]),
                    "nn_hash": hashlib.md5(e["nn_real_path"].read_bytes()).hexdigest()[:8],
                    "l2": round(float(e["nn_l2_distance"]), 2),
                }
                for e in nn_picked
            ]

    # Curated test samples
    test_df, test_dir = load_curated_test_manifest(ds)
    curated_out = []
    if len(test_df):
        for _, r in test_df.iterrows():
            fp = test_dir / str(r["filename"])
            if not fp.exists():
                continue
            tl = int(r["true_label"])
            curated_out.append({
                "test_index": int(r["test_index"]),
                "filename": str(r["filename"]),
                "url": _media_url(fp),
                "true_label": tl,
                "class_name": meta["classes"][tl]["name"],
                "is_minority": bool(r["is_minority"]),
                "is_g3v5_win": bool(r["is_g3v5_win"]),
                "b0_true_prob": round(float(r["b0_true_prob"]), 3),
                "g3v5_true_prob": round(float(r["g3v5_true_prob"]), 3),
            })

    return JSONResponse(_clean_json({
        "dataset": ds,
        "title": meta["title"],
        "subtitle": meta["subtitle"],
        "modality": meta["modality"],
        "anatomy": meta["anatomy"],
        "source": meta["source"],
        "clinical_overview": meta["clinical_overview"],
        "augmentation_insight": meta["augmentation_insight"],
        "is_spotlight": ds in SPOTLIGHT_DATASETS,
        "live_gen": has_live_generator(ds, "g3_v5"),
        "syn_models": [
            {"id": m, **get_model_display(m)} for m in syn_models
        ],
        "clf_models": [
            {"id": c, **get_clf_display(c)} for c in clf_models
        ],
        "classes": classes_out,
        "galleries_real": galleries_real,
        "galleries_syn": galleries_syn,
        "nn_audit": nn_audit_out,
        "curated_tests": curated_out,
    }))


async def api_generate(request: Request) -> Response:
    body = await request.json()
    ds = str(body.get("dataset", "dermamnist"))
    class_id = int(body.get("class_id", 0))
    n_images = max(4, min(12, int(body.get("n_images", 8))))
    seed = int(body.get("seed", 42))
    trunc = max(0.55, min(1.15, float(body.get("truncation", 0.90))))
    apply_filter = bool(body.get("apply_margin_filter", True))

    if not has_live_generator(ds, "g3_v5"):
        return JSONResponse({"error": f"Live generator not mounted for {ds}."}, status_code=400)

    clfs = get_available_classifiers(ds)
    filt_cond = "G3_v5" if "G3_v5" in clfs else (clfs[0] if clfs else None)

    imgs, stats = generate_live_images(
        ds,
        class_id,
        n_images=n_images,
        seed=seed,
        truncation=trunc,
        apply_margin_filter=apply_filter,
        min_margin=0.05,
        filter_condition=filt_cond,
    )
    out_imgs = []
    margins = stats.get("margins", [])
    for i, im in enumerate(imgs):
        out_imgs.append({
            "uri": _pil_to_data_uri(im),
            "filename": f"live_{ds}_c{class_id}_s{seed}_{i:02d}.png",
            "margin": margins[i] if i < len(margins) else None,
        })
    return JSONResponse(_clean_json({"images": out_imgs, "stats": stats}))


async def api_diagnose(request: Request) -> Response:
    ctype = request.headers.get("content-type", "")
    pil_img: Optional[Image.Image] = None
    true_label: Optional[int] = None
    source_label: str = "Input Scan"

    if "multipart/form-data" in ctype:
        form = await request.form()
        ds = str(form.get("dataset", "dermamnist"))
        model_a = str(form.get("model_a", "B0"))
        model_b = str(form.get("model_b", "G3_v5"))
        alpha = float(form.get("alpha", 0.45))
        up = form.get("file")
        if up is None:
            return JSONResponse({"error": "No uploaded file provided."}, status_code=400)
        raw_bytes = await up.read()
        pil_img = Image.open(io.BytesIO(raw_bytes)).copy()
        source_label = f"Uploaded · {getattr(up, 'filename', 'scan.png')}"
    else:
        body = await request.json()
        ds = str(body.get("dataset", "dermamnist"))
        model_a = str(body.get("model_a", "B0"))
        model_b = str(body.get("model_b", "G3_v5"))
        alpha = float(body.get("alpha", 0.45))
        if body.get("true_label") is not None:
            true_label = int(body["true_label"])
        source_label = str(body.get("source_label", "Sample"))

        if body.get("data_uri"):
            b64 = str(body["data_uri"]).split(",", 1)[-1]
            pil_img = Image.open(io.BytesIO(base64.b64decode(b64))).copy()
        elif body.get("media_url"):
            rel = str(body["media_url"]).lstrip("/")
            if rel.startswith("media/"):
                rel = rel[len("media/"):]
            full_p = (GALLERY_DIR / rel).resolve()
            if not str(full_p).startswith(str(GALLERY_DIR.resolve())) or not full_p.is_file():
                return JSONResponse({"error": "Invalid media path."}, status_code=400)
            pil_img = Image.open(full_p).copy()
        else:
            return JSONResponse({"error": "Provide media_url, data_uri, or file upload."}, status_code=400)

    avail = get_available_classifiers(ds)
    if not avail:
        return JSONResponse({"error": f"No live ResNet-18 checkpoints mounted for {ds}."}, status_code=400)
    if model_a not in avail:
        model_a = avail[0]
    if model_b not in avail:
        model_b = avail[-1]

    res_a = classify_with_gradcam(ds, model_a, pil_img, display_size=256, alpha=alpha)
    res_b = classify_with_gradcam(ds, model_b, pil_img, display_size=256, alpha=alpha)
    meta = DATASET_METADATA[ds]

    def _pack(cond: str, r: Dict) -> Dict:
        pc = int(r["pred_class"])
        return {
            "condition": cond,
            "short_name": get_clf_display(cond)["short_name"],
            "display_name": get_clf_display(cond)["display_name"],
            "pred_class": pc,
            "pred_name": meta["classes"][pc]["name"],
            "confidence": round(float(r["confidence"]) * 100.0, 1),
            "true_prob": round(float(r["probs"][true_label]) * 100.0, 1) if true_label is not None else None,
            "correct": (pc == true_label) if true_label is not None else None,
            "test_macro_f1": round(float(r["meta"]["test_macro_f1"]), 4),
            "probs": [round(float(v) * 100.0, 2) for v in r["probs"].tolist()],
            "overlay_uri": _pil_to_data_uri(r["overlay_pil"]),
        }

    return JSONResponse(_clean_json({
        "dataset": ds,
        "modality": meta["modality"],
        "source_label": source_label,
        "true_label": true_label,
        "true_name": meta["classes"][true_label]["name"] if true_label is not None else None,
        "class_names": [f"C{c} · {meta['classes'][c]['name']}" for c in range(meta["n_classes"])],
        "input_uri": _pil_to_data_uri(res_a["clean_64"]),
        "model_a": _pack(model_a, res_a),
        "model_b": _pack(model_b, res_b),
    }))


async def api_batch(request: Request) -> Response:
    form = await request.form()
    ds = str(form.get("dataset", "dermamnist"))
    cond = str(form.get("condition", "G3_v5"))
    files = form.getlist("files")
    if not files:
        return JSONResponse({"error": "No files uploaded."}, status_code=400)
    avail = get_available_classifiers(ds)
    if not avail:
        return JSONResponse({"error": f"No live checkpoints mounted for {ds}."}, status_code=400)
    if cond not in avail:
        cond = avail[0]

    pils, names = [], []
    for f in files:
        raw = await f.read()
        pils.append(Image.open(io.BytesIO(raw)).copy())
        names.append(getattr(f, "filename", "image.png"))

    preds = classify_batch_fast(ds, cond, pils)
    meta = DATASET_METADATA[ds]
    rows = []
    for nm, r in zip(names, preds):
        pc = int(r["pred_class"])
        rows.append({
            "filename": nm,
            "class_id": pc,
            "pathology": meta["classes"][pc]["name"],
            "confidence_pct": round(float(r["confidence"]) * 100.0, 2),
            "classifier": cond,
        })
    return JSONResponse({"rows": rows})


async def api_export_zip(request: Request) -> Response:
    q = request.query_params
    ds = q.get("dataset", "dermamnist")
    cid = int(q.get("class_id", "0"))
    mod = q.get("model_id", "g3_v5")
    mode = q.get("mode", "combined")
    limit = max(2, min(24, int(q.get("limit", "12"))))

    if ds not in DATASET_METADATA:
        return JSONResponse({"error": "Unknown dataset"}, status_code=404)

    real_paths = list_real_gallery_images(ds, cid)[:limit] if mode == "combined" else []
    syn_paths = list_syn_gallery_images(ds, mod, cid)[:limit]
    syn_pairs = [(p.name, Image.open(p).copy()) for p in syn_paths]

    data = build_export_zip(ds, cid, mod, real_paths, syn_pairs, include_real=(mode == "combined"))
    fname = f"{ds}_c{cid}_{mod}_{mode}.zip"
    return Response(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


routes = [
    Route("/", index_page),
    Route("/api/bootstrap", api_bootstrap),
    Route("/api/dataset/{ds:str}", api_dataset_detail),
    Route("/api/generate", api_generate, methods=["POST"]),
    Route("/api/diagnose", api_diagnose, methods=["POST"]),
    Route("/api/batch", api_batch, methods=["POST"]),
    Route("/api/export_zip", api_export_zip),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
    Mount("/media", StaticFiles(directory=str(GALLERY_DIR)), name="media"),
]

app = Starlette(routes=routes)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
