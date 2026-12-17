# MedAugment Studio — Synthetic Medical Data Augmentation & Diagnostics

An interactive **Starlette + Uvicorn** web application built for **MedMNIST+ (64×64)** that unites multi-model synthetic minority-class data augmentation (**ReACGAN v5**, **ACGAN**, **cDDPM**, **Flow Matching**) with downstream rare-pathology classification (**ResNet-18 + Grad-CAM**), **FID Score** analysis, and **Non-Memorization Privacy Auditing**.

## Quick Start (Local)

```bash
cd f:/Code/IntroDL/medaugment_app
pip install -r requirements.txt
python web_server.py
```

Open `http://localhost:8000/` in your browser.

## Plug-In Architecture for Teammates (Zero Code Changes)

- **Add Synthetic Image Gallery (`G4 cDDPM`, `G1 / Flow Matching`, `G2 cDCGAN`):**
  Place 64×64 uint8 PNGs in:
  ```text
  assets/gallery/<dataset>/syn/<model_id>/class_<k>/*.png
  ```
  Example: `assets/gallery/dermamnist/syn/g4_cddpm/class_3/00000.png`
- **Add Live ResNet-18 Classifier Checkpoint:**
  Place a PyTorch checkpoint (`clf_<COND>.pt` containing `model_state_dict`, `n_channels`, `n_classes`, `mean`, `std`, `test_macro_f1`) in:
  ```text
  assets/checkpoints/<dataset>/clf_<COND>.pt
  ```
- **Add Benchmark Metrics:**
  Append rows to `assets/benchmarks/eval_group_summary.csv` and `assets/benchmarks/fid_scores.csv`.

## Running in Production / ASGI

- Point any ASGI process manager (`uvicorn web_server:app --host 0.0.0.0 --port 8000`) to `medaugment_app/`.
