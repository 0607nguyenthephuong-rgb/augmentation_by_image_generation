# MedMNIST+ 64×64 in VS Code

Set `DATASET` in [main.py](main.py) and run the file. The program detects the channel count, classes and training IDs, builds a per-class augmentation plan and chooses the output directory. By default, it runs E0, B1, B2, E9, E12, E14, CGAN, ACGAN, CDCGAN and CDDPM on one dataset with seed 42. The project originated in `MedMNIST64_11Datasets_6Methods.ipynb` and runs independently.

**Upgrading from an earlier version?** Run `python -m pip install -r requirements.txt` again in your existing environment. Use `python main.py --smoke --with-assets` to check all ten methods, FID and asset packaging. Section 7 explains the team's shared protocol.

## 1. One-time setup

Extract the ZIP. In VS Code, choose **File → Open Folder** and select the **MedMNIST64** directory containing `main.py`. Install the Python and Python Debugger extensions. We recommend 64-bit Python 3.11 or 3.12.

On Windows, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux or macOS, run these commands in a terminal.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

In VS Code, press **Ctrl+Shift+P**, choose **Python: Select Interpreter**, select the `.venv` environment and open a new terminal. For an NVIDIA GPU, follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to install compatible versions of torch and torchvision in the same environment. Verify the installation with this command.

```bash
python -c "import torch, torchvision; print(torch.__version__, torch.cuda.is_available())"
```

The program uses CUDA when available and falls back to the CPU. Running all ten methods on the CPU can take a long time. Set `--device cuda` to stop immediately if CUDA is unavailable.

## 2. Choose a dataset

Change one line in [main.py](main.py). For example, to run RetinaMNIST, set the following value.

```python
DATASET = "RetinaMNIST"
```

Press **F5** with **01 · Run main.py** selected for full training. For a first run, try **02 · Quick smoke test**. Profile **03** previews the plan using only metadata. Profile **04** runs E0, B1 and B2.

You can also use the terminal. The `--dataset` argument overrides the setting in `main.py`.

| Task | Command |
|---|---|
| Preview per-class counts before downloading data | `python main.py --phase plan` |
| Run a quick end-to-end check | `python main.py --smoke` |
| Run the full experiment on the configured dataset | `python main.py` |
| Override the dataset for one run | `python main.py --dataset BloodMNIST` |
| Run the three baselines | `python main.py --methods E0 B1 B2` |
| Run B1 and B2 under the notebook 05 protocol | `python main.py --protocol group05 --methods B1 B2 --test` |
| Run cGAN only | `python main.py --methods CGAN` |
| Run E14 with three seeds | `python main.py --methods E14 --seeds 42 43 44` |
| Preview plans for all 11 datasets | `python main.py --dataset all --phase plan` |
| List command-line options | `python main.py --help` |

Dataset names are case-insensitive. The value `all` processes the 11 datasets sequentially. The table shows the default plan for each of the seven generators. For each class, B2 uses the sum of the generated and random oversampling (ROS) counts as its oversampling quota. E0 and B1 use the original real training set.

| Dataset | Channels | Classes | Real training images | Generated | ROS | Total after augmentation |
|---|---:|---:|---:|---:|---:|---:|
| BloodMNIST | 3 | 8 | 6000 | 932 | 0 | 6932 |
| BreastMNIST | 1 | 2 | 546 | 73 | 0 | 619 |
| DermaMNIST | 3 | 7 | 7007 | 345 | 89 | 7441 |
| OrganAMNIST | 1 | 11 | 6000 | 1468 | 0 | 7468 |
| OrganCMNIST | 1 | 11 | 6000 | 1992 | 0 | 7992 |
| OrganSMNIST | 1 | 11 | 6000 | 1616 | 0 | 7616 |
| PathMNIST | 3 | 9 | 6000 | 1260 | 0 | 7260 |
| PneumoniaMNIST | 1 | 2 | 4708 | 607 | 0 | 5315 |
| OCTMNIST | 1 | 4 | 6000 | 409 | 0 | 6409 |
| RetinaMNIST | 3 | 5 | 1080 | 264 | 33 | 1377 |
| TissueMNIST | 1 | 8 | 6000 | 840 | 0 | 6840 |

The project supports 11 single-label datasets and uses softmax and cross-entropy for one label per image. ChestMNIST uses multiple labels per image and falls outside this scope.

## 3. Data

- **Automatic download.** The program downloads only the selected 64×64 file from the [team's Kaggle dataset](https://www.kaggle.com/datasets/quyen2k6/medmnist-plus-64-shared). If the download fails or the MD5 checksum differs, it tries Zenodo. Verified files go in `data/raw_data/`. The project ZIP contains code and metadata. Images and model weights are separate.
- **Local data.** Copy files such as `retinamnist_64.npz` into `data/raw_data/`, or place the team's extracted directory under `data/`. The `artifacts/` directory containing `split_manifest.csv` should sit alongside `raw_data/`. The program checks IDs and labels against the manifest when available. Otherwise, it uses the team's training IDs stored in [datasets.json](medaug/datasets.json).
- **Data on another drive.** Use the command below. To keep the same path when pressing F5, set `data_root` once in [config.py](medaug/config.py).

```powershell
python main.py --dataset OCTMNIST --data-root "D:\medmnist-plus-64-shared" --offline --require-shared
```

`--offline` disables automatic downloads. `--require-shared` requires the team's manifest. Omit that flag if you have only the NPZ file. Use the original 64×64 NPZ containing all three splits. The augmented training exports contain only training data.

## 4. Ten experiments

| Method | ResNet-18 training data | Generator |
|---|---|---|
| E0 | Real images only | None |
| B1 | Real images only, with class-weighted cross-entropy | None |
| B2 | Real images plus random samples drawn with replacement to meet each class quota | None |
| E9 | Real images, generated images and ROS according to the plan | Autoencoder and conditional Flow Matching in a 16×16×16 latent space |
| E12 | Same plan as E9 | U-Net trained with Flow Matching in pixel space |
| E14 | Same plan as E9 | Flow Matching U-Net with adversarial and auxiliary classification losses |
| CGAN | Same plan as E9 | Class-conditional GAN with transposed convolutions, logistic loss and a spectrally normalized projection discriminator |
| ACGAN (G3_v5) | Same plan as E9 | ReACGAN v5, latent inversion and SLERP-SMOTE |
| CDCGAN | Same plan as E9 | cDCGAN with a projection discriminator and an EMA generator |
| CDDPM (G4) | Same plan as E9 | Conditional U-Net for noise prediction and DDPM sampling |

By default, the autoencoder (AE) trains for 4,000 steps, each Flow Matching model for 10,000 steps and each ResNet for 4,000 steps. The AE uses the checkpoint with the lowest validation Macro-L1. Flow Matching, cDCGAN and cDDPM use the final exponential moving average (EMA) weights. cGAN samples from the raw generator with the lowest eligible loss score. ReACGAN uses the raw generator for interpolation. ResNet uses the checkpoint with the highest validation Macro-F1. Normalization statistics and class centers come exclusively from real training images.

**Smoke tests.** The `--smoke` flag limits each class to 12 training images, four validation images and at most two extra samples where the quota is positive. It runs two AE steps, four Flow Matching steps, two steps each for cGAN, ReACGAN, cDCGAN and cDDPM, four DDPM denoising steps and two ResNet steps. Only the first seed runs, and test evaluation is disabled. Use this mode to verify the workflow. Its scores are unsuitable for model comparisons.

### Run cGAN

Use **09 · Run cGAN only** in VS Code or run the following commands from the directory containing `main.py`. The first command checks the pipeline with a small sample. The second trains and evaluates cGAN with the configured dataset.

```bash
python main.py --methods CGAN --smoke
python main.py --methods CGAN
```

The [model](medaug/models/cgan.py) and [training loop](medaug/generators/cgan.py) adapt the cGAN in `06_DermaMNIST_FlowMatching_cGAN_ResNet18.ipynb`. This standalone method uses all selected real training classes across the 11 supported datasets. It draws classes uniformly, samples real images with replacement and generates images according to the selected protocol. Classes marked for ROS still use real images. The generator accepts a 128-dimensional noise vector and a 32-dimensional class embedding. It produces grayscale or RGB images at 64×64. Both real and generated images use the same flip policy as cDCGAN.

- **Training.** Both optimizers use Adam with a learning rate of 0.0002 and betas of 0.5 and 0.999. The default budget is 10,000 updates with batch size 64. If memory is limited, use `--cgan-batch 16`. This method requires no additional packages.
- **Selection.** Starting at step 5,001, each update competes on the score `d_loss**2 + g_loss**2`. The lowest score wins, even between periodic saves. In a tie the earlier step wins. This training heuristic does not measure image quality. Compare downstream validation scores and inspect generated samples. ResNet selection still uses validation Macro-F1.
- **Checkpoints.** In `gen_CGAN_*/`, the program saves `gan_last.pt` every 500 steps and at completion, including the optimizers, EMA, random state and best candidate. After training, `gan_best.pt` holds the selected raw generator for sampling. See `gan_history.csv` and `selection.json` for the selection record. Smoke mode uses two steps, batch size four and a cutoff of zero in a separate directory.
- **Resume.** Rerun the same command after interruption. Use `--phase train_gen` to train only the generator, then `--phase generate` to sample from a completed checkpoint. Keep dataset, protocol, seeds and cGAN settings identical across phases. The Python project uses its own checkpoints and does not import legacy notebook optimizer states.
- **Results.** Check `synthetic_CGAN_*/synthetic_manifest.csv`, `minority_diversity_stats.csv` and the run summary table `CGAN_results.csv`. Add `--with-assets` to the full run to compute FID and include the selected generator as `generator_cgan.pt` in the application bundle.

For a custom 6,000-step run with selection starting at step 4,001, use this command.

```bash
python main.py --dataset DermaMNIST --methods CGAN --cgan-steps 6000 --cgan-best-after 4000
```

### B1 and B2 from notebook 05

Run `python main.py --methods B1 B2` to use the dataset in `main.py` with the default protocol. Both methods work directly with real data without generator checkpoints. Add `E0` or `B0` to compare them with ordinary cross-entropy on real images.

- **B1** keeps the original training set and uses class weights $w_k = N/(K \\max(n_k,1))$. Here $N$ is the number of selected real training images, $K$ is the number of classes and $n_k$ is the real image count for class $k$. See `class_weight` in `pool_by_class.csv` and `class_weights` in the ResNet `config.json`. Smoke tests often have equal class counts, so all weights may be 1.
- **B2** uses ordinary cross-entropy. For each seed, the program initializes `np.random.default_rng(seed)` once and samples real training images with replacement in ascending class order. See the `ros` column in `pool_by_class.csv` and the original image IDs in `ros_manifest.csv`.
- **DermaMNIST** has 7,007 real training images for B1. With `project`, B2 adds 434 draws to match the default 345 generated and 89 oversampled images. With `group05`, B2 adds exactly 814 draws according to the team's quotas. Validation and test sets contain only original real images.
- To follow notebook 05, choose `--protocol group05` for 3,000 training steps and add `--test` to evaluate the best validation Macro-F1 checkpoint on the test set. The default `project` protocol uses 4,000 steps and evaluates validation data only. FID and asset packaging require at least one generator.

### Per-class settings for the project protocol

In [config.py](medaug/config.py), uncomment or add these lines after the two dictionaries are initialized.

```python
CLASS_MODE["dermamnist"] = {0: "generate", 3: "ros", 6: "none"}
ALPHA_BY_CLASS["dermamnist"] = {0: 0.97, 1: 0.99}
```

- `auto` leaves the largest class unchanged, uses ROS for classes with fewer than 100 real images and uses the generator for the remaining classes. Choose `none`, `ros` or `generate` to override individual classes. Generators still train on all real training classes.
- Both `gen_ratio` and `ros_ratio` default to 0.5. The program rounds the number of additions down and caps each class at 800 images. Classes already above 800 retain every real image. PneumoniaMNIST has no cap, following the notebook.
- Run `python main.py --filter-mode audit` to record distances while retaining samples that fail the alpha test. In `strict` mode, images must satisfy $d_k < \\alpha_k \\min_{j \\ne k} d_j$ in E0 feature space. If the attempt limit is reached before the quota is met, the program stops before training the classifier. The default `off` mode skips the alpha test. All three modes discard pixel-identical copies of real training images and images already generated by the same method.
- With filtering enabled, the `all` phase prepares E0 automatically. A separate `generate` run with `audit` or `strict` needs an existing E0 checkpoint.

## 5. Resume and evaluate

After an interruption, rerun the same command. The program matches checkpoints by dataset, seed, configuration and data. You can reuse a generator after changing the image count or filter. To reuse results from another location, point `--resume-root` to a directory containing `full/` or `smoke/`. Use `--output outputs_v2` for an independent run.

| Phase | Action |
|---|---|
| `plan` | Write the complete per-class plan without downloading images |
| `train_ae` | Train the E9 autoencoder only |
| `train_gen` | Train selected generators and prepare the AE if E9 is selected |
| `generate` | Load generator checkpoints, generate images and verify manifests |
| `train_resnet` | Train or reload ResNet using prepared data. E0, B1 and B2 run independently |
| `all` | Train, generate images and evaluate selected methods |
| `fid` | Compute FID from existing images |
| `assets` | Compute FID and package existing results |

Once you finalize the settings, evaluate the test split with the same dataset, seeds, filter and configuration used for training. The default run evaluates validation data only. This command reuses a matching checkpoint or trains ResNet from the prepared data if the checkpoint is missing.

```bash
python main.py --phase train_resnet --test --no-export
```

### Find and interpret results

- Open `outputs/full/<dataset>/current_results.csv` for the latest run. The `report_<id>/` directory contains `comparison.csv`, `summary.csv`, `comparison.png` and pairwise Macro-F1 differences when multiple methods run.
- Under `seed_42/`, the `ae_*`, `gen_*`, `synthetic_*` and `resnet_*` directories contain checkpoints, loss histories, PNGs, generation statistics, confusion matrices, predictions and per-class metrics.
- Training NPZ files in `exports/` identify each sample through `train_source` with values `real`, `ros` or `generated`. Generated images use original ID -1. Use `--no-export` to save disk space.
- `outputs/full/runs_<id>/` contains settings, plans and summary tables. Smoke tests write to `outputs/smoke/`.
- For OCTMNIST, `val_macro_f1_no_train_overlap` excludes validation images that match training images pixel for pixel. RetinaMNIST also reports quadratic weighted kappa (QWK) and grade MAE.

## 6. Source layout

| Location | Responsibility |
|---|---|
| [main.py](main.py), [cli.py](medaug/cli.py) | Dataset selection, command-line options and planning |
| [config.py](medaug/config.py), [context.py](medaug/context.py) | Per-dataset settings and state |
| [pipeline.py](medaug/pipeline.py) | Run coordination by dataset, seed and method |
| [data.py](medaug/data.py), [download.py](medaug/download.py), [planning.py](medaug/planning.py) | Data loading, split verification and quota calculation |
| [models/](medaug/models/), [autoencoder.py](medaug/autoencoder.py) | AE, latent velocity network, U-Net and critic architectures |
| [generators/](medaug/generators/), [generation.py](medaug/generation.py) | Generator training, sampling, PNGs and manifests |
| [filtering.py](medaug/filtering.py), [artifacts.py](medaug/artifacts.py), [pool.py](medaug/pool.py) | Alpha filtering, image verification, ROS and training set assembly |
| [training.py](medaug/training.py), [checkpoints.py](medaug/checkpoints.py) | AE and ResNet optimization, saving and loading weights |
| [classifier.py](medaug/classifier.py), [evaluation.py](medaug/evaluation.py), [reporting.py](medaug/reporting.py) | ResNet-18 training, evaluation and comparison |

## 7. Five integrated notebooks

The [notebooks/](notebooks/) directory contains English-language reference copies. VS Code runs the Python modules directly without Jupyter or a mounted Kaggle directory.

| Notebook | Corresponding Python modules |
|---|---|
| 02 | [ReACGAN architecture](medaug/models/reacgan.py), [training](medaug/generators/acgan.py), [inversion and SLERP](medaug/generators/slerp.py) |
| 03 | [cDCGAN architecture](medaug/models/cdcgan.py), [training and EMA sampling](medaug/generators/cdcgan.py) |
| 04–05 | [Conditional U-Net](medaug/models/ddpm.py), [DDPM](medaug/generators/cddpm.py), [ResNet](medaug/classifier.py), [nearest-neighbor statistics](medaug/quality.py) |
| [05 – Shared evaluation](notebooks/05-evaluate-shared.ipynb) | [B1 weights](medaug/evaluation.py), [B2 sampling](medaug/pool.py), [ResNet training](medaug/classifier.py) |
| 06 | [FID](medaug/fid.py), [asset packaging](medaug/assets.py), [Kaggle output reader](medaug/legacy.py) |

### Choose a protocol before comparing scores

| Setting | `--protocol project` (default) | `--protocol group05` |
|---|---|---|
| Additional images | Per-class settings with optional ROS | The `synthetic_quota` column in the [team plan](medaug/group_plan.csv). Generator runs use no ROS |
| DermaMNIST per generator | 345 generated images and 89 ROS samples | 814 generated images, with 456, 160 and 198 for classes 0, 3 and 6 respectively |
| ResNet-18 | 4,000 steps and dataset-specific augmentation | 3,000 steps, ±15° rotations, notebook 05 flip rules and AMP on CUDA |
| Default output | `outputs/full/` | `outputs/full/group05/` |

Both protocols use the team's training IDs, compare runs with matching seeds and select the ResNet checkpoint with the highest validation Macro-F1. The `group05` plan overrides custom ratios, caps and per-class modes. Keep scores from the two protocols separate. The Python modules share an image loader and seeded random streams, so individual results may differ from the Kaggle notebooks.

To compare four generators with the three baselines across three seeds under protocol 05, run this command.

```bash
python main.py --dataset DermaMNIST --protocol group05 --methods E0 B1 B2 CGAN ACGAN CDCGAN CDDPM --seeds 42 43 44
```

The CLI accepts `G3_v5` for `ACGAN`, `G4` or `DDPM` for `CDDPM`, and `B0` for `E0`. Omit `--methods` to run all ten methods.

**ReACGAN v5** uses hinge loss, D2D-CE, channel-aware DiffAugment, EMA and a ResNet filter trained only on real training data. Settings follow the executable code in notebook 02. Training lasts for the greater of 90 epochs or the number of epochs needed to reach 9,000 steps, subject to a 400-epoch cap. Small datasets may therefore finish below 9,000 steps. The filter trains for 1,500 steps. Each real image in a class selected for generation undergoes 120 inversion steps. After interpolation, selection prioritizes margins above 0.05, then positive margins. If the quota remains unmet, the fallback ranks remaining candidates by margin. Check `nonpositive_fallback` in `selection_*_class*.json` for the number of selected candidates with nonpositive margins. The margin reflects the filter's prediction only.

### Run Quyet's cDCGAN independently

Change `DATASET` in `main.py` or use `--dataset`. The method names `CDCGAN`, `cDCGAN` and `DCGAN` are equivalent.

```bash
python main.py --methods CDCGAN --smoke
python main.py --methods CDCGAN
```

The first command runs a two-step smoke test. The second runs the full workflow from cDCGAN training to ResNet evaluation with default settings. To use notebook 03 quotas and the team's ResNet schedule, run the following command separately.

```bash
python main.py --dataset PathMNIST --protocol group05 --methods E0 CDCGAN --with-assets
```

- The model uses 100-dimensional noise vectors, 32-dimensional class embeddings, spectral normalization, dropout of 0.1 and binary cross-entropy with a real target of 0.9. The mode-seeking term pairs two noise vectors with the same label and has weight 0.25. Sampling uses EMA weights with a maximum decay of 0.999.
- Both optimizers use Adam with a learning rate of 0.0002. The default batch size is 32. If GPU memory is limited, try `--cdcgan-batch 16`. The batch size must be even. Keep it consistent when reusing results.
- Training lasts for the greater of 60 epochs or the number of epochs needed to reach 6,000 steps, capped at 400 epochs. Small datasets may finish below 6,000 steps. The program balances classes when sampling real training images. It disables flips for OrganMNIST and PneumoniaMNIST and allows only horizontal flips for OCTMNIST.
- Starting at epoch 8, the method stops with an error if the absolute difference between the mean D(real) and D(fake) scores stays below 0.02 for five consecutive epochs. This is a warning sign to investigate during training.
- Look in `gen_CDCGAN_*` for `train_history.csv`, `loss_curves.png`, `sample_grids/` and `final_cdcgan.pt`. Rerun the same command after an interruption to continue from the latest checkpoint. After training, use `--phase generate` to reuse the EMA weights.
- The `synthetic_CDCGAN_*` directory contains PNGs, `synthetic_manifest.csv`, `run_summary.json` and `minority_diversity_stats.csv`. The summary directory contains ResNet scores in `CDCGAN_results.csv`. The application bundle stores the local EMA generator in `generator_cdcgan.pt`.
- Python sampling uses random streams keyed by seed and class to resume interrupted generation. Images may differ from those in the original notebook, which uses `1000 + model_seed`. With `--legacy-root`, the program can read images listed in `cdcgan_runs/<dataset>_cdcgan_train_seed42/synthetic_manifest.csv` for FID and the gallery. It does not import legacy training checkpoints from notebook 03.

### cDDPM settings

**cDDPM** trains for 30,000 steps with a batch size of 16, a 1,000-step cosine schedule, EMA decay of 0.9995 and a checkpoint every 2,000 steps. To reduce GPU memory use, the default sampling batch size is 32, down from 250 in the notebook. Set `--ddpm-sample-batch 16` to reduce it further. The sampling batch size affects the image directory, so use the same value for evaluation. Local runs have no Kaggle 11.2-hour session limit. Rerun the same command to resume from a checkpoint. See `PIPELINE_STATUS.csv` for each dataset and `G3_v5_results.csv` and `ALL_G4_EVAL_RESULTS.csv` in the summary directory.

### Compute FID and package application assets

To calculate FID or create an application bundle after the three-seed comparison, keep the same run settings and add the appropriate phase.

```bash
python main.py --dataset DermaMNIST --protocol group05 --methods E0 B1 B2 CGAN ACGAN CDCGAN CDDPM --seeds 42 43 44 --phase fid
python main.py --dataset DermaMNIST --protocol group05 --methods E0 B1 B2 CGAN ACGAN CDCGAN CDDPM --seeds 42 43 44 --phase assets
```

- Add `--with-assets` to the training command to run both tasks after evaluation. VS Code profiles 05–08 cover common workflows.
- FID uses 2,048-dimensional Inception-v3 features from torch-fidelity. It compares generated images with real training images from classes with positive generation quotas. E0, B1, B2 and oversampled real images are excluded. On the first run, allow a weight download or pass `--fid-weights` with the path to `weights-inception-2015-12-05-6726825d.pth`. The program verifies the SHA-256 checksum. Reduce `--fid-batch` if GPU memory is limited.
- Look for `fid_per_run.csv`, `fid_per_class.csv`, `fid_scores.csv` and `dataset_stats.json` in the `runs_<id>/` directory printed at the end of the run. FID is blank for classes with fewer than two samples. Small samples can bias FID substantially. Avoid ranking models by smoke-test scores.
- `medaugment_assets_bundle.zip` contains `benchmarks/`, `gallery/` and `checkpoints/`. The bundle uses seed 42 when available, otherwise the first selected seed. FID aggregates all selected seeds. The gallery includes each sample's nearest real image in the same class by L2 distance and records the match in `nn_audit.json`. This check alone cannot establish privacy.
- The bundle includes available ResNet checkpoints and generator checkpoints for CGAN, G3_v5, CDCGAN and G4. If B0 is missing, add `--train-missing-b0` to train it. By default, packaging skips training. Curated test examples require `--test` and both B0 and G3_v5. These examples favor cases where G3_v5 corrects B0 errors. Use the scores for the entire split to assess overall performance.
- To reuse Kaggle output, add `--legacy-root "D:\KaggleOutputs"` during the `fid` or `assets` phase with `--protocol group05`. Preserve the original run directory structure and PNG files. The reader prioritizes matching local results, then looks for G3_v5, G3_v1, CDCGAN and G4 manifests and B0, B1, B2, G3_v5 and G4 checkpoints. This option supports analysis and packaging. It does not resume training from previous Kaggle optimizer states.

Run the offline tests with `python -m unittest discover -s tests -v`.

---

## 8. Final Results, Web Application & Deliverables

- **Benchmark & FID CSVs ([result/](result/)):**
  - `result/eval_all_11_final_with_G4_v5.csv` & `result/eval_group_summary.csv` — complete 11-dataset × 10-condition (`B0`, `B1`, `B2`, `G1`, `G2`, `G3`, `G3_v5`, `G4`, `E12`, `E14`) test metrics (with clean dataset keys, populated `G2` AUROC and `G4` `test_accuracy`).
  - `result/fid_scores.csv`, `result/fid_per_run.csv`, `result/fid_per_class.csv` — canonical 2,048-d Inception-v3 (`torchmetrics`, `normalize=True`) minority-pool and per-class FID across all 11 datasets for `G2` (seed 42), `G3_v1`, `G3_v5`, and `G4_cDDPM`.
  - `result/ALL_G4_EVAL_RESULTS.csv` — per-seed (`42, 43, 44`) `G4_cDDPM` evaluation runs across all 11 datasets.
- **Additional Notebook ([notebooks/07d-quyet-g2-fid.ipynb](notebooks/07d-quyet-g2-fid.ipynb)):** Canonical Inception-v3 FID & nearest-real-neighbor audit for Quyet's `G2 (cDCGAN)` across all 11 datasets.
- **Interactive Web Application ([medaugment_app/](medaugment_app/)):** Local Starlette + PyTorch web dashboard (`python medaugment_app/web_server.py` → `http://localhost:8000`) providing multi-model Specimen Explorer (`Real`, `G2`, `G3_v1`, `G3_v5`, `G4`), Non-Memorization NN L2 audit, Grad-CAM comparison, 11-dataset Macro-F1 Delta & FID Quality tables/plots, and Empirical Model Selection Matrix. *(Model weights `.pt` are omitted from git/zip; place checkpoints under `medaugment_app/assets/checkpoints/` to enable live CPU generation/Grad-CAM.)*
- **Report & Presentation:** [report/Group9_Report.tex](report/Group9_Report.tex) (academic technical report; archived draft in [report/Academic_Report_Group_9.tex](report/Academic_Report_Group_9.tex)) and [slides/slide_introdl.tex](slides/slide_introdl.tex) (18-slide Beamer deck with `slides/figures/stressor_*.png` visual comparisons; archived deck in [slides/Synthetic_Medical_Data_Augmentation.tex](slides/Synthetic_Medical_Data_Augmentation.tex)).
