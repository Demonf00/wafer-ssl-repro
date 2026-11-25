# Wafer Catcher · Wafer SSL Reproducibility

**CS7643 Group Project | WM-811K | 5 model families: supervised CNN, semi-/self-supervised CNN, pretrained Transformer**

> **Status: experimental starter repository, not a published-paper reproduction.** The code is prepared for training but the real WM-811K results have **not** been run or verified here. The dual-head implementation is a **prototype** pending a paper-level methodological audit, not a 1:1 reconstruction of the original Dual-Head CNN.

## Research question

How much can unlabeled wafer data improve classification of rare defects under severe class imbalance, and how sensitive are semi-supervised methods to mismatches in labeled/unlabeled class distributions?


## Testable hypothesis

**H1 (benefit under matched priors):** At the same labeled budget, semi-supervised methods will improve minority-class macro-F1 over a supervised ResNet baseline when labeled and unlabeled class priors are matched.

**H2 (sensitivity to prior shift):** The gain from FixMatch-style pseudo-labeling will decrease as the unlabeled class prior moves away from the labeled prior.

**H3 (imbalance-aware robustness):** An imbalance-aware method may retain a larger share of its matched-prior macro-F1 than standard FixMatch. **The current two-head prototype is not a published DHCNN reproduction**, so this hypothesis cannot be claimed as verified for the paper until the method is faithfully reproduced.

Test these using a fixed labeled budget and data seed, the same held-out split, several model seeds, controlled class-prior scenarios and per-class F1 / rare-class recall. Negative or mixed results are valid findings. Monitor sample duplication: a high duplicate fraction confounds any claimed prior-shift effect.


## Start here: Jupyter research workflow

**Open [main.ipynb](main.ipynb) to configure and run experiments interactively (including the fifth DINOv2 Transformer baseline).** Notebook cells show dataset samples, class imbalance, GPU information, training curves, per-class F1, confusion matrices and a summary of completed runs. Edit **Section 1: Experiment settings** to choose a method and hyperparameters. The notebook launches the **same training CLI** as the scripts; models are **not duplicated** inside notebooks.

Install CUDA-compatible PyTorch first (Windows / RTX 5070 Ti instructions below). Then:

```powershell
uv pip install -e ".[notebook,download,dev]"
python -m jupyter lab
```

Open Jupyter from the **repository root**, open `main.ipynb`, set `USE_DEMO_DATA` only for synthetic smoke tests, and set `RUN_TRAINING=True` to explicitly start model training. Dataset files must already be prepared with the commands below. All checkpoints, metrics and figures remain local and gitignored.

Additional notebooks: [dataset analysis](notebooks/01_dataset_eda.ipynb) and [cross-experiment comparison](notebooks/02_compare_runs.ipynb). See [notebook guide](docs/NOTEBOOKS.md).

For a **repeatable grid of experiments and seeds** (dry-run by default; `--data-seed 42` keeps labeled/unlabeled samples identical across `--seeds`):

```powershell
python scripts/run_matrix.py --only supervised_10pct,fixmatch_matched --seeds 42 123 456 --amp
# Add --execute only when the commands and available GPU time look right.
```

> Data splits, labeled fractions, priors, seed values and backbone differences matter. Do not tune on test metrics, and do not call the two-head prototype an exact DHCNN reproduction.

## What's included

| Method | Command | Status |
|---|---|---|
| Supervised ResNet-18 | `--method supervised` | Runnable baseline |
| FixMatch-style pseudo-label + consistency | `--method fixmatch` | Runnable baseline (wafer-specific augmentation; not original author's exact pipeline) |
| Shared ResNet-10/18 dual-head classifier | `--method dualhead --backbone resnet10` | **Research prototype; not paper-faithful DHCNN** |
| SimCLR-style self-supervised encoder | `--method simclr-pretrain` | Runnable baseline |
| SimCLR supervised fine-tuning | `--method simclr-finetune --init-backbone ...` | Runnable baseline |
| **Pretrained DINOv2-Small (ViT-S/14)** | `--method dinov2` | **Fifth model**: frozen encoder + 9-class linear head; optional fine-tuning |
| Labeled/unlabeled prior mismatch | `--prior-mode matched/uniform/reversed` | Controlled synthetic splits of real labeled data |
| Naturally unlabeled WM-811K | `--unlabeled-source real` | Supports sample/all of real unlabeled maps |
| WM-811K loading, metrics, saved protocol | `scripts/prepare_wm811k.py`, output JSON | Included |
| Interactive Jupyter experiments & plots | `main.ipynb`, `notebooks/` | Included |
| Experiment matrix / multiple seeds | `scripts/run_matrix.py` | Dry-run by default |

## Fix: Windows `Failed to canonicalize script path` (uv/PowerShell)

If PowerShell prints `Failed to canonicalize script path` for `pip` or `kaggle`, the issue is an executable wrapper, not the WM-811K pickle. Do **not** invoke `pip.exe` or `kaggle.exe`. From the repo root, with `.venv` already created:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e ".[notebook,download,dev]"
.\.venv\Scripts\python.exe -c "import kaggle, wafer_ssl; print('Python imports OK')"
.\.venv\Scripts\python.exe scripts/download_dataset.py
Test-Path data\raw\LSWMD.pkl  # Must print True before preparing
.\.venv\Scripts\python.exe scripts/prepare_wm811k.py
.\.venv\Scripts\python.exe -m jupyter lab
```

If the Kaggle API reports an **authentication** problem instead, configure your API credentials using the [Kaggle settings/API instructions](https://www.kaggle.com/settings) or manually download the dataset. If the file is absent, don't proceed to preprocessing. See [docs/DATASET.md](docs/DATASET.md).

## Setup (Windows, RTX 5070 Ti 16 GB)

Requires Python 3.11, sufficient RAM/disk for a 2.1 GB pickle and multi-GB processed arrays, and a modern NVIDIA driver.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first (for example, on Windows use `winget install --id=astral-sh.uv -e`), then run these commands from the repository root in PowerShell:

```powershell
uv python install 3.11
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
# CUDA 12.8 build; use a PyTorch-supported alternative for CPU or other CUDA setups.
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[notebook,download,dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The editable install includes the project, Jupyter, Kaggle download support, and test dependencies. If CUDA is unavailable, choose the appropriate PyTorch build at https://pytorch.org/get-started/locally/ before installing the project extras. Do **not** pin an older CUDA 11/PyTorch 1.x environment for RTX 5070 Ti.

### 1. Smoke test WITHOUT real data

```powershell
python scripts\make_demo_data.py
python scripts\train.py --data-dir data\demo --method supervised --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output runs\demo-supervised
python -m pytest -q
```

`data/demo` is **synthetic toy data** for testing the pipeline only. Never use its metrics in the final project.

### 2. Download the actual dataset (WM-811K)

Dataset: **https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map** (Kaggle lists CC0, originally Wu, Jang & Chen, 2015).

Configure Kaggle API credentials (for example, via a user-scoped token or `%USERPROFILE%\\.kaggle\\kaggle.json`) or manually download `LSWMD.pkl` into `data/raw/`. **Do not put credentials in the repo.** The download script now invokes the Kaggle **Python API** directly; it does not shell out to the `kaggle.exe` launcher.

```powershell
python scripts/download_dataset.py
# Full preparation needs several GB free and significant host RAM.
python scripts/prepare_wm811k.py --input data/raw/LSWMD.pkl --out data/processed --image-size 64 --split stratified
python scripts/check_dataset.py --data-dir data/processed
```

The dataset **is not checked into Git**: `LSWMD.pkl` is approximately 2.1 GB, and GitHub has single-file limits. Each teammate should download it from the source using the script. `.gitignore` also excludes processed data, model weights, and private Kaggle tokens. This is intentional; raw data plus reproducible retrieval steps are the dataset delivery mechanism.

For faster first trials, add `--max-unlabeled 50000` during preprocessing. **Record this choice**, because these results are not directly comparable to full-pool experiments.

### 3. Train the original four model paths

**A. Supervised ResNet-18, 10% labeled data**

```powershell
python scripts/train.py --method supervised --label-fraction 0.1 --output runs/supervised-seed42 --amp
```

**B. FixMatch-style SSL, controlled matched prior**

```powershell
python scripts/train.py --method fixmatch --label-fraction 0.1 --unlabeled-source controlled --prior-mode matched --u-size 4096 --output runs/fixmatch-matched --amp
```

**C. Dual-head prototype (ResNet-10)**

```powershell
python scripts/train.py --method dualhead --backbone resnet10 --label-fraction 0.1 --unlabeled-source controlled --prior-mode matched --output runs/dualhead-prototype --amp
```

**D. SimCLR unlabeled pretraining then supervised fine-tuning**

```powershell
python scripts/train.py --method simclr-pretrain --unlabeled-source real --u-size 50000 --label-fraction 0.1 --output runs/simclr-pretrain --amp
python scripts/train.py --method simclr-finetune --init-backbone runs/simclr-pretrain/best.pt --label-fraction 0.1 --output runs/simclr-finetune --amp
```

For the **full** naturally unlabeled pool, use `--unlabeled-source real --u-size 0` after preparing the full dataset. This runs more work but does not require all images to fit in GPU VRAM at once.

### 3A. Fifth model: pretrained Transformer (DINOv2-Small)

Existing public checkpoint: **[timm/vit_small_patch14_dinov2.lvd142m](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m)**. This is a **self-supervised pretrained ViT-S/14**, not a transformer trained on the WM-811K unlabeled pool. It is a *transfer-learning comparison* suggested by the course TA; report external pretraining separately from the four existing methods.

The notebook installation extras now include `timm`. If using only the CLI, install the optional dependency with `uv pip install -e ".[transformer]"`.

Start with a **frozen backbone / linear probe** on the *same 10% labeled subset* as ResNet-18:

```powershell
python scripts/train.py --method dinov2 --label-fraction 0.1 --data-seed 42 --seed 42 --batch-size 16 --epochs 30 --output runs/dinov2-linear-seed42 --amp
```

The first run downloads the public pretrained weights into the local timm/Hugging Face cache. It converts the 64×64 discrete wafer maps to a fixed RGB palette, upsamples to 224×224 **with nearest-neighbor**, and normalizes inputs. No unlabeled loader is created for this method. The `--backbone` setting used by CNN methods is ignored for `dinov2` (the recorded backbone is `dinov2_vits14`).

**Optional full fine-tune** (not necessary for the fifth-model comparison; more expensive):

```powershell
python scripts/train.py --method dinov2 --vit-finetune --label-fraction 0.1 --data-seed 42 --seed 42 --batch-size 4 --lr 0.00001 --output runs/dinov2-finetune-seed42 --amp
```

For an RTX 5070 Ti 16GB, use batch 8–16 for the frozen linear probe and start with 4 for full fine-tuning. The default 30–epoch / 200 steps-per-epoch schedule is only a starting point, not a validated benchmark. Compare macro-F1 and rare-class recall, but **do not infer that ViT is superior to CNN purely by comparing a large externally pretrained model with randomly initialized ResNet**. A fair separate architecture comparison would control pretraining.

See [the Transformer protocol](docs/TRANSFORMER.md).

### 4. Test the proposed extension: unlabeled class-prior shift

```powershell
python scripts/train.py --method fixmatch --prior-mode matched --output runs/fixmatch-matched --amp
python scripts/train.py --method fixmatch --prior-mode uniform --output runs/fixmatch-uniform --amp
python scripts/train.py --method fixmatch --prior-mode reversed --output runs/fixmatch-reversed --amp
```

Controlled U is sampled from **training-only labeled maps whose labels are hidden from training**. In scarce classes, targeting uniform/reversed priors can require replacement; `protocol.json` records the realized prior and number of unique samples. **Duplicate exposure can confound differences across priors**. Use that diagnostic and consider a smaller fixed U / restricted-class experiment before interpreting results as purely prior shift.

The real 638K unlabeled maps have unknown class priors and cannot be directly constructed into a known balanced or reversed pool.

### 5. Outputs and evaluation

Each run saves (runs are **never overwritten**; choose a new output directory for each experiment):

- `protocol.json`: separate training/data seeds, prepared split mode, method, labeled fraction, unlabeled sampling strategy, exact duplicate counts / fraction, and real-U lot exclusions
- `best.pt`: model checkpoint chosen using **validation macro-F1** (or contrastive loss for SimCLR)
- `history.json`: per-epoch metrics
- `test_metrics.json`: test macro-F1, balanced accuracy, accuracy, per-class precision/recall/F1, confusion matrix

Run multiple seeds and report **macro-F1**, minority-class recall, and variation, not accuracy alone. The default is a stratified wafer-level split for a stable baseline; try `--split lot` as a separate generalization stress test, and ensure all classes are represented in evaluation splits.

## What remains before claiming an actual paper reproduction

1. Retrieve the complete paper and audit the Dual-Head CNN architecture, head objectives, pseudo-label selection/retraining, splits, preprocessing, and training schedule.
2. Match the exact paper conditions and compare against the authors' reported metrics.
3. Add at least 3 seeds, fair data budgets, matching backbone comparisons or clearly label architecture confounds.
4. Distinguish class-prior shift, duplicated controlled-U samples and potential open-set examples in real U.
5. Avoid tuning on the test split; retain data provenance and negative results.

See [docs/REPRODUCTION.md](docs/REPRODUCTION.md), [docs/DATASET.md](docs/DATASET.md), and [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Key papers / code

- Wu, Jang & Chen (2015), *Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets*.
- *Semi-supervised imbalanced classification of wafer bin map defects using a Dual-Head CNN* — https://doi.org/10.1016/j.eswa.2023.122301 ; original repository `M-Siyamalan/SSL-DHCNN` appears unavailable.
- FixMatch — https://arxiv.org/abs/2001.07685; reference: https://github.com/google-research/fixmatch
- SimCLR — https://arxiv.org/abs/2002.05709
- USB/SemiLearn for optional comparison — https://github.com/microsoft/Semi-supervised-learning
- ACR — https://github.com/gank0078/acr ; SimPro — https://github.com/LeapLabTHU/SimPro

## Collaboration / licenses

Code in this repository is MIT-licensed. External repositories and the WM-811K dataset have their own licenses; **no third-party implementation is copied/vendorized here**. Cite external work accurately. The raw dataset is downloaded directly from its original public source.

## Data integrity and reproducibility notes

The default data sampling seed is fixed at `--data-seed 42`, independent of training `--seed`, so multiple runs with different model seeds retain the **same labeled/unlabeled examples**. Earlier experiments may differ; compare their `protocol.json` carefully.

Under `--split stratified`, real unlabeled examples are *not* filtered by production lot (wafer-level evaluation does not guarantee lot-disjoint generalization). Under `--split lot`, U examples overlapping evaluation lots are excluded. `protocol.json` records any removals. Under uniform/reversed controlled U priors, rare class examples can be duplicated. Always inspect `duplicate_fraction` before interpreting class-prior effects.
