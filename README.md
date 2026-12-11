# Wafer Catcher · Wafer SSL Reproducibility

**CS7643 Group Project | WM-811K | 4 final-report model families: supervised CNN and semi-/self-supervised CNN (optional transformer experiments retained)**

> **Status: research experiment and reporting pipeline.** As of December 11, 2026, all nine required four-model experiment groups (27 training stages) have three-seed results. The supplemental ResNet-10 supervised control has three seeds. Protocol differences remain; this is a descriptive comparison. Dual-Head remains a **prototype**, not an exact published-paper reproduction.

## Final report — how to run (start here)

**Workflow: pull main → train your own model at 10% and 100% → results saved automatically → generate figures → share a ZIP → combine everyone's results.**

[Shared plan](https://docs.google.com/document/d/1pQV-6PankNfZD_F62Kz17fIRBhVA_bXlD2IDrPzF9Sg/edit?tab=t.0).

### Step 1 — Everyone: update and check the dataset

Run from the repository root in your existing Python environment.

```bash
git switch main
git pull --ff-only origin main
python -m pip install -e ".[notebook,dev]"
python scripts/check_dataset.py --data-dir data/processed
```

Use the same prepared WM-811K data and split as the team. See [dataset setup](docs/DATASET.md) if needed. Keep your working PyTorch installation.

### Step 2 — Train ONLY your assigned model

Run the two commands under your name, one at a time. **Run only your assigned model.** Each command runs seeds 42, 123 and 456 sequentially. Results are saved automatically.

#### A — Bao: ResNet-18

```bash
# 10% labeled
python scripts/run_report_experiments.py --profile core --only supervised_10pct --execute

# 100% labeled
python scripts/run_report_experiments.py --profile full --only supervised_100pct --execute
```

#### B — Susan: FixMatch

```bash
# 10% labeled
python scripts/run_report_experiments.py --profile core --only fixmatch_10pct --execute

# 100% labeled
python scripts/run_report_experiments.py --profile full --only fixmatch_100pct --execute
```

#### C — Gao: Dual-Head

```bash
# 10% labeled
python scripts/run_report_experiments.py --profile core --only dualhead_10pct --execute

# 100% labeled
python scripts/run_report_experiments.py --profile full --only dualhead_100pct --execute
```

#### D — Fred: SimCLR

```bash
# 10% labeled
python scripts/run_report_experiments.py --profile core --only simclr_10pct --execute

# 100% labeled
python scripts/run_report_experiments.py --profile full --only simclr_100pct --execute
```

#### Optional — DINOv2 (outside final-report scope)

```bash
# 10% labeled
python scripts/run_report_experiments.py --profile core --only dinov2_10pct --execute

# 100% labeled
python scripts/run_report_experiments.py --profile full --only dinov2_100pct --execute
```

SimCLR automatically runs and reuses matching pretraining checkpoints. Defaults: 30 epochs, 200 steps per epoch, data seed 42; GPU AMP enabled. Add `--cpu` for CPU-only training, `--data-dir /path/to/processed` for a custom dataset path, or `--seeds 42` if assigned only one seed.

**100% labeled means all labeled TRAIN examples are available, not validation/test data.** The default keeps the 200-step budget; if the team agrees to visit every labeled example each epoch, add `--full-pass` to the 100% commands only (much more compute). Do not mix schedules or change batch sizes without coordinating. At 100%, FixMatch/Dual-Head use real unlabeled data, not the controlled hidden-label pool used at 10%. SimCLR pretrains on 50,000 real unlabeled examples.

### Step 3 — Scope: 10% and 100% labeled

The final team report requires 10% and 100% labeled runs, three seeds each, plus SimCLR pretraining. For FixMatch and Dual-Head, either matched controlled U or real U is accepted at 10%. At 100%, real U is the usual setup. The report records actual U protocols and keeps different variants separate; comparisons are descriptive. Uniform and reversed are archived optional research extensions; **do not run or submit them for this report**.

### Step 4 — Results are saved automatically

There is no manual save step. Example folder structure (FixMatch):

```text
runs/report/
  fixmatch_10pct-seed42/
    protocol.json
    history.json
    test_metrics.json
    command.json
    best.pt
  fixmatch_10pct-seed123/
  fixmatch_10pct-seed456/
  fixmatch_100pct-seed42/
  fixmatch_100pct-seed123/
  fixmatch_100pct-seed456/
```

Check that all assigned seeds completed. SimCLR pretraining has no test_metrics.json. Identical completed runner commands are skipped when rerun; move interrupted run folders aside before retrying (no checkpoint resume).

### Step 5 — Everyone: generate your figures

After training, run:

```bash
python scripts/report_figures.py --runs runs/report --output reports/my_model
```

This reads all runs in that folder, so keep only your own assigned runs there or pass your specific run directories after `--runs`. No GPU or retraining is needed for JSON-based figures.

Your output folder `reports/my_model/` contains training curves, normalized confusion matrices, per-class precision/recall/F1, seed averages and standard deviations, raw CSVs and additional plots when data are available. Figures are 300 DPI PNG + PDF.

To regenerate figures from an existing result ZIP (without training):

```bash
python scripts/report_figures.py --runs results_bundle.zip --output reports/existing_results
```

Choose a new output folder each time you regenerate a report.

### Step 6 — Everyone: share your results

ZIP your completed run folders from `runs/report/` (preserve the folder names). Share the ZIP in the group chat/shared drive, not Git. Include `protocol.json`, `history.json`, `test_metrics.json` where applicable, and `command.json` for new runner outputs. Keep `best.pt` separately if too large; Supervised and SimCLR pretraining checkpoints are needed for t-SNE. Also share your generated figures if useful.

| Member | Results to share |
|---|---|
| Bao | ResNet-18 10% + 100% |
| Susan | FixMatch 10% + 100% |
| Gao | Dual-Head 10% + 100% |
| Fred | SimCLR pretraining + 10% + 100% |


Use the filenames `model_A.zip`, `model_B.zip`, `model_C.zip`, `model_D.zip` if possible. Include all three seeds for each assigned condition.

### Step 7 — Report owner only: one-command report refresh

Keep all team result ZIPs in `team_results/` (original filenames are fine; nested ZIPs and exported report CSVs are supported). From the repository root:

```bash
python scripts/generate_team_report.py
```

Open **`reports/team_report/Team_Report.pdf`** for cross-model comparisons and all individual model sections. Standalone reports and PNG/PDF figures for A–D are under **`reports/team_report/models/model_A/`** through `model_D/`. The report requires 9 model/budget groups (27 training stages) and excludes uniform/reversed and DINOv2. The extra supervised ResNet-10 control is analyzed separately from Bao's ResNet-18 baseline. A complete three-seed real-U or matched-U variant satisfies the 10% SSL group without a duplicate missing row. The generated snapshot folder printed by the command contains individual PNG/PDF figures, CSVs, and protocol warnings. Missing data stays missing; earlier console logs and Model D's supplied historical aggregate are identified separately from original runs.

Google Drive exports with nested folders and Windows separators are supported. A ZIP containing only PNGs is included as supplied illustrations, not as verified seed metrics. If a ZIP seems unrecognized, run:

```bash
python scripts/generate_team_report.py --audit-only
```

Check the printed archive/run counts and warnings, or `reports/team_report/archive_audit.csv` and `warnings.txt` after full generation. Each numerical run needs the original protocol.json, history.json and test_metrics.json in the same seed folder (pretraining has no test metrics).

Gao's December 10 Dual-Head 100% JSON archive is backed up under `paper/data/evidence/core/`; the December 11 ResNet-10 control is in `paper/data/evidence/supplemental/`. The report generator reads both automatically (local same-name archives take precedence). No checkpoints are committed. See `paper/` for the updated LaTeX report and figures.

When anyone sends additional results, place the ZIP in `team_results/` and run the **same command again**. It rebuilds the report, preserves previous snapshots, and never retrains models or overwrites input files. Prefer original run ZIPs; overlapping raw/exported cohorts are not counted twice. Different protocol variants stay separate.

Fig. 10 runs automatically when the prepared dataset and both seed-42 checkpoints (supervised 10% and SimCLR pretraining, each with protocol.json) are available in the archives. Otherwise it reports what is missing. To skip checkpoint inference:

```bash
python scripts/generate_team_report.py --skip-representation
```

For an interactive entry point, open [team_report.ipynb](team_report.ipynb) and Run All. It calls the same script.

The original `scripts/report_figures.py` remains available for individual raw-run plots.

### Final checklist

- [ ] Run your assigned model: 10% and 100%, three seeds each.
- [ ] FixMatch/Dual-Head: 10% and 100%, with the actual U protocol recorded.
- [ ] Generate your own figures and check results.
- [ ] Send your result ZIP and retain checkpoints.
- [ ] Report owner: combine all ZIPs and generate final figures/tables.

**Reporting:** use macro-F1, precision, recall and balanced accuracy, with mean ± sample SD over seeds; accuracy is secondary. Dual-Head is a prototype; DINOv2 uses external pretraining. See [FINAL_REPORT.md](docs/FINAL_REPORT.md) for original-paper metrics, optional experiments, output file details and caveats. [Report-generation CI](https://github.com/Demonf00/wafer-ssl-repro/actions/runs/47225659841) passed; full real-data training and checkpoint analysis still require local verification.

---

## Research question

How much can unlabeled wafer data improve classification of rare defects under severe class imbalance, under the observed unlabeled-data protocols?


## Testable hypothesis

**Original H1 (benefit under matched priors; not directly tested when protocols differ):** At the same labeled budget, semi-supervised methods will improve minority-class macro-F1 over a supervised ResNet baseline when labeled and unlabeled class priors are matched.

**Optional future extension H2 (sensitivity to prior shift; not required in final report):** The gain from FixMatch-style pseudo-labeling will decrease as the unlabeled class prior moves away from the labeled prior.

**Optional future extension H3 (imbalance-aware robustness; not required in final report):** An imbalance-aware method may retain a larger share of its matched-prior macro-F1 than standard FixMatch. **The current two-head prototype is not a published DHCNN reproduction**, so this hypothesis cannot be claimed as verified for the paper until the method is faithfully reproduced.

Test these using a fixed labeled budget and data seed, the same held-out split, several model seeds, controlled class-prior scenarios and per-class F1 / rare-class recall. Negative or mixed results are valid findings. Monitor sample duplication: a high duplicate fraction confounds any claimed prior-shift effect.


## Start here: Jupyter research workflow

**Open [main.ipynb](main.ipynb) to configure and run experiments interactively (including the fifth DINOv2 Transformer baseline).** Notebook cells show dataset samples, class imbalance, GPU information, training curves, per-class F1, confusion matrices and a summary of completed runs. Edit **Section 1: Experiment settings** to choose a method and hyperparameters. The notebook launches the **same training CLI** as the scripts; models are **not duplicated** inside notebooks.

Install CPU- or CUDA-compatible PyTorch first for your machine (Windows / RTX 5070 Ti instructions below). Then:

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

## Models, data and compute requirements

**There are five model families, not six**: SimCLR has a self-supervised pretraining stage and a supervised fine-tuning stage. All five support CPU-only execution via `--cpu`, but CPU is recommended for **smoke tests**, not full WM-811K runs with many seeds.

| Model family | CLI method(s) | Needs labeled WM-811K | Needs unlabeled WM-811K | GPU required? |
|---|---|---|---|---|
| **1. ResNet-18** (supervised CNN) | `supervised` | Yes | No | No; recommended for full training |
| **2. FixMatch-style** (semi-supervised CNN) | `fixmatch` | Yes | Yes | No; strongly recommended |
| **3. Dual-Head CNN prototype** (imbalance-aware SSL) | `dualhead --backbone resnet10` | Yes | Yes | No; recommended |
| **4. SimCLR** (self-supervised CNN) | `simclr-pretrain` → `simclr-finetune` | Fine-tuning | Pretraining | No; strongly recommended |
| **5. DINOv2-Small ViT** (pretrained Transformer) | `dinov2` | Yes | No | No; recommended, including linear probing |

**Read [the full model and hardware guide](docs/MODELS.md)** for per-model CPU/GPU settings, recommended batches, dependencies, and runnable PowerShell smoke-test commands. For DINOv2-specific details, see [TRANSFORMER.md](docs/TRANSFORMER.md).

DINOv2 **does not use the WM-811K unlabeled pool**. It loads a public pretrained ViT-S/14 checkpoint (external image pretraining) via `timm`, and trains a nine-class linear head by default. The `dualhead` method is an **experimental prototype, not a 1:1 reproduction** of the 2024 paper. These distinctions must be stated when comparing final results.

### CPU-only vs RTX 5070 Ti

- **CPU-only:** All five models work on CPU; run with `--cpu` to force it even when CUDA is installed. Do not add `--amp` for CPU. The tiny synthetic smoke-test commands in [MODELS.md](docs/MODELS.md) validate code without requiring a GPU.
- **RTX 5070 Ti 16GB:** Suitable for all five baseline configurations. Start with ResNet batch 32, FixMatch and Dual-Head labeled batch 16–32 / unlabeled batch 32–64, SimCLR unlabeled batch 32–64, and DINOv2 frozen linear-probe batch 8–16. For optional full DINOv2 fine-tuning start around batch 2–4 and LR 1e-5. These are initial settings, not measured memory guarantees.
- **Host memory / disk:** The original WM-811K pickle needs substantial **system RAM** (often more than 8GB) for preprocessing, regardless of GPU; have multiple GB of free disk space.
- **Dependencies:** `pip install -r requirements.txt` or `uv pip install -e ".[notebook,download,dev]"` now includes **`timm`**, JupyterLab, Kaggle, and optional local tests. Install the appropriate CPU or CUDA PyTorch wheel first. You do not need Kaggle at training time after the dataset is prepared.

### One model CPU smoke test

After `python scripts/make_demo_data.py`, for example:

```powershell
python scripts/train.py --method supervised --data-dir data/demo --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output runs/cpu-smoke-resnet
```

Use **separate output directories** for each run (the project prevents overwriting experiment results). For the other four complete smoke-test commands and environment installation, see [MODELS.md](docs/MODELS.md).



## Team workflow: CPU-only teammates + one GPU training machine

**Recommended division of work:** Not every group member needs an NVIDIA GPU. Teammates with CPU-only laptops can implement and review models, inspect WM-811K splits and class imbalance, write tests, run small synthetic-data smoke tests, analyze saved `history.json` / `test_metrics.json`, prepare plots, and contribute to the report. The team member with the **RTX 5070 Ti (16GB VRAM)** can run full WM-811K experiments and multiple training seeds across **all five model families**, then share result summaries and figures. A 16GB GPU is a reasonable target for the listed starting batch sizes, **not a guarantee of zero OOM or no CUDA compatibility issues**.

**CPU support is real:** The training CLI selects CPU automatically if CUDA is unavailable. Any teammate can explicitly add `--cpu` to a command or set `CPU_ONLY=True` in `main.ipynb`. For a small proof-of-execution, `--epochs 1 --steps-per-epoch 1 --batch-size 2` is sufficient for the CNNs and for DINOv2's frozen linear probe. For FixMatch/Dual-Head or SimCLR pretraining, also set `--unlabeled-batch-size 4` and use enough unlabeled examples for one batch. Small CPU runs demonstrate only that the implementation executes; **they are not meaningful WM-811K accuracy/throughput benchmarks**.

### Team setup and verification checklist (PowerShell)

Each teammate should install an appropriate **CPU-only or CUDA-capable PyTorch build** for their machine, then use the same editable project dependencies:

```powershell
git pull --ff-only
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# Confirm Python imports; False is expected on CPU-only machines.
python -c "import torch, timm; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"

# GitHub CI checks report generation; run the full suite locally.
python -m pytest -q

# Synthetic data only: checks the code without downloading WM-811K.
python scripts/make_demo_data.py

# CPU smoke test for supervised ResNet (pick a unique output directory).
python scripts/train.py --method supervised --data-dir data/demo --label-fraction 0.1 --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output runs/team-cpu-resnet-smoke
```

**Test all five methods before committing to long GPU runs:** [MODELS.md](docs/MODELS.md#cpu-only-smoke-checks-no-real-dataset-required) includes working command templates for ResNet, FixMatch, Dual-Head, SimCLR pretraining and downstream fine-tuning, and DINOv2. SimCLR counts as one family even though it requires *two* commands. Use a **different output folder** for each attempt: existing runs cannot be overwritten or automatically resumed. DINOv2 requires `timm` and its public pretrained weights (downloaded on first use); CPU-only teammates may need internet access and enough RAM for the checkpoint.

### Notebook defaults for a quick CPU smoke test

Run `python scripts/make_demo_data.py`, open `main.ipynb`, and set:

```python
USE_DEMO_DATA = True
CPU_ONLY = True
EPOCHS = 1
STEPS_PER_EPOCH = 1
BATCH_SIZE = 2
UNLABELED_BATCH_SIZE = 4
AMP = False
RUN_NAME = "cpu-smoke-unique-name"  # Change this every time you run.
# Select one of: supervised, fixmatch, dualhead, simclr-pretrain,
# simclr-finetune (needs INIT_BACKBONE), or dinov2.
METHOD = "supervised"
```

For a real run, change `USE_DEMO_DATA=False`, confirm `data/processed/` exists, turn on `RUN_TRAINING=True` in the training cell, use a unique `RUN_NAME`, and choose appropriate epochs/batches. The **GPU owner** can leave `CPU_ONLY=False` and use `AMP=True` when CUDA is supported. For SimCLR, **pretrain first**, then set `INIT_BACKBONE` to the pretraining run's `best.pt` before fine-tuning. For DINOv2, start with `VIT_FINETUNE=False` (frozen ViT) and lower batch sizes; optional full ViT fine-tuning needs more memory and a lower learning rate.

**Keep the research protocol shared:** every team member should use identical preprocessed split definitions and `DATA_SEED=42` for model comparisons; vary `SEED` to measure training variability. Don't tune on the test set. Share experiment settings, protocol JSON files, metrics and figures, **not Git-tracked raw wafer data or private Kaggle tokens**.

### What is and isn't verified

The repo includes unit tests and synthetic-data smoke-test entry points, and code paths for all five models on CPU and CUDA. However, **the current five-model configuration has not been proven end-to-end on every teammate's machine or on the RTX 5070 Ti with the full WM-811K dataset**. In particular, loading DINOv2 pretrained weights, Windows / PyTorch / CUDA compatibility, memory usage at chosen batch sizes, and faithful reproduction of the 2024 Dual-Head method remain separate verification tasks. Run the local tests and one-step smoke checks first; only then increase the experiment budget.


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
if (-not (Test-Path .\.venv\Scripts\python.exe)) { uv venv --python 3.11 }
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
$run = "runs/demo-supervised-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
python scripts\train.py --data-dir data\demo --method supervised --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output $run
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

**Windows / pandas compatibility:** If loading `LSWMD.pkl` fails with `No module named 'pandas.indexes'`, update your existing environment with `uv pip install --python .\.venv\Scripts\python.exe "pandas==2.2.3"`. The project requires `pandas>=2.2.3,<3` because pandas 3.x removed the legacy index mappings. If `scripts/check_dataset.py` is missing, synchronize `main` with `git pull --ff-only` from the repo root. Run the dataset audit only after preparation succeeds. See [DATASET.md](docs/DATASET.md) for details.

The dataset **is not checked into Git**: `LSWMD.pkl` is approximately 2.1 GB, and GitHub has single-file limits. Each teammate should download it from the source using the script. `.gitignore` also excludes processed data, model weights, and private Kaggle tokens. This is intentional; raw data plus reproducible retrieval steps are the dataset delivery mechanism.

For faster first trials, add `--max-unlabeled 50000` during preprocessing. **Record this choice**, because these results are not directly comparable to full-pool experiments.

### 3. Original four model families (SimCLR has two stages)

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

### 3E. Fifth model: pretrained Transformer (DINOv2-Small)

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

For an RTX 5070 Ti 16GB, use batch 8–16 for the frozen linear probe and start with 2–4 for full fine-tuning; CPU is supported but usually slower. The default 30–epoch / 200 steps-per-epoch schedule is only a starting point, not a validated benchmark. Compare macro-F1 and rare-class recall, but **do not infer that ViT is superior to CNN purely by comparing a large externally pretrained model with randomly initialized ResNet**. A fair separate architecture comparison would control pretraining.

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


