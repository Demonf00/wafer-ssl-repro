# Interactive research workflow (Jupyter)

This repo uses notebooks **for exploration** and ordinary Python modules **for reproducible training**. It is normal for research projects to use both. Run JupyterLab **from the repository root**, so every path in the main notebook resolves consistently.

## One-time setup on Windows (RTX 5070 Ti 16 GB)

Use Python 3.11. For 5070 Ti training, install a compatible CUDA-enabled PyTorch wheel; for machines without an NVIDIA GPU, use a CPU PyTorch wheel. **Every model supports `--cpu`** (see [five-model compute guide](MODELS.md)).

```powershell
uv python install 3.11
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[notebook,download,dev]"
jupyter lab
```

Choose the `.venv` Python interpreter in VS Code. For CPU-only or other CUDA setups, install the corresponding PyTorch build from https://pytorch.org/get-started/locally/ before installing the project extras.

## Files and roles

| File | Use it for | What it changes |
|---|---|---|
| [main.ipynb](../main.ipynb) | Main experiment lab | Params, dataset preview, train one model, inspect result |
| [01_dataset_eda.ipynb](../notebooks/01_dataset_eda.ipynb) | Dataset EDA | Class imbalance, wafer images, lot overlap, controlled priors |
| [02_compare_runs.ipynb](../notebooks/02_compare_runs.ipynb) | Final comparative analysis | Read histories/metrics, plot and aggregate seeds |
| [scripts/train.py](../scripts/train.py) | The actual training entry point | CLI reproducibility |
| [scripts/run_matrix.py](../scripts/run_matrix.py) | Repeatable experiment sweep | Multiple methods, priors, seeds; defaults to dry run |
| [src/wafer_ssl/reporting.py](../src/wafer_ssl/reporting.py) | Shared plotting code | Python figures also usable outside notebooks |

## First experiment

1. Download the Kaggle WM-811K archive using `python scripts/download_dataset.py`, and prepare with `python scripts/prepare_wm811k.py --input data/raw/LSWMD.pkl --out data/processed`.
2. Open `main.ipynb` from JupyterLab started in the repo root.
3. In **Experiment settings**, keep `DATA_SEED=42` fixed when changing `SEED`, and set `METHOD="supervised"`, `BACKBONE="resnet18"`, `LABEL_FRACTION=0.10`, `RUN_NAME="supervised-resnet18-seed42"`.
4. Check the selected device. `CPU_ONLY=True` in the main notebook forces CPU even if CUDA is available. Run the EDA cells. No full 2.1GB pickle reload is needed; `.npy` arrays are memory mapped.
5. Set `RUN_TRAINING=True` in the explicit training cell. Training executes via `scripts/train.py` and writes `runs/<RUN_NAME>/`.
6. The remaining notebook cells read `history.json`, `protocol.json`, `test_metrics.json`; inspect loss, val macro-F1, confusion matrix, class F1.
7. Repeat with `METHOD="fixmatch"`, `METHOD="dualhead"`, `METHOD="simclr-pretrain"` → `"simclr-finetune"`, and `METHOD="dinov2"` (the **five model families**). Always change `RUN_NAME`. For controlled FixMatch/dual-head prior experiments, set `UNLABELED_SOURCE="controlled"` and change `PRIOR_MODE` between matched/uniform/reversed.

## Self-supervised workflow

1. Set `METHOD="simclr-pretrain"`, `UNLABELED_SOURCE="real"`, `U_SIZE=50000`; choose a unique pretrain RUN_NAME. It saves `best.pt` but produces **no classification test metrics**.
2. Set `METHOD="simclr-finetune"`, `INIT_BACKBONE="runs/<pretrain-name>/best.pt"`, `RUN_NAME` to a new value; use the same labeled fraction and seed when making a controlled comparison.
3. SimCLR learns representations without pseudo-label targets; do not describe it as a FixMatch or Dual-Head reproduction.

## Automated experiment grids

Preview before using expensive GPU time:

```powershell
python scripts/run_matrix.py --only supervised_10pct,fixmatch_matched,fixmatch_uniform --seeds 42 123 456 --amp
```

Actually start after reviewing arguments:

```powershell
python scripts/run_matrix.py --only supervised_10pct,fixmatch_matched --seeds 42 123 456 --amp --execute
```

A single run can be **more demanding** than it seems, especially when it includes separate labeled and unlabeled batches. For GPU out-of-memory reduce both `--batch-size` and `--unlabeled-batch-size`. Use `--epochs 1 --steps-per-epoch 1` on synthetic data first.

## Reproducibility checklist

- Decide once on split type, preprocessing and seed; save `metadata.json` locally.
- Use the **same labeled training budget** for supervised and SSL comparisons; don't inadvertently compare full-label supervised to 10%-label SSL.
- Record model backbone and training compute. The Dual-Head prototype can use ResNet-10, so comparisons with ResNet-18 must explain the architecture confound.
- Do not use test results for hyperparameter tuning or cherry-pick seeds. Use validation macro-F1 for model selection, and test metrics for final reporting.
- For controlled priors, labels from *training-only hidden-label samples* define the sampling pool but are never passed to the SSL trainer. Monitor `unique_samples` and per-class replacement in `protocol.json`: duplications are a confound for uniform/reversed U.
- The unknown label distribution of naturally unlabeled WM-811K cannot be manipulated by true class without extra labels.
- `dualhead` is **not a faithful replication** of the original DHCNN paper yet; document architecture and loss discrepancies before making reproduction claims.
- Do not commit `runs/`, `reports/`, raw dataset, pickle files or model checkpoints to GitHub. The repository code can be shared, but the original data must be sourced through Kaggle.


## Safety and data-prior diagnostics

- CLI and Notebook runs refuse to write into a **nonempty** output directory. Use a fresh `RUN_NAME` for every experiment; a failed/incomplete run is not automatically resumed.
- Multi-seed experiments vary the **training seed** while keeping `--data-seed 42` fixed. Earlier runs created before this change may have different labeled subsets despite the same labeled fraction.
- Inspect `controlled_prior.duplicate_fraction` in `protocol.json`. When changing U priors, uniform/reversed sampling may reuse extremely rare wafer maps; these comparisons need a duplication-control ablation.
- With default **stratified** data preparation, naturally unlabeled examples are not excluded by lot. With `--split lot`, all U from held-out evaluation lots are filtered. The protocol reports the number excluded.

## Fifth model: DINOv2-Small pretrained Transformer

The fifth model is available via `METHOD="dinov2"` in `main.ipynb` and `--method dinov2` in the training CLI. It is **not** a replacement for Dual-Head or a model trained on the WM-811K unlabeled pool. `timm` is installed by `-e ".[notebook,download,dev]"` or `pip install -r requirements.txt`. It works on CPU using `CPU_ONLY=True`, but forward passes of a 224x224 ViT are significantly slower than the small CNNs.


In `main.ipynb`, set `METHOD="dinov2"`, `VIT_FINETUNE=False`, `BATCH_SIZE=16`, `LABEL_FRACTION=0.10`, `SEED=42`, and `DATA_SEED=42`. Select a unique `RUN_NAME` such as `dinov2-linear-seed42`. The `BACKBONE` setting is ignored for DINOv2, and the experiment protocol records `dinov2_vits14` as the actual backbone. The public weights download on first initialization. This setup trains only a new 9-class linear head; it uses **external self-supervised pretraining**, not WM-811K's unlabeled pool. Optional `VIT_FINETUNE=True` unfreezes the ViT (start batch 4 and LR ~1e-5). See [TRANSFORMER.md](TRANSFORMER.md) for comparison limitations.

## CPU-only experiment workflow

No CUDA GPU is required to inspect WM-811K samples, plot results, run the local `pytest` suite, or verify one-step model training. Select `CPU_ONLY=True` in `main.ipynb`; set `EPOCHS=1`, `STEPS_PER_EPOCH=1` and `BATCH_SIZE=2–4`. For DINOv2's frozen probe, first initialization still downloads public pretrained weights. For SimCLR, use an unlabeled batch of at least 2. To perform meaningful repeated experiments on full WM-811K, use a GPU; see [MODELS.md](MODELS.md) for per-model recommended batches and setup.
