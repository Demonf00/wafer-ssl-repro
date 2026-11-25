# Fifth baseline: pretrained DINOv2-Small Vision Transformer

## Choice and sources

This project adds **DINOv2-Small (ViT-S/14)** as a single additional
Transformer comparison, alongside the four existing model families:

| Family | Setup | Uses WM-811K U during training? |
|---|---|---|
| Supervised ResNet-18 | Train CNN from scratch on a fixed labeled budget | No |
| FixMatch-style | Train on labeled + pseudo-labeled U | Yes |
| Dual-Head CNN prototype | Two supervised heads + pseudo-labels | Yes |
| SimCLR + supervised fine-tuning | Contrastive pretrain on U, then classifier fine-tune | Yes |
| **DINOv2-Small (ViT-S/14)** | **Externally pretrained Transformer + 9-class head** | **No** |

Public checkpoint: https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m

Official model usage: https://huggingface.co/docs/timm/main/reference/models

DINOv2 is trained self-supervised on external image data. The public weights
were **not** trained on the WM-811K unlabeled pool, and external pretraining
introduces a major comparison difference from our from-scratch ResNet.
The fifth model answers a secondary hypothesis: **can an externally pretrained
general-purpose ViT provide competitive defect classification from limited
labeled wafer maps?** It does not directly test prior mismatch.

We implement the model in `src/wafer_ssl/transformer.py` without copying
external library code. The model uses the `timm` package and downloads public
pretrained weights on the first run. No pretrained weights are committed to Git.

## Preprocessing

WM-811K uses discrete die codes: outside=0, working=1, failed=2. Our existing
CNN data pipeline yields 3-channel one-hot wafer maps at 64x64. The Transformer
adapter maps those three channels to a **fixed RGB palette**, upsamples to
224x224 via **nearest-neighbor** (avoiding intermediate die codes), and applies
the checkpoint's mean/std normalization. This is **not** the original DINOv2
natural-image preprocessing, so it is an adaptation choice to document.

The public timm checkpoint normally uses an input size of 518. We instantiate
it at 224 for single-GPU research; timm adjusts positional embeddings when
loading. For reproduction/reporting, record 64->224 nearest-neighbor resizing,
palette, checkpoint model name, random seed and dataset split.

## Installation

In PowerShell, with **either a compatible CPU-only or CUDA PyTorch build already installed**:

```powershell
git pull --ff-only
uv pip install -e ".[notebook,download,dev]"
# Or add only the Transformer optional dependency:
uv pip install -e ".[transformer]"
```

First model initialization requires an internet connection to download the
weights (from the public upstream hosting service). If the weight download fails,
fix network/auth/cache issues before retrying; no run directory is locked by an
initialization failure.

## Training

Frozen ViT-S/14 linear probe (recommended first experiment):

```powershell
python scripts/train.py --method dinov2 --label-fraction 0.10 --data-seed 42 --seed 42 --batch-size 16 --epochs 30 --output runs/dinov2-linear-seed42 --amp
```

This optimizes only a new nine-class linear classifier, leaving the pretrained
ViT frozen and in eval mode. It saves the same protocol/history/test results
as CNNs and is accessible from `main.ipynb` with `METHOD="dinov2"`.

Optional full encoder fine-tuning (additional ablation, not an extra model
family): unfreeze with `--vit-finetune` and use a smaller learning rate/batch:

```powershell
python scripts/train.py --method dinov2 --vit-finetune --label-fraction 0.10 --data-seed 42 --seed 42 --batch-size 4 --lr 0.00001 --output runs/dinov2-ft-seed42 --amp
```

For the RTX 5070 Ti 16GB, start with batch 8-16 for the frozen baseline and 2-4
for full fine-tuning. If OOM occurs, halve the batch; no runtime guarantee is
claimed. DINOv2 does not use the `--unlabeled-source`, `--prior-mode`, or
`--u-size` arguments.

Preview the experiment matrix without running training:

```powershell
python scripts/run_matrix.py --only dinov2_linear_10pct --seeds 42 123 456 --amp
```

Then add `--execute` after checking command options and available GPU time.

## Research validity

- Keep **data_seed=42** and the exact validation/test split when comparing with
  ResNet, FixMatch, and Dual-Head; vary **seed** to assess training variability.
- Report Macro-F1, balanced accuracy, minority recall and per-class F1.
- Explicitly distinguish pretrained ViT vs randomly initialized supervised CNN
  in captions and discussion. Performance differences can reflect **external
  pretraining**, not just Transformer vs CNN architecture.
- Do **not** count DINOv2 as using WM-811K's 638K unlabeled samples, and do not
  report it as a published wafer-map DINOv2 reproduction.
- The choice of palette/224 resizing needs an ablation or at least a limitation
  statement if it materially affects results.
- Do not tune hyperparameters using the held-out test set.

## CPU-only inference and training

DINOv2-Small **does not require a GPU**. Add `--cpu` to either training command above (for linear probing, try `--batch-size 2 --epochs 1 --steps-per-epoch 1` on synthetic test data). It still requires `timm` and the public pretrained checkpoint to be downloaded/cached, and inference on a CPU can be much slower than ResNet. When a CUDA-enabled PyTorch environment exists, `--cpu` forces CPU without replacing your GPU PyTorch installation. For the complete five-model requirements and CPU smoke tests, see [MODELS.md](MODELS.md).
