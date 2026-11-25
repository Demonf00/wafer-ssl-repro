# Model matrix, dependencies and CPU/GPU guide

**Five model families, six trainable stages.** SimCLR pretraining and fine-tuning
are two stages of **one** self-supervised method, not two independent model
families. The original Dual-Head algorithm is **not** yet faithfully reproduced.

| Family | CLI method | Network / initialization | WM-811K labeled data | WM-811K unlabeled data | External weights | CPU supported? |
|---|---|---|---|---|---|---|
| 1. Supervised | `supervised` | ResNet-18 randomly initialized | Yes | No | No | Yes |
| 2. Semi-supervised | `fixmatch` | ResNet-18, FixMatch-style pseudo-label + consistency | Yes | Yes | No | Yes, slow |
| 3. Imbalance-aware SSL prototype | `dualhead` | ResNet-10 (default suggested) / ResNet-18, two heads | Yes | Yes | No | Yes, slow |
| 4. Self-supervised | `simclr-pretrain` then `simclr-finetune` | Contrastive CNN encoder + classifier | Fine-tune only | Pretrain only | No | Yes, very slow for large U |
| 5. Pretrained Transformer | `dinov2` | DINOv2-Small ViT-S/14 pretrained on external images; frozen linear probe by default | Yes | No | **Yes** (public checkpoint) | Yes, slower than GPU |

The native wafer maps are preprocessed to **64x64** by default and loaded as
3-channel one-hot die-code tensors. DINOv2 maps these to a fixed RGB palette,
nearest-neighbor resizes to **224x224**, and applies checkpoint normalization.
This is an adaptation of the public checkpoint and is **not identical** to its
default 518x518 input setup. The external pretraining makes DINOv2 a
**transfer-learning baseline**, not a clean CNN-versus-Transformer architecture
comparison. Use the same labeled budget and test protocol, and disclose this
difference in the final report.

## Actual dependencies

- All models: Python **3.11** recommended; PyTorch, TorchVision, NumPy,
  pandas, Pillow, scikit-learn, tqdm.
- Notebooks / figures: JupyterLab, ipykernel, nbformat, Matplotlib.
- Data download: Kaggle Python API + an authenticated Kaggle account, or
  download the original `LSWMD.pkl` manually.
- **DINOv2 only:** `timm` (installed with the `notebook` or `transformer`
  optional dependency). First run may download public weights using
  Hugging Face/hub. Offline inference/training is possible after weights are
  cached, but no model weights are stored in this Git repo.
- Training never requires `kaggle` after the original dataset is prepared.

## CPU-only setup (Windows PowerShell, including systems with no NVIDIA GPU)

From the project root with Python 3.11 and an existing `.venv`:

```powershell
uv pip install --python .\.venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .\.venv\Scripts\python.exe -e ".[notebook,download,dev]"
.\.venv\Scripts\python.exe -c "import torch, timm; print('torch',torch.__version__,'CUDA:',torch.cuda.is_available())"
```

On a machine where CUDA is present but you intentionally want CPU, add
`--cpu` when running any method. For DINOv2, `--cpu` **does not**
remove the requirement to download/load the pretrained model checkpoint.
The current training code ignores `--amp` on CPU. Do not expect meaningful
GPU-equivalent timings; the time required depends on CPU, RAM, batch and steps.

> **Do not reinstall CPU PyTorch inside your working 5070 Ti CUDA environment**
> just to test CPU mode. Keep the GPU PyTorch build and pass `--cpu`, or create
> a separate CPU-only virtual environment.

## GPU setup (RTX 5070 Ti 16GB)

Install a recent NVIDIA driver and a CUDA-enabled PyTorch build compatible
with the 5070 Ti. The README includes one known Windows CUDA build example;
for a current wheel use https://pytorch.org/get-started/locally/.
Check the selected Python environment before running:

```powershell
python -c "import torch; print(torch.__version__,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

The GPU is for **speed**, not API correctness: model code works on CPU too.
Host RAM is a separate issue: unpacking the original large WM-811K pickle
can require **more than 8GB RAM**, ideally **16–32GB or more** free; processed
data consume several GB of disk. CPU training with the full dataset can take
substantially longer than the quick tests below.

## Sensible starting points

| Model | Start GPU labeled batch | Start GPU U batch | CPU test batch | Practical note |
|---|---:|---:|---:|---|
| ResNet-18 | 32 | — | 2–4 | Good first real-data baseline |
| FixMatch-style | 16–32 | 32–64 | 2–4 | Weak + strong U views raise work and memory |
| Dual-Head prototype ResNet-10 | 16–32 | 32–64 | 2–4 | Two heads; not the paper-faithful 2024 algorithm |
| SimCLR pretrain | — | 32–64 | 4 | Contrastive loss requires batch >=2; small batches are **only a smoke test** |
| SimCLR fine-tune | 32 | — | 2–4 | Needs a matching pretrained `best.pt` |
| DINOv2 frozen linear probe | 8–16 | — | 1–2 | Frozen ViT still has forward-pass compute; 224px inputs |
| DINOv2 optional full fine-tune | 2–4 | — | 1–2 | Use `--vit-finetune` and a low LR (e.g. 1e-5); not a sixth model |

These are **starting points**, not measured VRAM guarantees. If the 5070 Ti
runs out of memory, halve the batch (and U batch) and retry with a **new output
directory**. `--epochs` and `--steps-per-epoch` control total compute;
`--steps-per-epoch 1 --epochs 1` checks plumbing but is not a scientific run.

## CPU-only smoke checks (no real dataset required)

```powershell
python scripts/make_demo_data.py

python scripts/train.py --method supervised --data-dir data/demo --label-fraction 0.1 --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output runs/cpu-demo-resnet

python scripts/train.py --method fixmatch --data-dir data/demo --label-fraction 0.1 --u-size 32 --unlabeled-batch-size 4 --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output runs/cpu-demo-fixmatch

python scripts/train.py --method dualhead --backbone resnet10 --data-dir data/demo --label-fraction 0.1 --u-size 32 --unlabeled-batch-size 4 --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output runs/cpu-demo-dualhead

python scripts/train.py --method simclr-pretrain --data-dir data/demo --unlabeled-source real --u-size 32 --unlabeled-batch-size 4 --epochs 1 --steps-per-epoch 1 --cpu --output runs/cpu-demo-simclr-pretrain

python scripts/train.py --method simclr-finetune --data-dir data/demo --label-fraction 0.1 --init-backbone runs/cpu-demo-simclr-pretrain/best.pt --epochs 1 --steps-per-epoch 1 --batch-size 4 --cpu --output runs/cpu-demo-simclr-finetune

python scripts/train.py --method dinov2 --data-dir data/demo --label-fraction 0.1 --epochs 1 --steps-per-epoch 1 --batch-size 2 --cpu --output runs/cpu-demo-dinov2
```

Each command has a **unique** output directory, since completed and interrupted
runs are never overwritten. The synthetic dataset is *only* for validation of
the code, not research results.

## What must happen before reporting research conclusions?

1. Prepare and validate **real** WM-811K using `scripts/check_dataset.py`.
2. Fix labeled budget and `--data-seed` across model families; change
   training `--seed` to measure variance.
3. Analyze prior-shift effects using the **same** labeled pool, evaluation
   split and U budget. Check `duplicate_fraction` in `protocol.json`
   before making claims about distribution shift.
4. Report macro-F1 and minority recall, not accuracy alone.
5. Distinguish transfer-learning DINOv2 from experiments utilizing WM-811K
   unlabeled examples, and do not claim the current Dual-Head prototype is
   a faithful reproduction of the published method.
