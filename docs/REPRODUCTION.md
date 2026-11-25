# Reproduction plan — five model families; publication reproduction not yet verified

## Paper: Dual-Head CNN (ESWA, 2024)

Target: https://doi.org/10.1016/j.eswa.2023.122301

The original referenced source `https://github.com/M-Siyamalan/SSL-DHCNN` could not be found in the prior search. Our `--method dualhead` is **only an initial comparison prototype**: shared feature extractor, a standard head and a class-weighted head; pseudo-labels require head agreement/confidence. This structure is **not claimed** to match the published architecture, losses, training stages or pseudo-label selection.

Before claiming published-results reproduction, researchers must verify the paper's complete Methods, either by obtaining the PDF/supplementary material or contacting the authors. Record the exact architecture, losses, hyperparameters, image sizes, preprocessing, labeled fractions, augmentation, metrics, data partitions and retraining schedules. Implement those details in a separate clearly named `paper_dualhead` model, with unit tests and an ablation against the prototype.

## Other methods

- `--method fixmatch`: compact FixMatch-style weak/strong views + thresholded pseudo-labels; not exact Google or USB benchmark configuration. If a faithful comparison is essential, integrate the official algorithm via an adapter after checking licensing.
- `--method simclr-pretrain` and `simclr-finetune`: conventional contrastive pretraining / downstream training, not a replication of an unspecified wafer-specific SSL paper.
- Supervised ResNet-18: same WM-811K sampling and test protocol as SSL experiments.

## Research validity checklist

- [ ] Lock train/val/test split (consider lot-disjoint robustness test)
- [ ] Choose labeled fraction and ensure equal labeled budget for all methods
- [ ] Report actual unlabeled class mix, unique sample counts, duplicate-rate risks
- [ ] Same preprocessing, augmentation policy (or justify each model's differences)
- [ ] Macro-F1, balanced accuracy, minority recall, confusion matrices
- [ ] >=3 seeds for main claims and fair training budgets
- [ ] Document hyperparameter selection exclusively on validation
- [ ] Cite paper and upstream software dependencies

## DINOv2-Small pretrained Transformer comparison

`--method dinov2` loads the public `timm/vit_small_patch14_dinov2.lvd142m` weights. A frozen encoder + new 9-class head is the default; use `--vit-finetune` for an optional end-to-end adaptation. Inputs are recolored from 0/1/2 die-code maps and nearest-neighbor resized to 224x224. **This is an externally pretrained transfer-learning comparison**, not a reproduction of a published WM-811K-specific Transformer result, and not a method trained on WM-811K U. Record the checkpoint, external pretraining, input transformations, labeled budget, model seed and data seed. See [TRANSFORMER.md](TRANSFORMER.md).

## CPU/GPU and all five methods

All five model families support CPU-only training and evaluation through `scripts/train.py --cpu`. GPU acceleration is recommended for meaningful datasets, especially FixMatch-style SSL and SimCLR. DINOv2-Small can run on CPU with an external pretrained checkpoint, but it still needs `timm` and the public weights (first use requires a download). Frozen linear probing is the recommended first Transformer experiment. See [MODELS.md](MODELS.md) for method-by-method data requirements, command examples and batch settings. 
