# Reproduction plan — not yet verified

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
