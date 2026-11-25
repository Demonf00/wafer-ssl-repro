# Experiment matrix — five model families (recommended; don't run everything immediately)

| Phase | Method | Labeled fraction | U source | Prior | Goal |
|---|---|---:|---|---|---|
| P0 | supervised | 10% | none | — | Baseline |
| P1 | fixmatch | 10% | controlled | matched | Standard SSL |
| P2 | dualhead prototype | 10% | controlled | matched | Head-ablation preparation |
| P3 | simclr-pretrain + finetune | 10% | real subset | unknown | Self-supervised contrastive |
| P4 | fixmatch | 10% | controlled | uniform / reversed | Prior mismatch |
| P5 | selected method | 10% | real full | unknown | Case study; after P0–P4 |
| P6 | **DINOv2-Small ViT** | 10% | **none** (external pretraining) | — | Frozen-pretrained Transformer + 9-class linear probe |

All five families can execute with `--cpu` for small tests. **Formal WM-811K experiments are strongly recommended on GPU**, especially FixMatch, SimCLR and DINOv2. See [model matrix and hardware requirements](MODELS.md) for data/weight requirements, CLI commands, and CPU-only smoke tests.

After initial signals are established, rerun selected comparisons with 3+ random seeds and equalized training compute; expand toward the paper-faithful DHCNN or an imbalance-aware SSL comparison only as resources allow. Results remain tied to chosen splits, image resolution, augmentation, and target U size; never compare numbers directly to published papers with different protocols.

`protocol.json` records chosen priors, the number of unique U examples, and whether rare-class oversampling required duplication. A truly uniform or flipped U prior is not possible at large sample sizes without repetition when a class is as scarce as Near-full; avoid mistaking data replication effects for class-prior effects.

## Division of work (draft — four group members)

- **Data and protocol:** WM-811K preprocessing, fixed labeled budget, split/lot audits, controlled U priors.
- **Supervised baselines:** ResNet-18 training, class imbalance metrics, baseline ablations.
- **Semi-supervised:** FixMatch training, pseudo-label diagnostics, prior-shift experiments.
- **Reproduction and analysis:** Audit/reconstruct paper-faithful Dual-Head, SimCLR optional comparison, report figures and statistical analysis.

Each group member should review the methodology and share responsibility for validation and interpretation; implementation ownership can be adjusted during the project.

### Main hypothesis to verify

Under a fixed labeled training budget, standard semi-supervised pseudo-labeling may improve minority-class macro-F1 when labeled and unlabeled class priors match, but its gains may diminish when priors shift. A correctly reproduced imbalance-aware method may be more robust. These are hypotheses, **not observed results**.

**Important control:** the reversed-prior scenario can require extreme duplication of rare wafers. Report `duplicate_fraction` and avoid treating duplicated draws as independent examples; consider a smaller feasible U size or restricted-class stress test.

## Transformer comparison (TA feedback)

The fifth model uses the **public DINOv2-Small ViT-S/14 pretrained checkpoint** with a new linear classifier (see [TRANSFORMER.md](TRANSFORMER.md)). Unlike FixMatch/SimCLR/Dual-Head, it does not use WM-811K's naturally unlabeled data. Keep labeled budgets and evaluation splits fixed, but report **external pretraining** as a major confound when interpreting CNN vs ViT performance. Full DINOv2 fine-tuning is a secondary ablation, not a sixth model family.
