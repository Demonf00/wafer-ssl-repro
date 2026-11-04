# Experiment matrix (recommended; don't run everything immediately)

| Phase | Method | Labeled fraction | U source | Prior | Goal |
|---|---|---:|---|---|---|
| P0 | supervised | 10% | none | — | Baseline |
| P1 | fixmatch | 10% | controlled | matched | Standard SSL |
| P2 | dualhead prototype | 10% | controlled | matched | Head-ablation preparation |
| P3 | simclr-pretrain + finetune | 10% | real subset | unknown | Self-supervised contrastive |
| P4 | fixmatch | 10% | controlled | uniform / reversed | Prior mismatch |
| P5 | selected method | 10% | real full | unknown | Case study; after P0–P4 |

After initial signals are established, rerun selected comparisons with 3+ random seeds and equalized training compute; expand toward the paper-faithful DHCNN or an imbalance-aware SSL comparison only as resources allow. Results remain tied to chosen splits, image resolution, augmentation, and target U size; never compare numbers directly to published papers with different protocols.

`protocol.json` records chosen priors, the number of unique U examples, and whether rare-class oversampling required duplication. A truly uniform or flipped U prior is not possible at large sample sizes without repetition when a class is as scarce as Near-full; avoid mistaking data replication effects for class-prior effects.

## Division of work (draft)

- **Person A:** WM-811K audits/splits, supervised ResNet, metric harness and class imbalance summaries.
- **Person B:** FixMatch implementation, wafer augmentation ablations and matched/mismatched U protocol.
- **Person C:** Dual-Head paper audit/reconstruction, SimCLR self-supervised comparison and controlled ablations.

All members should contribute training/experimental analysis and review the protocol together. Final model assignments can change.
