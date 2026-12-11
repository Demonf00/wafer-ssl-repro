# Final-report experiment and figure workflow

> Current team scope: 10% and 100% labeled, three seeds, real U or matched controlled U accepted at 10% for SSL. Uniform/reversed, scarcity and resampling commands below are optional historical extensions, not required deliverables. For the current one-command team report use `python scripts/generate_team_report.py` (see README). It creates individual model reports and cross-model comparisons.

This is the runnable companion to the group report plan. Run from the repo root
in the existing CUDA Python environment (Windows PowerShell examples below).
Install figure/transformer dependencies once if missing:
```powershell
python -m pip install -e ".[notebook,dev]"
python scripts/check_dataset.py --data-dir data/processed
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 1. Run the experiments

```powershell
# Preview, no training:
python scripts/run_report_experiments.py --profile all
# Fast plumbing check (synthetic data; never report these results):
python scripts/make_demo_data.py
python scripts/run_report_experiments.py --profile core --only supervised_10pct fixmatch_10pct --data-dir data/demo --output-root runs/report_smoke --seeds 42 --epochs 1 --steps 1 --batch-size 4 --u-batch-size 4 --u-size 32 --simclr-u-size 32 --cpu --execute
# H1 baseline, all five families / 3 seeds:
python scripts/run_report_experiments.py --profile core --execute
# H2/H3 matched, uniform, reversed for FixMatch and Dual-Head:
python scripts/run_report_experiments.py --profile shift --execute
# Five families using all available labeled TRAIN samples:
python scripts/run_report_experiments.py --profile full --full-pass --execute
# Optional 1%, 5%, 10%, 25% labels and labeled oversampling ablation:
python scripts/run_report_experiments.py --profile scarcity --execute
python scripts/run_report_experiments.py --profile resampling --execute
# Or combine all of the above in one command:
python scripts/run_report_experiments.py --profile all --full-pass --execute
```

Each profile defaults to seeds 42, 123, 456, data seed 42, 30 epochs and 200
optimizer steps per epoch. The full profile uses label_fraction=1, which
allocates all train labels; --full-pass additionally iterates through all
labeled batches per epoch (much more compute). Without it, a random subset of
the full labeled training pool is sampled at each epoch. Full-pass is not a
compute-matched comparison to 200-step 10% runs. DINOv2 defaults to batch 16,
other models to 32, U batch 64; GPU AMP is enabled, with CPU opt-in via --cpu.
No checkpoint is overwritten. Identical completed commands are skipped;
move incomplete runs aside or use another --output-root. Keep the same
arguments/output root between profiles. On VRAM failure choose a new output
root and reduce batch size, documenting the changed exposure.

At 100% labeled, FixMatch/Dual-Head use 4,096 real unlabeled wafers sampled
without replacement; no controlled hidden-label pool is possible. The 10%
matched/uniform/reversed studies continue to use 4,096 controlled U examples.
SimCLR uses 50,000 real U examples per seed, pretraining once then fine-tuning
at each label budget; a 10% pretraining label_fraction is a bookkeeping
parameter, not supervised learning. DINOv2 is an external pretrained linear
probe. Dual-Head is a prototype (ResNet-10), not an exact paper reproduction.
Resampling is a separate supervised labeled-only inverse-frequency ablation.
Uniform/reversed U may require repeated wafers, so log duplicate_fraction and
avoid attributing all changes to prior shift. Do not tune based on test scores.

## 2. Generate all available figures

```powershell
# Existing teammate ZIP, no training needed:
python scripts/report_figures.py --runs results_bundle.zip --output reports/dualhead_legacy
# New complete runs + dataset overview:
python scripts/report_figures.py --runs runs/report --data-dir data/processed --output reports/final
# Multiple teammate ZIPs or folders (do not pass overlapping paths):
python scripts/report_figures.py --runs teammateA.zip teammateB.zip results_bundle.zip --output reports/teammates
```

All plots are saved as 300 DPI PNG and vector PDF, with underlying CSVs:
- Fig 1: dataset_samples, dataset_imbalance, dataset_protocol, dataset_class_counts.csv.
- Fig 2: headline comparison (macro-F1, balanced accuracy, rare macro-F1).
- Fig 3: per_class_f1_recall_precision (min–max whiskers) and class_heatmap (F1, recall, precision).
- Fig 4: row-normalized pooled confusion_matrix, count and normalized CSVs.
- Fig 5: current team report compares 10% supervised and SSL with actual U protocols labeled; historical prior-shift plots are optional.
- Fig 6: per-group training_curves with validation-best epoch marked, learning_comparison (seed mean ± SD).
- Fig 7: label_budget curves, separated by real/controlled U and configuration.
- Fig 8: compute_vs_accuracy where runtime is recorded; includes SimCLR pretraining where known.
- Fig 9: pseudo_label_diagnostics per class for new controlled-U runs (truth used only for metrics, never for training).
- Fig 10: use representation.py below; requires checkpoints.

Tables: runs.csv (one row per seed), summary.csv (means/sample SD and n),
per_class_runs.csv, per_class_summary.csv, protocols.json, history.csv,
paired_differences.csv (paired seed deltas with exploratory Student t intervals),
and README.txt with missing-seed and comparability warnings.
Rare classes fixed in advance: Near-full, Donut, Random. Defect-only metrics
exclude none. Unavailable metrics stay missing, and single-seed SD is undefined.
New protocol fingerprints record split and label IDs, configs, device and
checkpoint provenance; legacy protocols cannot establish identical IDs and are
grouped separately. Do not present separate cohorts as a controlled comparison.
A seed is a repeat training run, not an independent test dataset.

```powershell
python scripts/representation.py --supervised runs/report/supervised_10pct-seed42/best.pt --simclr runs/report/simclr_pretrain-seed42/best.pt --data-dir data/processed --output reports/representation --probe
```

t-SNE is exploratory, uses the same held-out IDs per encoder (cap 200/class),
and fits independent 2-D projections. Optional linear probes fit only on
the same labeled train subset, then evaluate on the full test split. Raw
features, sample IDs and metrics are saved. No t-SNE from JSON-only ZIPs.

## 3. Original-paper metrics versus common WM-811K metrics

| Model | Original paper evaluation | Our common evaluation |
|---|---|---|
| ResNet (He et al., CVPR 2016) | ImageNet top-1/top-5 error | top-1 accuracy/error, macro precision/recall/F1, per-class metrics |
| FixMatch (Sohn et al., NeurIPS 2020) | benchmark classification error/accuracy at label budgets | same common metrics, pseudo-label acceptance and prior shift |
| Dual-Head CNN (ESWA 2024) | reported F1, accuracy and mean per-class accuracy | same common metrics, balanced accuracy, prototype caveat |
| SimCLR (Chen et al., ICML 2020) | ImageNet top-1 linear evaluation, limited-label fine-tuning | same common metrics, optional frozen linear probe; pretrain loss is not accuracy |
| DINOv2 (Oquab et al.) | ImageNet frozen-feature linear/k-NN classification and task-specific transfer metrics | same common metrics, external transfer caveat |

Sources:
- https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html
- https://papers.nips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html
- https://www.sciencedirect.com/science/article/pii/S0957417423028038
- https://proceedings.mlr.press/v119/chen20j.html
- https://arxiv.org/abs/2304.07193
- https://github.com/facebookresearch/dinov2/blob/main/README.md

Use macro-F1 as the primary metric, balanced accuracy as the mean class recall
when all classes are present, and accuracy only as a secondary metric. The
published Dual-Head abstract reports F1 0.918, accuracy 98.2%, mean per-class
accuracy 91.7%, but the abstract does not establish the F1 averaging convention
or an identical split. Do not equate these scores with our results.

## 4. Validation

```powershell
python -m pytest -q tests/test_report_pipeline.py
python -m pytest -q
```

Generated data and figures are not checked into Git. Share the JSON folders
or ZIPs, and separately retain the original checkpoints for representation
analysis. For final report claims, check protocols, verify all three seeds
completed, and record any deviations from the preregistered comparison.
