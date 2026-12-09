# CS7643 final report — template-preserving team draft

Source backup, not a submission. template_original.tex preserves the uploaded team template, including the original Approach and rubric. main.tex uses the same course preamble, section order, four experiment subsections and bibliography style. Existing authored paragraphs are retained; only math/citation formatting is adjusted. Missing Dual-Head 100% results are intentionally blank. DINOv2 is out of scope.

## Overleaf
Back up the existing Overleaf source. Upload main.tex, egbib.bib and figures/ into the existing project; preserve the official cvpr.sty and ieee_fullname.bst. Set main.tex as main document. The review copy keeps the questions visible using showrubrictrue. The original formatting appendix and example table remain in source; showformatguidancetrue displays them. Set both switches false before submitting. The official six-page body limit excludes work division and references. Compile and check the limit with the official style; it has not been verified here.

## Data provenance
Data and figures come from the locally verified team report snapshot 20261207-220107-792624. Four-model comparison, class heatmap and learning curves were regenerated from per-seed CSVs. Run python build_figures.py from paper/ with numpy and matplotlib to recreate those three plots. Dataset examples and imbalance PDFs are retained from the snapshot. Legacy protocol gaps and different SimCLR compute budgets remain limitations. No raw dataset, checkpoints or teammate archives are included. Each member should confirm their contributions. The missing experiment is not imputed.
