# Dataset protocol — WM-811K

Source: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

- 811,457 wafer maps with variable original dimensions; `LSWMD.pkl` is about 2.1 GB.
- `waferMap` values 0=outside wafer, 1=normal die, 2=failed die.
- `failureType` stores nested labels for an annotated subset (9 classes including `none`).
- `lotName` is retained for possible lot-disjoint splits.
- Kaggle advertises the version as CC0; check source terms before sharing data.

## Preparation

`scripts/prepare_wm811k.py` reads the legacy pandas pickle, nearest-neighbor resizes each map to 64×64, and writes numeric arrays in memory-mapped `.npy` format to avoid loading every processed image into RAM during training. Normalized labels/lot identifiers and split indices are written separately. `.gitignore` intentionally excludes them.

**Important:** WM-811K uses legacy pandas pickle paths (including `pandas.indexes`). Pandas 3.x removed their compatibility mappings, while pandas 2.2.3 and 2.3.3 retain them. The project now requires `pandas>=2.2.3,<3`. If an existing environment reports `ModuleNotFoundError: No module named 'pandas.indexes'`, run the following from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -c "import pandas; print(pandas.__version__)"
uv pip install --python .\.venv\Scripts\python.exe "pandas==2.2.3"
.\.venv\Scripts\python.exe scripts/prepare_wm811k.py --input data/raw/LSWMD.pkl --out data/processed --image-size 64 --split stratified
# Only run the audit after preparation succeeds.
.\.venv\Scripts\python.exe scripts/check_dataset.py --data-dir data/processed
```

If `check_dataset.py` is missing locally, run `git pull --ff-only` and confirm you are on `main` at the repository root. No raw dataset redownload or PyTorch/CUDA downgrade is needed for this particular compatibility issue. The version fix restores the old index mappings but has not been tested here with the full raw WM-811K file. If the error persists, capture the new traceback and verify the source file; a separate legacy conversion environment may be needed. Never unpickle untrusted files (pickle can execute code).

## Split and leakage

The default stratified split uses **all labels only for stratification** before training; 70% train / 15% validation / 15% test. Do not use validation/test data as unlabeled training examples. To evaluate production-lot transfer, use `--split lot`, inspect class representation and hold entire lots out. For `--split lot`, naturally unlabeled wafers sharing held-out validation/test lots are excluded. For the default wafer-level `--split stratified`, this filtering is not performed (the benchmark is not lot-disjoint); note possible lot correlation and consider separate lot-disjoint stress testing.

The controlled-U pool is taken from **unused labeled TRAIN examples**. The hidden labels are used only to sample the desired class mix and to record diagnostic priors. Models never receive hidden ground truth. The naturally unlabeled WM-811K set is separate, with unknown underlying class composition and possible out-of-taxonomy cases.

## Disk/RAM estimate

Raw pickle ~2.1 GB, processed full 64×64 maps ~3.3 GB plus arrays/metadata and temporary memory. Prepare with several GB of SSD space and ideally >16 GB system RAM. Run a `--max-unlabeled 50000` trial if constrained.


## Windows/uv: Kaggle downloader and the `Failed to canonicalize script path` issue

If `pip install ...` or a `kaggle` command prints `Failed to canonicalize script path`, a Windows executable wrapper is failing before it can run its Python module. This is **not** a pickle problem.

From the repository root, keep your existing active `.venv` and install packages via uv:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e ".[notebook,download,dev]"
.\.venv\Scripts\python.exe scripts/download_dataset.py
Test-Path data\raw\LSWMD.pkl
```

The downloader uses `KaggleApi.dataset_download_files(..., unzip=True)` **inside Python**, without invoking `kaggle.exe`. A successful download leaves `data/raw/LSWMD.pkl`; only then run:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_wm811k.py --input data/raw/LSWMD.pkl
```

If Kaggle authentication fails, configure your Kaggle API credentials in the user account rather than this Git repo. Alternatively, download the archive in a browser from the [WM-811K Kaggle dataset page](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map), extract `LSWMD.pkl` into `data/raw/`, and run preprocessing directly.

If you do have `LSWMD.pkl` but Pandas says the pickle could not be read, that is a *different* error (format/version incompatibility or a corrupt/untrusted source file); see the compatibility note above.

## Fixed data sampling seed and repeated samples

Use `--seed` to control model initialization and stochastic training; use `--data-seed` to control selection of labeled and unlabeled training examples. The default `--data-seed 42` deliberately holds the data budget fixed across different training seeds. Controlled uniform or reversed class priors can require sampling rare maps multiple times: `protocol.json` includes `duplicate_count`, `duplicate_fraction`, and per-class replacement information. **A high duplicate fraction invalidates a claim of a pure class-prior effect**; reduce unlabeled pool size, switch to a no-replacement feasible subset, or analyze this confound explicitly.

## Validate before training

After preprocessing, run `python scripts/check_dataset.py --data-dir data/processed`. This reads mmap-backed arrays, checks shapes and label ranges, confirms train/validation/test partition disjointness, samples wafer map die codes and reports whether the chosen lot-splitting policy is consistent. It does not load the entire dataset into RAM. A warning about overlapping lots is expected for the default stratified split, but **not** for a lot-disjoint split. Fix any reported errors before launching the main notebook.
