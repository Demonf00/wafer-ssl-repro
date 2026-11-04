# Dataset protocol — WM-811K

Source: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

- 811,457 wafer maps with variable original dimensions; `LSWMD.pkl` is about 2.1 GB.
- `waferMap` values 0=outside wafer, 1=normal die, 2=failed die.
- `failureType` stores nested labels for an annotated subset (9 classes including `none`).
- `lotName` is retained for possible lot-disjoint splits.
- Kaggle advertises the version as CC0; check source terms before sharing data.

## Preparation

`scripts/prepare_wm811k.py` reads the legacy pandas pickle, nearest-neighbor resizes each map to 64×64, and writes numeric arrays in memory-mapped `.npy` format to avoid loading every processed image into RAM during training. Normalized labels/lot identifiers and split indices are written separately. `.gitignore` intentionally excludes them.

**Important:** pandas `read_pickle()` on a legacy version may require compatibility work. If your local pandas version fails to load the file, isolate an older compatible pandas environment for conversion and save modern `.npy` outputs. Never blindly unpickle untrusted sources (pickle can execute code).

## Split and leakage

The default stratified split uses **all labels only for stratification** before training; 70% train / 15% validation / 15% test. Do not use validation/test data as unlabeled training examples. To evaluate production-lot transfer, use `--split lot`, inspect class representation and hold entire lots out. Unlabeled samples sharing evaluation lots are conservatively excluded in real-U training.

The controlled-U pool is taken from **unused labeled TRAIN examples**. The hidden labels are used only to sample the desired class mix and to record diagnostic priors. Models never receive hidden ground truth. The naturally unlabeled WM-811K set is separate, with unknown underlying class composition and possible out-of-taxonomy cases.

## Disk/RAM estimate

Raw pickle ~2.1 GB, processed full 64×64 maps ~3.3 GB plus arrays/metadata and temporary memory. Prepare with several GB of SSD space and ideally >16 GB system RAM. Run a `--max-unlabeled 50000` trial if constrained.
