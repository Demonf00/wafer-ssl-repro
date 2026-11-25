"""Fast consistency audit for a prepared WM-811K dataset.

Reads mmap-backed arrays and checks metadata, split overlap, label ranges, and
sampled wafer values without loading the full dataset into RAM. The test-set
class counts are diagnostics only, never a reason to tune hyperparameters.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from wafer_ssl.constants import CLASSES, N_CLASSES
from wafer_ssl.data import load_prepared


def validate_dataset(root, sample_size=128):
    root = Path(root)
    arrays = load_prepared(root)
    x_l, y, lot_l = arrays["x_l"], arrays["y_l"], arrays["lot_l"]
    x_u, lot_u = arrays["x_u"], arrays["lot_u"]
    splits = arrays["splits"]
    errors, warnings = [], []
    if x_l.ndim != 3 or x_u.ndim != 3 or x_l.shape[1:] != x_u.shape[1:]:
        errors.append("Labeled and unlabeled wafer arrays must have matching [N,H,W] shapes")
    if len(x_l) != len(y) or len(x_l) != len(lot_l):
        errors.append("Labeled image/label/lot counts do not match")
    if len(x_u) != len(lot_u):
        errors.append("Unlabeled image/lot counts do not match")
    valid_labels = np.issubdtype(np.asarray(y).dtype, np.integer)
    if valid_labels:
        valid_labels = not bool(np.any((y < 0) | (y >= N_CLASSES)))
    if not valid_labels:
        errors.append("Labeled class indices must be integers in [0,8]")
    all_indices = []
    for name in ("train", "val", "test"):
        if name not in splits:
            errors.append(f"Missing split: {name}")
            continue
        indices = np.asarray(splits[name])
        if len(indices) == 0:
            errors.append(f"Split {name} is empty")
        if np.any(indices < 0) or np.any(indices >= len(x_l)):
            errors.append(f"Split {name} contains out-of-bounds labeled indices")
        all_indices.append(indices)
    if len(all_indices) == 3 and not errors:
        all_index = np.concatenate(all_indices)
        if len(np.unique(all_index)) != len(all_index):
            errors.append("Train/val/test splits overlap")
        if len(all_index) != len(x_l) or len(np.unique(all_index)) != len(x_l):
            errors.append("Train/val/test splits do not cover labeled dataset exactly once")

    meta = root / "metadata.json"
    info = json.loads(meta.read_text(encoding="utf8")) if meta.exists() else {}
    mode = info.get("split", "unknown")
    if info.get("n_labeled") is not None and info["n_labeled"] != len(x_l):
        errors.append("metadata.json n_labeled mismatches actual array")
    if info.get("n_unlabeled") is not None and info["n_unlabeled"] != len(x_u):
        errors.append("metadata.json n_unlabeled mismatches actual array")

    if x_l.ndim == 3 and x_u.ndim == 3:
        rng = np.random.default_rng(42)
        for name, maps in [("labeled", x_l), ("unlabeled", x_u)]:
            if len(maps):
                ids = rng.choice(len(maps), size=min(sample_size, len(maps)), replace=False)
                observed = set(np.unique(np.asarray(maps[ids])).tolist())
                if not observed.issubset({0, 1, 2}):
                    errors.append(f"Invalid sampled {name} die codes: {sorted(observed)}")
    if len(all_indices) == 3 and not errors:
        lots = [set(lot_l[split].tolist()) for split in all_indices]
        overlap = len((lots[0] & lots[1]) | (lots[0] & lots[2]) | (lots[1] & lots[2]))
        if mode == "lot" and overlap > 0:
            errors.append(f"Declared lot-disjoint split has {overlap} overlapping lots")
        elif mode != "lot" and overlap > 0:
            warnings.append(
                f"{overlap} lots appear in multiple labeled splits; this is expected "
                "under wafer-level stratification but not lot-disjoint evaluation"
            )

    report = {
        "data_dir": str(root),
        "labeled": len(x_l),
        "unlabeled": len(x_u),
        "image_shape": list(x_l.shape[1:]),
        "split_mode": mode,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "class_counts": dict(zip(CLASSES, np.bincount(y, minlength=N_CLASSES).tolist())) if valid_labels else {},
        "errors": errors,
        "warnings": warnings,
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--sample-size", type=int, default=128)
    args = parser.parse_args(argv)
    if args.sample_size < 1:
        parser.error("--sample-size must be >= 1")
    report = validate_dataset(args.data_dir, args.sample_size)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
