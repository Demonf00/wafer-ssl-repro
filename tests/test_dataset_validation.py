"""Small-file tests for the prepared WM-811K consistency checker."""
import json
import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
validate_dataset = runpy.run_path(
    str(ROOT / "scripts" / "check_dataset.py")
)["validate_dataset"]


def prepared_fixture(root, lot_split=False):
    root.mkdir(parents=True, exist_ok=True)
    y = np.tile(np.arange(9), 3)
    np.save(root / "labeled_maps.npy", np.ones((27, 8, 8), dtype=np.uint8))
    np.save(root / "labeled_labels.npy", y)
    lots = np.asarray([f"lot-{i//9}" for i in range(27)])
    if not lot_split:
        lots = np.asarray([f"lot-{i%3}" for i in range(27)])
    np.save(root / "labeled_lots.npy", lots)
    np.save(root / "unlabeled_maps.npy", np.ones((8, 8, 8), dtype=np.uint8))
    np.save(root / "unlabeled_lots.npy", np.asarray(["U"] * 8))
    np.savez(root / "splits.npz",
             train=np.arange(0, 9), val=np.arange(9, 18), test=np.arange(18, 27))
    (root / "metadata.json").write_text(json.dumps({
        "split": "lot" if lot_split else "stratified",
        "n_labeled": 27, "n_unlabeled": 8,
    }), encoding="utf8")


def test_valid_processed_dataset(tmp_path):
    prepared_fixture(tmp_path, lot_split=True)
    report = validate_dataset(tmp_path)
    assert report["errors"] == []
    assert report["labeled"] == 27
    assert report["unlabeled"] == 8


def test_overlapping_splits_are_detected(tmp_path):
    prepared_fixture(tmp_path)
    np.savez(tmp_path / "splits.npz",
             train=np.arange(0, 9), val=np.arange(8, 18), test=np.arange(18, 27))
    report = validate_dataset(tmp_path)
    assert any("overlap" in e for e in report["errors"])


def test_invalid_die_codes_are_detected(tmp_path):
    prepared_fixture(tmp_path)
    bad = np.load(tmp_path / "labeled_maps.npy")
    bad[0, 0, 0] = 9
    np.save(tmp_path / "labeled_maps.npy", bad)
    report = validate_dataset(tmp_path, sample_size=27)
    assert any("die codes" in e for e in report["errors"])
