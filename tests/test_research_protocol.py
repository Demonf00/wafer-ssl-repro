"""Research protocol checks: keep data fixed and do not overwrite results."""
from types import SimpleNamespace

import numpy as np
import pytest

from wafer_ssl.data import make_controlled_unlabeled
from wafer_ssl.engine import make_loaders, run


def test_data_selection_independent_of_training_seed(tmp_path):
    # Nine classes appear 10 times each; train set has eight each.
    y = np.tile(np.arange(9), 10)
    arrays = {
        "y_l": y,
        "x_l": np.zeros((90, 8, 8), dtype=np.uint8),
        "lot_l": np.asarray([f"lot-{i // 9}" for i in range(90)]),
        "x_u": np.zeros((20, 8, 8), dtype=np.uint8),
        "lot_u": np.asarray([f"other-{i}" for i in range(20)]),
        "splits": {
            "train": np.arange(72),
            "val": np.arange(72, 81),
            "test": np.arange(81, 90),
        },
    }
    args = SimpleNamespace(method="fixmatch", backbone="resnet18",
                           batch_size=4, unlabeled_batch_size=4,
                           workers=0, label_fraction=0.25, data_seed=42,
                           seed=42, prior_mode="matched", u_size=27,
                           unlabeled_source="controlled", data_dir=str(tmp_path))
    _, protocol_a, selected_a = make_loaders(args, arrays)
    args.seed = 123
    _, protocol_b, selected_b = make_loaders(args, arrays)
    assert np.array_equal(selected_a, selected_b)
    assert protocol_a["controlled_prior"] == protocol_b["controlled_prior"]
    assert protocol_a["data_seed"] == 42 == protocol_b["data_seed"]
    assert protocol_a["seed"] != protocol_b["seed"]
    assert protocol_a["split_mode"] == protocol_b["split_mode"] == "stratified"


def test_controlled_sampling_includes_all_available_rare_examples_before_repeats():
    # Three distinct candidates per class; make uniform U with much larger
    # requested size. The sampler should include every candidate before
    # repeating any of them.
    y = np.tile(np.arange(9), 5)
    available = np.arange(9, 45)
    labeled = np.arange(9)
    selected, info = make_controlled_unlabeled(
        available, y, labeled, "uniform", 180, 42
    )
    assert len(selected) == 180
    assert set(available).issubset(set(selected))
    assert info["duplicate_count"] == len(selected) - len(np.unique(selected))
    assert info["duplicate_fraction"] > 0


def test_training_refuses_to_overwrite_existing_directory(tmp_path):
    output = tmp_path / "completed-run"
    output.mkdir()
    (output / "best.pt").write_bytes(b"existing checkpoint")
    with pytest.raises(FileExistsError, match="never overwritten"):
        run(SimpleNamespace(output=str(output), seed=42))


def test_real_unlabeled_lot_filter_only_for_lot_disjoint_split(tmp_path):
    import json

    y = np.tile(np.arange(9), 10)
    arrays = {
        "y_l": y,
        "x_l": np.zeros((90, 8, 8), dtype=np.uint8),
        "lot_l": np.asarray([f"lot-{i // 9}" for i in range(90)]),
        "x_u": np.zeros((20, 8, 8), dtype=np.uint8),
        "lot_u": np.asarray(["lot-8"] * 5 + ["lot-0"] * 15),
        "splits": {
            "train": np.arange(72), "val": np.arange(72, 81),
            "test": np.arange(81, 90),
        },
    }
    args = SimpleNamespace(method="fixmatch", backbone="resnet18",
                           batch_size=4, unlabeled_batch_size=4,
                           workers=0, label_fraction=0.25, data_seed=42,
                           seed=42, prior_mode="matched", u_size=0,
                           unlabeled_source="real", data_dir=str(tmp_path))

    (tmp_path / "metadata.json").write_text(
        json.dumps({"split": "stratified"}), encoding="utf8"
    )
    _, protocol_random, _ = make_loaders(args, arrays)
    assert protocol_random["real_unlabeled_size"] == 20
    assert protocol_random["real_unlabeled_excluded_lot_overlap"] == 0

    (tmp_path / "metadata.json").write_text(
        json.dumps({"split": "lot"}), encoding="utf8"
    )
    _, protocol_lot, _ = make_loaders(args, arrays)
    assert protocol_lot["real_unlabeled_size"] == 15
    assert protocol_lot["real_unlabeled_excluded_lot_overlap"] == 5
