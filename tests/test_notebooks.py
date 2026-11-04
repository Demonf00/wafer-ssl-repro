"""Static notebook checks and report-utility smoke tests."""
import json
import subprocess
import sys
from pathlib import Path

import nbformat
import numpy as np
import pytest

from wafer_ssl.constants import CLASSES
from wafer_ssl.reporting import collect_runs, aggregate_runs, read_run


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    ROOT / "main.ipynb",
    ROOT / "notebooks" / "01_dataset_eda.ipynb",
    ROOT / "notebooks" / "02_compare_runs.ipynb",
]


@pytest.mark.parametrize("notebook_path", NOTEBOOKS)
def test_notebook_structure_and_python_syntax(notebook_path):
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    assert notebook.cells, "Notebook should not be empty"
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            assert not cell.outputs, "Commit clean notebooks, not large outputs"
            compile(cell.source, f"{notebook_path.name}:cell{i}", "exec")


def test_main_notebook_has_parameter_cell():
    nb = nbformat.read(ROOT / "main.ipynb", as_version=4)
    body = "\n".join(cell.source for cell in nb.cells if cell.cell_type == "code")
    for field in ("METHOD =", "RUN_NAME =", "LABEL_FRACTION =", "PRIOR_MODE =", "RUN_TRAINING ="):
        assert field in body


def test_reporting_discovers_nested_matrix_runs(tmp_path):
    run_dir = tmp_path / "grid" / "fixmatch_matched-seed42"
    run_dir.mkdir(parents=True)
    protocol = {
        "method": "fixmatch", "backbone": "resnet18", "seed": 42,
        "label_fraction": 0.1, "unlabeled_source": "controlled",
        "controlled_prior": {"mode": "matched", "n_selected": 100, "unique_samples": 90}
    }
    metrics = {
        "macro_f1": 0.7, "accuracy": 0.91, "balanced_accuracy": 0.73,
        "confusion_matrix": np.eye(len(CLASSES), dtype=int).tolist(),
        "report": {name: {"f1-score": 0.7} for name in CLASSES},
    }
    (run_dir / "protocol.json").write_text(json.dumps(protocol), encoding="utf8")
    (run_dir / "history.json").write_text(
        json.dumps([{"epoch": 1, "train": {"loss": 0.5}, "val": {"macro_f1": 0.65}}]),
        encoding="utf8",
    )
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics), encoding="utf8")
    assert read_run(run_dir)["test_metrics"]["macro_f1"] == 0.7
    frame = collect_runs(tmp_path)
    assert len(frame) == 1
    assert frame.iloc[0]["prior_mode"] == "matched"
    assert frame.iloc[0]["u_unique"] == 90
    summary = aggregate_runs(frame)
    assert len(summary) == 1
    assert summary.iloc[0]["n"] == 1
    assert summary.iloc[0]["mean"] == pytest.approx(0.7)


def test_matrix_cli_dry_run_without_dataset():
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "run_matrix.py"),
        "--only", "supervised_10pct,fixmatch_matched",
        "--seeds", "42", "123", "--epochs", "1", "--steps-per-epoch", "1"
    ], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "DRY RUN" in result.stdout
    assert result.stdout.count("scripts") >= 4


def test_reporting_plots_render_headless(tmp_path):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from wafer_ssl.reporting import (
        plot_history, plot_confusion, plot_class_f1, plot_comparison
    )

    run_dir = tmp_path / "baseline"
    run_dir.mkdir()
    (run_dir / "protocol.json").write_text(json.dumps({
        "method": "supervised", "backbone": "resnet18", "seed": 42,
        "label_fraction": 0.1, "unlabeled_source": "controlled",
    }), encoding="utf8")
    (run_dir / "history.json").write_text(json.dumps([
        {"epoch": 1, "train": {"loss": 1.0}, "val": {"macro_f1": 0.2}},
        {"epoch": 2, "train": {"loss": 0.7}, "val": {"macro_f1": 0.5}},
    ]), encoding="utf8")
    (run_dir / "test_metrics.json").write_text(json.dumps({
        "macro_f1": 0.5, "balanced_accuracy": 0.5, "accuracy": 0.7,
        "confusion_matrix": np.eye(len(CLASSES), dtype=int).tolist(),
        "report": {name: {"f1-score": 0.5} for name in CLASSES},
    }), encoding="utf8")
    runs = collect_runs(tmp_path)
    for build in (
        lambda: plot_history(run_dir),
        lambda: plot_confusion(run_dir),
        lambda: plot_class_f1(run_dir),
        lambda: plot_comparison(runs),
    ):
        fig, _ = build()
        fig.canvas.draw()
        plt.close(fig)
