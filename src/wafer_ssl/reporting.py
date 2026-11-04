"""Reusable experiment summaries and plots for notebooks and reports.

All figures read the artifacts written by wafer_ssl.engine.run. They do not
train models or choose hyperparameters based on test performance.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .constants import CLASSES


def read_run(run_dir):
    """Read available protocol/history/metrics for one output directory."""
    root = Path(run_dir)
    result = {"run": root.name, "run_dir": str(root)}
    for name, key in [
        ("protocol.json", "protocol"),
        ("history.json", "history"),
        ("test_metrics.json", "test_metrics"),
    ]:
        path = root / name
        if path.is_file():
            result[key] = json.loads(path.read_text(encoding="utf-8"))
    if not result.get("protocol"):
        raise FileNotFoundError(f"No protocol.json in {root}")
    return result


def collect_runs(runs_dir="runs"):
    """Return one table row per run; self-supervised pretraining has no test metrics."""
    rows = []
    for path in sorted(Path(runs_dir).glob("*/protocol.json")):
        run = read_run(path.parent)
        protocol = run["protocol"]
        metrics = run.get("test_metrics", {})
        prior = protocol.get("controlled_prior", {})
        rows.append({
            "run": run["run"],
            "run_dir": str(path.parent),
            "method": protocol.get("method"),
            "backbone": protocol.get("backbone"),
            "seed": protocol.get("seed"),
            "label_fraction": protocol.get("label_fraction"),
            "unlabeled_source": protocol.get("unlabeled_source"),
            "prior_mode": prior.get("mode", "unknown" if protocol.get("unlabeled_source") == "real" else "n/a"),
            "u_samples": prior.get("n_selected", protocol.get("real_unlabeled_size", 0)),
            "u_unique": prior.get("unique_samples"),
            "val_best_macro_f1": max(
                (e.get("val", {}).get("macro_f1", float("-inf")) for e in run.get("history", [])),
                default=float("nan")
            ),
            "macro_f1": metrics.get("macro_f1", float("nan")),
            "balanced_accuracy": metrics.get("balanced_accuracy", float("nan")),
            "accuracy": metrics.get("accuracy", float("nan")),
        })
    return pd.DataFrame(rows)


def aggregate_runs(frame, metric="macro_f1", group_by=("method", "backbone", "prior_mode")):
    """Mean, standard deviation and n over different seeds for one metric."""
    if frame.empty:
        return pd.DataFrame(columns=[*group_by, "n", "mean", "std"])
    columns = list(group_by)
    grouped = frame.dropna(subset=[metric]).groupby(columns, dropna=False)[metric]
    out = grouped.agg(n="count", mean="mean", std="std").reset_index()
    out["std"] = out["std"].fillna(0.0)
    return out.sort_values("mean", ascending=False).reset_index(drop=True)


def plot_history(run_dir, figsize=(11, 4)):
    """Plot training loss and validation macro-F1 (or pretraining contrastive loss)."""
    import matplotlib.pyplot as plt
    history = read_run(run_dir).get("history", [])
    if not history:
        raise ValueError(f"No recorded training history for {run_dir}")
    epochs = [int(item["epoch"]) for item in history]
    losses = [item.get("train", {}).get("loss", item.get("train", {}).get("contrastive_loss", float("nan")))
              for item in history]
    val_f1 = [item.get("val", {}).get("macro_f1", float("nan")) for item in history]
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes[0].plot(epochs, losses, marker="o", markersize=3)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    if np.isfinite(val_f1).any():
        axes[1].plot(epochs, val_f1, marker="o", markersize=3)
        axes[1].set(title="Validation macro-F1", xlabel="Epoch", ylabel="Macro-F1", ylim=(0, 1))
    else:
        axes[1].text(0.5, 0.5, "No classifier validation metric\n(self-supervised pretraining)",
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_axis_off()
    fig.suptitle(Path(run_dir).name)
    fig.tight_layout()
    return fig, axes


def plot_confusion(run_dir, normalize=True, figsize=(8, 7)):
    """Plot the saved TEST confusion matrix; rows are true classes."""
    import matplotlib.pyplot as plt
    metrics = read_run(run_dir).get("test_metrics")
    if metrics is None:
        raise ValueError("This run has no test metrics (pretraining only?)")
    cm = np.asarray(metrics["confusion_matrix"], dtype=float)
    if cm.shape != (len(CLASSES), len(CLASSES)):
        raise ValueError(f"Unexpected confusion matrix shape: {cm.shape}")
    if normalize:
        denom = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, denom, out=np.zeros_like(cm), where=denom > 0)
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation="nearest", aspect="equal")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="Predicted class", ylabel="True class",
           title=f"{Path(run_dir).name} — {'row-normalized' if normalize else 'counts'}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig, ax


def plot_class_f1(run_dir, figsize=(11, 4)):
    """Plot TEST F1 for each of the nine wafer defect classes."""
    import matplotlib.pyplot as plt
    metrics = read_run(run_dir).get("test_metrics")
    if metrics is None:
        raise ValueError("This run has no test metrics")
    values = [metrics["report"][name]["f1-score"] for name in CLASSES]
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(CLASSES, values)
    ax.set(ylabel="F1", title=f"Per-class test F1 — {Path(run_dir).name}", ylim=(0, 1))
    ax.tick_params(axis="x", labelrotation=45)
    fig.tight_layout()
    return fig, ax


def plot_comparison(frame, metric="macro_f1", figsize=(12, 5)):
    """Compare completed runs without aggregating away different random seeds."""
    import matplotlib.pyplot as plt
    if metric not in ("macro_f1", "balanced_accuracy", "accuracy", "val_best_macro_f1"):
        raise ValueError(f"Unsupported metric: {metric}")
    valid = frame.dropna(subset=[metric]).sort_values(metric)
    if valid.empty:
        raise ValueError("No completed runs to compare")
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(valid["run"].astype(str), valid[metric].astype(float))
    ax.set(xlabel=metric, title="Experimental results (separate runs / seeds)", xlim=(0, 1))
    fig.tight_layout()
    return fig, ax
