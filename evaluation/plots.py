"""
evaluation/plots.py
-------------------
Matplotlib/Seaborn visualisations for training diagnostics and evaluation.

Functions
---------
plot_loss_curves           train vs val loss per epoch for a single fold
plot_fold_loss_summary     mean ± std loss curves across all K folds
plot_confusion_matrix      annotated heatmap (raw counts or normalised)
plot_roc_curves            per-class + macro AUC-ROC curves
plot_per_class_f1_bars     horizontal bar chart of per-class F1 scores
plot_fold_metric_summary   box/strip chart of a scalar metric across folds

All functions return the ``matplotlib.figure.Figure`` so callers can either
save to disk, log to WandB, or display interactively.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import roc_curve
from sklearn.preprocessing import label_binarize

from data.dataset import DISPLAY_LABELS, NUM_CLASSES

matplotlib.use("Agg")   # non-interactive backend; safe for server environments

_PALETTE = sns.color_palette("tab10", NUM_CLASSES)
_GRID_STYLE = "whitegrid"


# ---------------------------------------------------------------------------
# Loss curves
# ---------------------------------------------------------------------------

def plot_loss_curves(
    train_losses: List[float],
    val_losses: List[float],
    fold_idx: int = 0,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot training and validation loss for a single fold.

    Args:
        train_losses: Per-epoch training loss values.
        val_losses: Per-epoch validation loss values.
        fold_idx: Fold index (shown in title/legend).
        title: Override the default figure title.
        save_path: If provided, save the figure to this path.

    Returns:
        Matplotlib Figure.
    """
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.set_style(_GRID_STYLE)

    ax.plot(epochs, train_losses, label="Train loss", linewidth=2, marker="o", markersize=3)
    ax.plot(epochs, val_losses, label="Val loss", linewidth=2, marker="s", markersize=3)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title or f"Loss Curves — Fold {fold_idx}")
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()

    if save_path is not None:
        _save(fig, save_path)
    return fig


def plot_fold_loss_summary(
    all_train_losses: List[List[float]],
    all_val_losses: List[List[float]],
    title: str = "Loss Curves — Mean ± Std Across Folds",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot mean ± std loss curves aggregated across K folds.

    Folds may have different lengths (early stopping); curves are truncated
    to the shortest fold before computing statistics.

    Args:
        all_train_losses: List of per-fold train-loss lists.
        all_val_losses: List of per-fold val-loss lists.
        title: Figure title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    min_len = min(len(t) for t in all_train_losses)
    train_arr = np.array([t[:min_len] for t in all_train_losses])   # (K, E)
    val_arr = np.array([v[:min_len] for v in all_val_losses])

    epochs = np.arange(1, min_len + 1)
    train_mean, train_std = train_arr.mean(0), train_arr.std(0)
    val_mean, val_std = val_arr.mean(0), val_arr.std(0)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.set_style(_GRID_STYLE)

    ax.plot(epochs, train_mean, label="Train (mean)", color="steelblue", linewidth=2)
    ax.fill_between(epochs, train_mean - train_std, train_mean + train_std,
                    alpha=0.2, color="steelblue", label="Train ± std")

    ax.plot(epochs, val_mean, label="Val (mean)", color="coral", linewidth=2)
    ax.fill_between(epochs, val_mean - val_std, val_mean + val_std,
                    alpha=0.2, color="coral", label="Val ± std")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend(frameon=True)
    ax.grid(True, alpha=0.4)
    fig.tight_layout()

    if save_path is not None:
        _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    normalize: bool = False,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
    cmap: str = "Blues",
) -> plt.Figure:
    """Annotated confusion-matrix heatmap.

    Args:
        cm: Confusion matrix of shape ``(7, 7)`` — either raw counts or
            already row-normalised.
        normalize: If True, row-normalise before plotting (ignored when ``cm``
            already contains floats in ``[0, 1]``).
        title: Figure title.
        save_path: Optional save path.
        cmap: Seaborn/Matplotlib colormap name.

    Returns:
        Matplotlib Figure.
    """
    if normalize and cm.dtype != np.float64:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm = cm.astype(np.float64) / row_sums

    fmt = ".2f" if cm.dtype == np.float64 else "d"
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.set_style("white")

    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=DISPLAY_LABELS,
        yticklabels=DISPLAY_LABELS,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.set_title(title or ("Normalised Confusion Matrix" if normalize else "Confusion Matrix"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()

    if save_path is not None:
        _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# ROC curves
# ---------------------------------------------------------------------------

def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str = "ROC Curves (One-vs-Rest)",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Per-class and macro-averaged ROC curves.

    Args:
        y_true: Ground-truth integer labels of shape ``(N,)``.
        y_prob: Softmax probability scores of shape ``(N, 7)``.
        title: Figure title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    from sklearn.metrics import auc as sk_auc

    y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.set_style(_GRID_STYLE)

    fpr_all, tpr_all = [], []
    for i, (name, color) in enumerate(zip(DISPLAY_LABELS, _PALETTE)):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        area = sk_auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={area:.3f})", color=color, linewidth=1.8)
        fpr_all.append(fpr)
        tpr_all.append(tpr)

    # Macro average via interpolation
    if fpr_all:
        all_fpr = np.unique(np.concatenate(fpr_all))
        mean_tpr = np.zeros_like(all_fpr)
        for fpr_i, tpr_i in zip(fpr_all, tpr_all):
            mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
        mean_tpr /= len(fpr_all)
        macro_auc = sk_auc(all_fpr, mean_tpr)
        ax.plot(
            all_fpr, mean_tpr,
            label=f"Macro avg (AUC={macro_auc:.3f})",
            color="black", linewidth=2.5, linestyle="--",
        )

    ax.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Random")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Per-class F1 bar chart
# ---------------------------------------------------------------------------

def plot_per_class_f1_bars(
    per_class_metrics: Dict[str, Dict[str, float]],
    fold_idx: Optional[int] = None,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Horizontal bar chart of per-class F1 scores.

    Args:
        per_class_metrics: Dict as returned by
            ``evaluation.metrics.compute_per_class_metrics()``.
        fold_idx: If provided, shown in the title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    names = DISPLAY_LABELS
    f1_vals = [per_class_metrics[n]["f1"] for n in names]
    precision_vals = [per_class_metrics[n]["precision"] for n in names]
    recall_vals = [per_class_metrics[n]["recall"] for n in names]

    y = np.arange(NUM_CLASSES)
    bar_h = 0.25

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.set_style(_GRID_STYLE)

    ax.barh(y + bar_h, precision_vals, bar_h, label="Precision", color="steelblue", alpha=0.85)
    ax.barh(y, recall_vals, bar_h, label="Recall", color="coral", alpha=0.85)
    ax.barh(y - bar_h, f1_vals, bar_h, label="F1", color="mediumseagreen", alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlim([0, 1.05])
    ax.set_xlabel("Score")
    title = "Per-Class Metrics"
    if fold_idx is not None:
        title += f" — Fold {fold_idx}"
    ax.set_title(title)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(True, axis="x", alpha=0.4)

    for bar_group, vals in zip([y + bar_h, y, y - bar_h], [precision_vals, recall_vals, f1_vals]):
        for pos, val in zip(bar_group, vals):
            ax.text(val + 0.01, pos, f"{val:.2f}", va="center", fontsize=8)

    fig.tight_layout()

    if save_path is not None:
        _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Cross-fold metric summary (box plot)
# ---------------------------------------------------------------------------

def plot_fold_metric_summary(
    aggregated: Dict[str, Dict],
    metric_keys: Optional[List[str]] = None,
    title: str = "Metric Distribution Across Folds",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Box + strip chart showing a metric's distribution across K folds.

    Args:
        aggregated: Output of ``evaluation.metrics.aggregate_fold_metrics()``.
        metric_keys: Which scalar metrics to show.  Defaults to the four
            main scalars.
        title: Figure title.
        save_path: Optional save path.

    Returns:
        Matplotlib Figure.
    """
    if metric_keys is None:
        metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

    valid_keys = [k for k in metric_keys if k in aggregated and "values" in aggregated[k]]
    if not valid_keys:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig

    data = {k: aggregated[k]["values"] for k in valid_keys}
    labels = [k.replace("_", "\n") for k in valid_keys]
    values_list = [data[k] for k in valid_keys]

    fig, ax = plt.subplots(figsize=(max(6, len(valid_keys) * 2), 5))
    sns.set_style(_GRID_STYLE)

    ax.boxplot(values_list, labels=labels, patch_artist=True,
               boxprops=dict(facecolor="lightsteelblue", alpha=0.7))

    for i, vals in enumerate(values_list, start=1):
        jitter = np.random.uniform(-0.1, 0.1, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals,
                   color="navy", s=40, zorder=5, alpha=0.8)

    ax.set_ylabel("Score")
    ax.set_ylim([0, 1.05])
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.4)
    fig.tight_layout()

    if save_path is not None:
        _save(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# WandB image helper
# ---------------------------------------------------------------------------
def figure_to_wandb_image(fig: plt.Figure) -> Any:
    """Convert a Matplotlib figure to a WandB Image for logging.

    Requires ``wandb`` to be installed.

    Args:
        fig: Matplotlib Figure.

    Returns:
        ``wandb.Image`` object.
    """
    import io
    import wandb

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    return wandb.Image(buf)


# ---------------------------------------------------------------------------
# Private helper
# ---------------------------------------------------------------------------

def _save(fig: plt.Figure, path: str | Path, dpi: int = 150) -> None:
    """Save a figure, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
