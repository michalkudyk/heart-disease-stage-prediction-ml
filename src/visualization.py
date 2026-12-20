"""Save presentation figures without opening interactive windows."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import ConfusionMatrixDisplay

NAVY = "#153452"
TEAL = "#007F79"
GOLD = "#CC641F"


def save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.22)


def distribution(y: pd.Series, labels: list[str], path: Path) -> None:
    counts = y.value_counts().sort_index()
    fig = Figure(figsize=(6, 3.6))
    ax = fig.subplots()
    bars = ax.bar(
        labels,
        counts,
        width=0.63,
        color=[NAVY, TEAL, GOLD]
        if len(labels) == 3
        else [NAVY, TEAL, TEAL, GOLD, GOLD],
    )
    ax.bar_label(bars, padding=4, fontweight="bold")
    ax.set(
        title=f"Cleveland • {len(labels)} target classes",
        ylabel="Records",
        ylim=(0, counts.max() * 1.18),
    )
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, path)


def correlation(X: pd.DataFrame, path: Path) -> None:
    corr = X.corr()
    fig = Figure(figsize=(10, 8))
    ax = fig.subplots()
    im = ax.imshow(corr, cmap="RdBu", vmin=-1, vmax=1)
    ticks = range(len(corr))
    ax.set_xticks(ticks, corr.columns, rotation=45, ha="right")
    ax.set_yticks(ticks, corr.columns)
    for (i, j), v in np.ndenumerate(corr.values):
        ax.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if abs(v) > 0.56 else NAVY,
        )
    ax.set_title("Feature correlations • Pearson r", pad=16)
    fig.colorbar(im, ax=ax, shrink=0.75)
    save(fig, path)


def confusion(
    y: pd.Series, pred: np.ndarray, labels: list[str], title: str, path: Path
) -> None:
    fig = Figure(figsize=(5, 4))
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y,
        pred,
        labels=range(len(labels)),
        display_labels=labels,
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )
    ax.set_title(title, pad=14)
    save(fig, path)
