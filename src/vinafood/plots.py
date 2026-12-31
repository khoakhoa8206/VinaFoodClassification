"""Figures for the result summary."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import FoodData

INK, MUTED, GRID = "#1f2933", "#66717d", "#e4e7eb"
HIGHLIGHT, NEUTRAL = "#2a78d6", "#b8c0c9"
FEATURE_NAMES = {
    "color": "HSV", "hog": "HOG", "clip": "CLIP", "siglip": "SigLIP2", "pixels": "CNN from scratch",
    "resnet50": "ResNet-50 (fine-tuned)", "efficientnet_b0": "EfficientNet-B0 (fine-tuned)",
    "vit_b_16": "ViT-B/16 (fine-tuned)",
}  # fmt: skip
CLASSIFIER_NAMES = {
    "knn": ", KNN", "logreg": ", LogReg", "mlp": ", MLP", "late_logreg": ", late fusion",
    "mlp_tuned": ", tuned MLP", "mlp_ensemble": ", MLP ensemble",
}  # fmt: skip


def plot_summary(runs: pd.DataFrame, final: tuple[str, str], path: Path) -> None:
    """Top-1 accuracy of every run, one bar each, with the final model highlighted."""
    runs = runs.sort_values("top1", kind="stable")
    labels = [
        " + ".join(FEATURE_NAMES.get(f, f) for f in features.split("+")) + CLASSIFIER_NAMES.get(classifier, "")
        for features, classifier in zip(runs.features, runs.classifier, strict=True)
    ]
    is_final = (runs.features == final[0]) & (runs.classifier == final[1])
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(runs) + 0.8))
    ax.barh(range(len(runs)), runs.top1 * 100, color=np.where(is_final, HIGHLIGHT, NEUTRAL), height=0.66)
    ax.set_yticks(range(len(runs)), labels, color=INK)
    for i, (top1, bold) in enumerate(zip(runs.top1, is_final, strict=True)):
        ax.text(top1 * 100 + 0.8, i, f"{top1:.1%}", va="center", color=INK, weight="bold" if bold else "normal")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Top-1 accuracy on the test set (%)", color=MUTED)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_noodle_confusion(probs: np.ndarray, y: np.ndarray, names: list[str], ids: list[int], path: Path) -> None:
    """Row-normalized confusion matrix of the noodle dishes; other predictions share one column."""
    if not ids:
        return
    pred = probs.argmax(1)
    matrix = np.array([[np.mean(pred[y == r] == c) for c in ids] for r in ids])
    matrix = np.column_stack([matrix, 1 - matrix.sum(1)])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(matrix):
        if value >= 0.005:
            color = "white" if value > 0.5 else INK
            ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=8, color=color)
    ticks = [names[i] for i in ids]
    ax.set_xticks(range(len(ids) + 1), [*ticks, "other dish"], rotation=45, ha="right")
    ax.set_yticks(range(len(ids)), ticks)
    ax.set(xlabel="Predicted", ylabel="Actual")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_fixed_examples(data: FoodData, before: np.ndarray, after: np.ndarray, path: Path, n: int = 8) -> None:
    """Test photos that CLIP alone gets wrong and the final model gets right."""
    test = np.flatnonzero(data.test)
    fixed = test[(before[test].argmax(1) != data.y[test]) & (after[test].argmax(1) == data.y[test])]
    chosen = np.random.default_rng(42).choice(fixed, min(n, len(fixed)), replace=False)
    fig, axes = plt.subplots(2, n // 2, figsize=(n * 1.3, 5.9), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, chosen, strict=False):
        ax.imshow(data.images[i])
        ax.set_title(f"{data.names[data.y[i]]}\nCLIP: {data.names[before[i].argmax()]}", fontsize=9)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
