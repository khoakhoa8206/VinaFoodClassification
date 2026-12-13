"""Classification metrics and paired model comparison."""

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score, precision_recall_fscore_support


def topk_accuracy(probs: np.ndarray, y: np.ndarray, k: int) -> float:
    return float((np.argsort(-probs, axis=1)[:, :k] == y[:, None]).any(axis=1).mean())


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    return float(f1_score(y, pred, average="macro"))


def evaluate(probs: np.ndarray, y: np.ndarray, noodle_ids: list[int]) -> dict[str, float]:
    """Top-k accuracy, macro precision / recall / F1, and top-1 on the noodle dishes."""
    pred, noodle = probs.argmax(1), np.isin(y, noodle_ids)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {
        "top1": float((pred == y).mean()),
        "top3": topk_accuracy(probs, y, 3),
        "top5": topk_accuracy(probs, y, 5),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "noodle_top1": float((pred[noodle] == y[noodle]).mean()) if noodle.any() else float("nan"),
    }


def contingency(a: np.ndarray, b: np.ndarray) -> tuple[int, int, int, int]:
    """Counts of (both correct, only a, only b, neither) from two boolean arrays."""
    return int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())


def yule_q(a: np.ndarray, b: np.ndarray) -> float:
    """Error correlation of two models: 1 = same mistakes, lower = more complementary."""
    both, only_a, only_b, neither = contingency(a, b)
    total = both * neither + only_a * only_b
    return (both * neither - only_a * only_b) / total if total else float("nan")


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided exact McNemar test for two models scored on the same images."""
    _, only_a, only_b, _ = contingency(a, b)
    return float(binomtest(only_a, only_a + only_b, 0.5).pvalue) if only_a + only_b else 1.0
