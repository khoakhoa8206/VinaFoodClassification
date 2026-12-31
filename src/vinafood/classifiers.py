"""KNN, logistic regression, MLP and the "not sure" threshold. Everything is selected on validation."""

import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from torch import nn

from .data import FoodData
from .metrics import macro_f1

SEEDS = (42, 43, 44)
KNN_K = (1, 3, 5, 10, 20)
LOGREG_C = (0.1, 1, 10, 100)  # inputs are L2-normalized, so weak regularization works best
COVERAGE = 0.9  # share of validation photos that get an answer instead of "not sure"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def fit_best(candidates: dict, x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray):
    """Fit each {name: estimator} on train and return the (name, estimator) with the best val macro-F1."""
    x_train, y_train = x[train], y[train]
    scores = {name: macro_f1(y[val], model.fit(x_train, y_train).predict(x[val])) for name, model in candidates.items()}
    best = max(scores, key=scores.get)
    return best, candidates[best]


def fit_knn(x: np.ndarray, data: FoodData) -> tuple[str, KNeighborsClassifier]:
    models = {f"k={k}": KNeighborsClassifier(k, metric="cosine", weights="distance", n_jobs=-1) for k in KNN_K}
    return fit_best(models, x, data.y, data.train, data.val)


def fit_logreg(x: np.ndarray, data: FoodData) -> tuple[str, LogisticRegression]:
    models = {f"C={c}": LogisticRegression(C=c, max_iter=2000) for c in LOGREG_C}
    return fit_best(models, x, data.y, data.train, data.val)


def fit_mlp(
    x: np.ndarray,
    data: FoodData,
    seed: int,
    hidden: int = 512,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 256,
) -> tuple[nn.Sequential, np.ndarray]:
    """Train a two-layer MLP with early stopping on val loss. Returns the model and all probabilities."""
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs, labels = torch.tensor(x, device=device), torch.tensor(data.y, device=device)
    train = torch.tensor(np.flatnonzero(data.train), device=device)
    val = torch.tensor(np.flatnonzero(data.val), device=device)

    model = nn.Sequential(
        nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, len(data.classes))
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator(device=device).manual_seed(seed)

    best_loss, best_state, stale_epochs = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        order = train[torch.randperm(len(train), device=device, generator=generator)]
        for batch in order.split(batch_size):
            loss = F.cross_entropy(model(inputs[batch]), labels[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = F.cross_entropy(model(inputs[val]), labels[val]).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, stale_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        probs = F.softmax(model(inputs), dim=-1).cpu().numpy()
    return model, probs


def rejection_threshold(probs_val: np.ndarray) -> float:
    """Confidence that lets the model answer a ``COVERAGE`` share of the validation photos."""
    return float(np.quantile(probs_val.max(1), 1 - COVERAGE))


def selective_scores(probs: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, float]:
    """Share of photos that get an answer, and accuracy on the answered and on the rejected ones."""
    hit, answered = probs.argmax(1) == y, probs.max(1) >= threshold
    return {
        "threshold": threshold,
        "coverage": float(answered.mean()),
        "accuracy_answered": float(hit[answered].mean()) if answered.any() else float("nan"),
        "accuracy_not_sure": float(hit[~answered].mean()) if (~answered).any() else float("nan"),
    }
