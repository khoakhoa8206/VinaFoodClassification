"""The final classifier: logistic regression on SigLIP2 embeddings, stored in one .npz file."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import standardize

DEFAULT_MODEL = Path("models/vinafood.npz")


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class DishModel:
    """Runs on NumPy alone and loads without pickle, so the file is safe and version-independent."""

    labels: np.ndarray
    names_vi: np.ndarray
    names_en: np.ndarray
    mean: np.ndarray  # StandardScaler statistics of the training embeddings
    scale: np.ndarray
    coef: np.ndarray  # (n_classes, 1152)
    intercept: np.ndarray
    threshold: float  # below this confidence the answer is "not sure"

    def predict_proba(self, embeddings: np.ndarray) -> np.ndarray:
        """(N, 1152) SigLIP2 embeddings -> (N, n_classes) probabilities."""
        return softmax(standardize(embeddings, self.mean, self.scale) @ self.coef.T + self.intercept)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL) -> "DishModel":
        with np.load(path, allow_pickle=False) as f:
            return cls(**{name: f[name] for name in f.files})
