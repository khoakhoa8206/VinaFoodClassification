"""The final classifier: feature projections, fusion weights and an MLP ensemble in one .npz file."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import Projection, fuse

DEFAULT_MODEL = Path("models/vinafood.npz")


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


@dataclass
class FusionModel:
    """Runs on NumPy alone and loads without pickle, so the file is safe and version-independent."""

    labels: list[str]
    names_vi: list[str]
    names_en: list[str]
    features: list[str]
    weights: list[float]
    projections: dict[str, Projection]
    mlps: list[list[np.ndarray]]  # per ensemble member: [weight1, bias1, weight2, bias2]
    threshold: float  # below this confidence the answer is "not sure"

    def predict_proba(self, features: dict[str, np.ndarray]) -> np.ndarray:
        """(N, D) raw features per block -> (N, n_classes) probabilities."""
        x = fuse([self.projections[f].transform(features[f]) for f in self.features], self.weights)
        return np.mean([softmax(np.maximum(x @ w1.T + b1, 0) @ w2.T + b2) for w1, b1, w2, b2 in self.mlps], axis=0)

    def save(self, path: Path) -> None:
        arrays = {
            "labels": np.array(self.labels),
            "names_vi": np.array(self.names_vi),
            "names_en": np.array(self.names_en),
            "features": np.array(self.features),
            "weights": np.array(self.weights),
            "threshold": np.array(self.threshold),
            "n_mlps": np.array(len(self.mlps)),
        }
        for name, projection in self.projections.items():
            arrays |= {f"{name}/{k}": v for k, v in vars(projection).items() if v is not None}
        for i, parameters in enumerate(self.mlps):
            # Half precision halves the file size without changing any test prediction.
            arrays |= {f"mlp{i}/{j}": p.astype(np.float16) for j, p in enumerate(parameters)}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL) -> "FusionModel":
        with np.load(path, allow_pickle=False) as f:
            features = f["features"].tolist()
            return cls(
                labels=f["labels"].tolist(),
                names_vi=f["names_vi"].tolist(),
                names_en=f["names_en"].tolist(),
                features=features,
                weights=f["weights"].tolist(),
                projections={
                    name: Projection(
                        **{
                            k: f[f"{name}/{k}"]
                            for k in ("mean", "scale", "pca_mean", "components")
                            if f"{name}/{k}" in f
                        }
                    )
                    for name in features
                },
                mlps=[[f[f"mlp{i}/{j}"].astype(np.float32) for j in range(4)] for i in range(int(f["n_mlps"]))],
                threshold=float(f["threshold"]),
            )
