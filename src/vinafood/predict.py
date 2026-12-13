"""Classify new photos with the trained fusion model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .features import VLMS, ImageEncoder, handcrafted_features
from .model import DEFAULT_MODEL, FusionModel


@dataclass
class Prediction:
    dishes: list[tuple[str, str, float]]  # (Vietnamese name, English name, probability), best first
    confident: bool


class DishClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL, device: str | None = None):
        self.model = FusionModel.load(model_path)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoders = {f: ImageEncoder(f, device) for f in self.model.features if f in VLMS}

    def __call__(self, img: Image.Image, top: int = 5) -> Prediction:
        img = ImageOps.exif_transpose(img).convert("RGB")
        features = handcrafted_features(img) | {name: encode(img) for name, encode in self.encoders.items()}
        probs = self.model.predict_proba({name: f[None] for name, f in features.items()})[0]
        order = np.argsort(-probs)[:top]
        return Prediction(
            dishes=[(self.model.names_vi[i], self.model.names_en[i], float(probs[i])) for i in order],
            confident=bool(probs.max() >= self.model.threshold),
        )
