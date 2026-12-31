"""Classify new photos with the final model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from .features import ImageEncoder
from .model import DEFAULT_MODEL, DishModel


@dataclass
class Prediction:
    dishes: list[tuple[str, str, float]]  # (Vietnamese name, English name, probability), best first
    confident: bool
    embedding: np.ndarray


class DishClassifier:
    def __init__(self, model_path: Path = DEFAULT_MODEL, device: str | None = None):
        self.model = DishModel.load(model_path)
        self.encode = ImageEncoder("siglip", device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def __call__(self, img: Image.Image, top: int = 5) -> Prediction:
        embedding = self.encode(ImageOps.exif_transpose(img).convert("RGB"))
        probs = self.model.predict_proba(embedding[None])[0]
        return Prediction(
            dishes=[
                (str(self.model.names_vi[i]), str(self.model.names_en[i]), float(probs[i]))
                for i in np.argsort(-probs)[:top]
            ],
            confident=bool(probs.max() >= self.model.threshold),
            embedding=embedding,
        )
