"""CLIP and SigLIP2 image embeddings, and the scaling applied before the classifiers."""

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.preprocessing import StandardScaler

# open_clip (architecture, weights) used to extract the published features.
VLMS = {
    "clip": ("ViT-L-14-quickgelu", "openai"),
    "siglip": ("ViT-SO400M-14-SigLIP2", "webli"),
}


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def fit_scaler(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and scale of every dimension. Pass training rows only."""
    scaler = StandardScaler().fit(x_train)
    return scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32)


def standardize(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return l2_normalize((x - mean) / scale).astype(np.float32)


class ImageEncoder:
    """Frozen vision tower of one pretrained model. The text tower is dropped to save memory."""

    def __init__(self, name: str, device: str):
        arch, weights = VLMS[name]
        model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=weights)
        self.visual = model.visual.eval().to(device)
        self.device = device

    @torch.inference_mode()
    def __call__(self, img: Image.Image) -> np.ndarray:
        batch = self.preprocess(img)[None].to(self.device)
        with torch.autocast(self.device, enabled=self.device == "cuda"):
            embedding = self.visual(batch)
        return F.normalize(embedding.float(), dim=-1).cpu().numpy()[0]
