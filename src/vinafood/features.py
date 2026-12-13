"""Image features: HSV histogram, HOG, and CLIP / SigLIP2 embeddings."""

from dataclasses import dataclass

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# open_clip (architecture, weights) used to extract the published features.
VLMS = {
    "clip": ("ViT-L-14-quickgelu", "openai"),
    "siglip": ("ViT-SO400M-14-SigLIP2", "webli"),
}
PCA_DIMS = {"color": 128, "hog": 256}


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-12)


def resize_crop(img: Image.Image, size: int) -> Image.Image:
    """Scale the short side to ``size`` (bicubic), then center-crop a square."""
    w, h = img.size
    scale = size / min(w, h)
    w, h = max(size, round(w * scale)), max(size, round(h * scale))
    left, top = (w - size) // 2, (h - size) // 2
    return img.resize((w, h), Image.Resampling.BICUBIC).crop((left, top, left + size, top + size))


def handcrafted_features(img: Image.Image) -> dict[str, np.ndarray]:
    """Return the 256-d HSV histogram and the 1764-d HOG descriptor of an RGB image.

    Must stay identical to ``pipeline/features.py`` of VimHater/VNDishClassification
    (MIT, see preprocessing/LICENSE), which produced the features the classifier was trained on.
    """
    thumb = resize_crop(img, 224)
    hsv = np.asarray(thumb.convert("HSV")).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=(16, 4, 4), range=((0, 256),) * 3)
    gray = thumb.convert("L").resize((128, 128), Image.Resampling.BICUBIC)
    descriptor = hog(
        np.asarray(gray, dtype=np.float32) / 255.0,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )
    return {"color": (hist.ravel() / hist.sum()).astype(np.float32), "hog": descriptor.astype(np.float32)}


class ImageEncoder:
    """Vision tower of one VLM. The text tower is dropped so both encoders fit on a 6 GB GPU."""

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


@torch.inference_mode()
def encode_texts(name: str, prompt_sets: list[list[str]], device: str) -> tuple[list[np.ndarray], float]:
    """Encode several lists of prompts with one VLM. Returns the embeddings and the logit scale."""
    arch, weights = VLMS[name]
    model = open_clip.create_model_and_transforms(arch, pretrained=weights, device=device)[0].eval()
    tokenizer = open_clip.get_tokenizer(arch)
    embeddings = [
        F.normalize(model.encode_text(tokenizer(prompts).to(device)).float(), dim=-1).cpu().numpy()
        for prompts in prompt_sets
    ]
    return embeddings, model.logit_scale.exp().item()


@dataclass
class Projection:
    """Standardize -> optional PCA -> L2 normalization, stored as plain arrays."""

    mean: np.ndarray
    scale: np.ndarray
    pca_mean: np.ndarray | None = None
    components: np.ndarray | None = None

    @classmethod
    def fit(cls, x: np.ndarray, n_components: int | None, seed: int) -> "Projection":
        scaler = StandardScaler().fit(x)
        mean, scale = scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32)
        if n_components is None:
            return cls(mean, scale)
        z = scaler.transform(x)
        pca = PCA(min(n_components, *z.shape), random_state=seed).fit(z)
        return cls(mean, scale, pca.mean_.astype(np.float32), pca.components_.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mean) / self.scale
        if self.components is not None:
            z = (z - self.pca_mean) @ self.components.T
        return l2_normalize(z)


def fuse(blocks: list[np.ndarray], weights: list[float]) -> np.ndarray:
    """Early fusion: concatenate L2-normalized blocks, each scaled by its weight."""
    return np.hstack([w * b for b, w in zip(blocks, weights, strict=True)]).astype(np.float32)
