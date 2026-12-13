"""Load the preprocessed VNFood103 dataset (splits, labels and precomputed features)."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

HF_REPO = "VimHater/VNfood103processed"
HF_REVISION = "b3e4ca77b066618be856c484fa8423a23aa4e447"
HF_SUBDIR = "data/processed/vnfood-prep"
FEATURES = ("color", "hog", "clip", "siglip")

# Soupy noodle dishes look alike, so they are also scored as a group.
NOODLE_DISHES = {
    "pho", "hu-tieu", "bun-bo-hue", "bun-rieu", "banh-canh",
    "mi-quang", "bun-mam", "cao-lau", "banh-da-cua", "bun-cha-ca",
}  # fmt: skip


@dataclass
class FoodData:
    """One row per image; every array shares the row order of ``splits.csv``."""

    classes: list[dict]  # label, name_vi, name_en, desc_vi
    y: np.ndarray
    train: np.ndarray  # boolean masks, duplicates and conflicting labels excluded
    val: np.ndarray
    test: np.ndarray
    source: np.ndarray  # original dataset of each image
    original_split: np.ndarray  # split shipped with the raw dataset (contains leakage)
    features: dict[str, np.ndarray]
    images: np.ndarray | None  # (N, 224, 224, 3) uint8 memmap

    @property
    def names(self) -> list[str]:
        return [c["name_vi"] for c in self.classes]

    @property
    def noodle_ids(self) -> list[int]:
        return [i for i, c in enumerate(self.classes) if c["label"] in NOODLE_DISHES]


def download_data(local_dir: Path, images: bool = False) -> Path:
    """Fetch the features (about 0.8 GB), plus the image array (about 7 GB) if requested."""
    names = ["splits.csv", "classes.json", *(f"feat_{f}.npy" for f in FEATURES)]
    if images:
        names.append("images.npy")
    root = snapshot_download(
        HF_REPO,
        repo_type="dataset",
        revision=HF_REVISION,
        allow_patterns=[f"{HF_SUBDIR}/{n}" for n in names],
        local_dir=local_dir,
    )
    return Path(root) / HF_SUBDIR


def load_data(root: Path) -> FoodData:
    """Read the files produced by the preprocessing pipeline from ``root``."""
    rows = pd.read_csv(root / "splits.csv", keep_default_na=False)
    classes = sorted(json.loads((root / "classes.json").read_text(encoding="utf-8")), key=lambda c: c["id"])
    y = rows.label.map({c["label"]: i for i, c in enumerate(classes)})
    if y.isna().any():
        raise ValueError(f"labels missing from classes.json: {sorted(set(rows.label[y.isna()]))}")

    # Removed duplicates still carry a split name, so the empty reason is what marks a usable image.
    usable = rows.reason == ""
    train, val, test = ((usable & (rows.split == s)).to_numpy() for s in ("train", "val", "test"))

    features = {f: np.load(root / f"feat_{f}.npy") for f in FEATURES}
    image_file = root / "images.npy"
    images = np.load(image_file, mmap_mode="r") if image_file.exists() else None
    for name, array in {**features, "images": images}.items():
        if array is not None and len(array) != len(rows):
            raise ValueError(f"{name} has {len(array)} rows, splits.csv has {len(rows)}")

    return FoodData(
        classes=classes,
        y=y.to_numpy(dtype=int),
        train=train,
        val=val,
        test=test,
        source=rows.source.to_numpy(),
        original_split=rows.orig_split.to_numpy(),
        features=features,
        images=images,
    )
