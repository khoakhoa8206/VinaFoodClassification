"""Run the whole study on a tiny synthetic dataset. No downloads, CPU only."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vinafood import predict as predict_module
from vinafood.data import load_data
from vinafood.experiments import run_study
from vinafood.features import Projection, handcrafted_features, resize_crop
from vinafood.model import FusionModel

COLORS = {"banh-xeo": (240, 190, 60), "hu-tieu": (200, 170, 120), "pho": (230, 220, 200)}
PER_CLASS = {"train": 40, "val": 9, "test": 9}


def striped_photo(rng, label: str) -> Image.Image:
    """A noisy photo whose color and stripe direction depend on the dish."""
    h, w = rng.integers(180, 400, 2)
    i = list(COLORS).index(label)
    pixels = np.ones((h, w, 3)) * COLORS[label] + rng.normal(0, 25, (h, w, 3))
    pixels[(np.arange(h)[:, None] * (i + 1) + np.arange(w)[None] * (2 - i)) % 24 < 8] *= 0.5
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def fake_embedding(img: Image.Image, dim: int) -> np.ndarray:
    pixels = np.asarray(img.resize((4, 4)), dtype=np.float32).ravel() / 255
    v = pixels @ np.random.default_rng(dim).normal(size=(48, dim)).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture(scope="module")
def prep_dir(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("prep"), np.random.default_rng(0)
    rows, photos = [], []
    for label in COLORS:
        for split, n in PER_CLASS.items():
            for _ in range(n):
                rows.append((label, split, "", "100vnfoods", split))
                photos.append(striped_photo(rng, label))
    # Removed images: a duplicate that still carries a split name, and a label conflict.
    rows += [("pho", "train", "dup", "100vnfoods", "test"), ("hu-tieu", "", "conflict", "100vnfoods", "test")]
    photos += [photos[-1], photos[-1]]

    columns = ["label", "split", "reason", "source", "orig_split"]
    pd.DataFrame(rows, columns=columns).to_csv(root / "splits.csv", index=False)
    classes = [{"id": i, "label": c, "name_vi": c, "name_en": c, "desc_vi": ""} for i, c in enumerate(sorted(COLORS))]
    (root / "classes.json").write_text(json.dumps(classes), encoding="utf-8")
    thumbs = [resize_crop(p, 224) for p in photos]
    handcrafted = [handcrafted_features(p) for p in photos]
    np.save(root / "images.npy", np.stack([np.asarray(t) for t in thumbs]))
    for name in ("color", "hog"):
        np.save(root / f"feat_{name}.npy", np.stack([f[name] for f in handcrafted]))
    for name, dim in (("clip", 32), ("siglip", 48)):
        np.save(root / f"feat_{name}.npy", np.stack([fake_embedding(t, dim) for t in thumbs]))
    return root


@pytest.fixture(scope="module")
def study(prep_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    return run_study(load_data(prep_dir), out, out / "model.npz")


def test_duplicates_and_conflicts_never_enter_a_split(prep_dir):
    data = load_data(prep_dir)
    assert [m.sum() for m in (data.train, data.val, data.test)] == [3 * n for n in PER_CLASS.values()]
    assert not (data.train | data.val | data.test)[-2:].any()


def test_handcrafted_features_are_stable_on_preprocessed_images(prep_dir):
    data = load_data(prep_dir)
    for name, value in handcrafted_features(Image.fromarray(np.array(data.images[0]))).items():
        np.testing.assert_allclose(value, data.features[name][0], atol=1e-6)


def test_projection_returns_unit_vectors():
    x = np.random.default_rng(0).normal(size=(50, 20)).astype(np.float32)
    z = Projection.fit(x, 5, seed=0).transform(x)
    assert z.shape == (50, 5)
    np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1, rtol=1e-5)


def test_study_writes_results(study):
    expected = {
        "all_runs.csv", "complementarity.csv", "mcnemar.csv", "per_class.csv", "per_source.csv",
        "selective_prediction.csv", "summary.csv", "summary.png", "noodles.png", "examples.png", "model.npz",
    }  # fmt: skip
    assert expected <= {p.name for p in study.out.iterdir()}
    runs = pd.DataFrame(study.rows)
    assert len(runs) == 10 * 3 + 2  # ten feature sets, three classifiers, late fusion, final ensemble
    assert runs[runs.classifier == "mlp_ensemble"].top1.item() > 0.9


def test_saved_model_matches_training_probabilities(study):
    model = FusionModel.load(study.out / "model.npz")
    expected = study.probs["+".join(model.features), "mlp_ensemble"][0]
    np.testing.assert_allclose(model.predict_proba(study.data.features), expected, atol=5e-3)


def test_classifier_recognizes_a_new_photo(study, monkeypatch):
    class FakeEncoder:
        def __init__(self, name, device):
            self.dim = {"clip": 32, "siglip": 48}[name]

        def __call__(self, img):
            return fake_embedding(resize_crop(img, 224), self.dim)

    monkeypatch.setattr(predict_module, "ImageEncoder", FakeEncoder)
    classify = predict_module.DishClassifier(study.out / "model.npz")
    result = classify(striped_photo(np.random.default_rng(7), "banh-xeo"), top=2)
    assert len(result.dishes) == 2
    assert result.dishes[0][0] == "banh-xeo"
