"""Run the whole study on a tiny synthetic dataset. No downloads, CPU only."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vinafood import data as data_module
from vinafood import predict as predict_module
from vinafood.classifiers import rejection_threshold, selective_scores
from vinafood.data import EMBEDDINGS, HANDCRAFTED, TrainingGallery, load_data
from vinafood.experiments import run_study
from vinafood.model import DishModel

DIMS = {"clip": 32, "siglip": 48, "color": 24, "hog": 40}
COLORS = {"banh-xeo": (240, 190, 60), "hu-tieu": (200, 170, 120), "pho": (230, 220, 200)}
PER_CLASS = {"train": 40, "val": 9, "test": 9}


def striped_photo(rng, label: str) -> Image.Image:
    """A noisy photo whose color and stripe direction depend on the dish."""
    i, size = list(COLORS).index(label), 224
    pixels = np.ones((size, size, 3)) * COLORS[label] + rng.normal(0, 25, (size, size, 3))
    pixels[(np.arange(size)[:, None] * (i + 1) + np.arange(size)[None] * (2 - i)) % 24 < 8] *= 0.5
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
    np.save(root / "images.npy", np.stack([np.asarray(p) for p in photos]))
    for name, dim in DIMS.items():
        np.save(root / f"feat_{name}.npy", np.stack([fake_embedding(p, dim) for p in photos]))
    return root


@pytest.fixture(scope="module")
def study(prep_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    return run_study(load_data(prep_dir, EMBEDDINGS + HANDCRAFTED), out, out / "model.npz", extra=True)


@pytest.fixture
def classifier(study, monkeypatch):
    monkeypatch.setattr(
        predict_module, "ImageEncoder", lambda name, device: lambda img: fake_embedding(img, DIMS[name])
    )
    return predict_module.DishClassifier(study.out / "model.npz")


def test_shipped_model_loads_with_the_current_code():
    model = DishModel.load()
    assert model.coef.shape == (103, 1152) and len(model.labels) == 103
    assert 0 < model.threshold < 1


def test_duplicates_and_conflicts_never_enter_a_split(prep_dir):
    data = load_data(prep_dir)
    assert [m.sum() for m in (data.train, data.val, data.test)] == [3 * n for n in PER_CLASS.values()]
    assert not (data.train | data.val | data.test)[-2:].any()


def test_study_writes_the_report_results(study):
    tables = {"summary", "selective_prediction", "per_class", "confusions", "complementarity", "per_source"}
    assert {f"{t}.csv" for t in tables} | {"results.png", "noodles.png", "examples.jpg", "model.npz"} <= {
        p.name for p in study.out.iterdir()
    }
    runs = pd.read_csv(study.out / "summary.csv")
    assert len(runs) == 2 * 3  # two embeddings, three classifiers
    assert runs.query("features == 'siglip' and classifier == 'logreg'").top1.item() > 0.9


def test_additional_experiments_stay_in_their_own_folder(study):
    runs = pd.read_csv(study.out / "extra" / "summary.csv")
    assert len(runs) == 8 * 3 + 3  # eight feature sets, three classifiers, late fusion, tuned MLP, ensemble
    assert "Pretrained embedding" not in set(runs.group)
    tables = {"mcnemar", "mlp_grid", "selective_prediction", "complementarity", "per_source"}
    assert {f"{t}.csv" for t in tables} <= {p.name for p in (study.out / "extra").iterdir()}


def test_saved_model_matches_training_probabilities(study):
    model = DishModel.load(study.out / "model.npz")
    probs = model.predict_proba(study.data.features["siglip"])
    np.testing.assert_allclose(probs, study.probs["siglip", "logreg"][0], atol=1e-4)


def test_rejection_threshold_answers_the_requested_share():
    probs = np.column_stack([np.linspace(0.5, 1, 101), 1 - np.linspace(0.5, 1, 101)])
    y = (np.arange(101) < 10).astype(int)  # only the ten least confident photos are wrong
    scores = selective_scores(probs, y, rejection_threshold(probs))
    assert scores["coverage"] == pytest.approx(0.9, abs=0.01)
    assert (scores["accuracy_answered"], scores["accuracy_not_sure"]) == (1, 0)


def test_classifier_recognizes_a_new_photo(classifier):
    result = classifier(striped_photo(np.random.default_rng(7), "banh-xeo"), top=2)
    assert len(result.dishes) == 2
    assert result.dishes[0][0] == "banh-xeo"


def test_gallery_returns_the_photo_itself_and_reads_remote_photos(prep_dir, classifier, monkeypatch):
    data = load_data(prep_dir)
    row = int(np.flatnonzero(data.train)[3])
    photo, name = TrainingGallery(data).nearest(classifier(Image.fromarray(np.array(data.images[row]))).embedding)[0]
    np.testing.assert_array_equal(photo, data.images[row])
    assert name == data.names[data.y[row]]

    # Same bytes when the photo comes from a range request on the .npy file instead of the local array.
    raw = (prep_dir / "images.npy").read_bytes()

    class Response(io.BytesIO):
        def __init__(self, request, timeout):
            start, end = map(int, request.get_header("Range").removeprefix("bytes=").split("-"))
            super().__init__(raw[start : end + 1])

    monkeypatch.setattr(data_module, "urlopen", Response)
    np.testing.assert_array_equal(data_module.fetch_photo(row), data.images[row])
