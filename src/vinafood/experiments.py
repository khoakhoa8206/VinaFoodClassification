"""Run the experiments of the report. Writes the result tables, the figures and the final model."""

import itertools
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from . import plots
from .classifiers import SEEDS, fit_best, fit_knn, fit_logreg, fit_mlp, rejection_threshold, selective_scores
from .cnn import (
    HALF_STATS,
    IMAGENET_NETS,
    IMAGENET_STATS,
    imagenet_net,
    make_transforms,
    scratch_cnn,
    train_network,
)
from .data import EMBEDDINGS, FoodData
from .features import fit_scaler, standardize
from .metrics import contingency, evaluate, macro_f1, yule_q
from .model import DishModel

FINAL = ("siglip", "logreg")  # best validation macro-F1 of the pretrained embeddings


class Study:
    """Trains classifiers on the shared split and collects one result row per (features, classifier)."""

    def __init__(self, data: FoodData, out: Path):
        self.data, self.out = data, out
        self.rows: list[dict] = []
        self.probs: dict[tuple[str, str], list[np.ndarray]] = {}  # one array per seed
        self.models: dict[tuple[str, str], object] = {}
        out.mkdir(parents=True, exist_ok=True)

    def record(self, group: str, features: str, classifier: str, probs: list[np.ndarray], params: str = "") -> None:
        """Score on test (mean and std over seeds) and save after every row."""
        y, val, test = self.data.y, self.data.val, self.data.test
        scores = pd.DataFrame([evaluate(p[test], y[test], self.data.noodle_ids) for p in probs])
        row = {
            "group": group,
            "features": features,
            "classifier": classifier,
            "params": params,
            "n_seeds": len(probs),
            "val_f1": float(np.mean([macro_f1(y[val], p[val].argmax(1)) for p in probs])),
            **scores.mean().to_dict(),
        }
        if len(probs) > 1:
            row |= scores.std(ddof=0).add_suffix("_std").to_dict()
        self.rows.append(row)
        self.probs[features, classifier] = probs
        self.save("summary", self.rows)
        print(f"{features:<24}{classifier:<14} top-1 {row['top1']:.4f}  macro-F1 {row['f1']:.4f}  {params}")

    def run(self, group: str, features: str, x: np.ndarray, note: str = "") -> None:
        """Train KNN, logistic regression and MLP on one feature matrix."""
        for classifier, fit in (("knn", fit_knn), ("logreg", fit_logreg)):
            params, model = fit(x, self.data)
            self.models[features, classifier] = model
            self.record(group, features, classifier, [model.predict_proba(x)], params + note)
        probs = [fit_mlp(x, self.data, seed)[1] for seed in SEEDS]
        self.record(group, features, "mlp", probs, "hidden=512 dropout=0.3" + note)

    def correct(self, key: tuple[str, str]) -> np.ndarray:
        test = self.data.test
        return self.probs[key][0][test].argmax(1) == self.data.y[test]

    def save(self, name: str, rows) -> pd.DataFrame:
        table = pd.DataFrame(rows)
        table.to_csv(self.out / f"{name}.csv", index=False)
        return table

    def save_error_overlap(self, pairs: Iterable[tuple[str, str]]) -> None:
        """How often two feature sets fail on different photos. ``oracle`` always picks the right one."""
        rows = []
        for a, b in pairs:
            hit_a, hit_b = self.correct((a, "logreg")), self.correct((b, "logreg"))
            both, only_a, only_b, neither = contingency(hit_a, hit_b)
            rows.append(
                {
                    "a": a, "b": b, "acc_a": hit_a.mean(), "acc_b": hit_b.mean(),
                    "both_correct": both, "only_a_correct": only_a, "only_b_correct": only_b, "both_wrong": neither,
                    "oracle": 1 - neither / len(hit_a), "yule_q": yule_q(hit_a, hit_b),
                }
            )  # fmt: skip
        self.save("complementarity", rows)

    def save_per_source(self, matrices: dict[str, np.ndarray]) -> None:
        """Train and test logistic regression inside each source, with our split and the leaky original one."""
        data, rows = self.data, []
        splits = {
            "deduplicated": (data.train, data.val, data.test),
            "original": tuple(data.original_split == s for s in ("train", "val", "test")),
        }
        # ponytail: scaling stays fitted on the full training set; refit per source for a stricter protocol
        for source, (split, masks) in itertools.product(sorted(set(data.source)), splits.items()):
            train, val, test = (m & (data.source == source) for m in masks)
            labels = np.unique(data.y[train])
            val, test = (m & np.isin(data.y, labels) for m in (val, test))
            if len(labels) < 2 or not val.any() or not test.any():
                continue
            for features, x in matrices.items():
                candidates = {c: LogisticRegression(C=c, max_iter=2000) for c in (1, 10, 100)}
                c, model = fit_best(candidates, x, data.y, train, val)
                pred = model.predict(x[test])
                rows.append(
                    {
                        "source": source, "split": split, "features": features, "n_classes": len(labels),
                        "n_train": train.sum(), "n_test": test.sum(), "C": c,
                        "top1": (pred == data.y[test]).mean(), "f1": macro_f1(data.y[test], pred),
                    }
                )  # fmt: skip
        self.save("per_source", rows)


def run_scratch_cnn(study: Study) -> None:
    """Model 1: the reference without pretraining."""
    data, n = study.data, len(study.data.classes)
    transforms = make_transforms(128, HALF_STATS)
    probs = [train_network(lambda: scratch_cnn(n), data, s, transforms, epochs=30, lr=1e-3) for s in SEEDS]
    study.record("CNN from scratch", "pixels", "cnn", probs, "4 conv blocks, 128 px, 30 epochs")


def run_imagenet(study: Study) -> None:
    """Check: fine-tune whole ImageNet networks on the same split."""
    data, n = study.data, len(study.data.classes)
    transforms = make_transforms(224, IMAGENET_STATS)
    for name in IMAGENET_NETS:
        probs = train_network(
            lambda name=name: imagenet_net(name, n),
            data,
            SEEDS[0],
            transforms,
            epochs=8,
            lr=1e-4,
            weight_decay=0.05,
        )
        study.record("ImageNet fine-tuning", name, "finetune", [probs], "224 px, 8 epochs")


def save_final_report(study: Study, probs: np.ndarray) -> float:
    """Pick the "not sure" threshold on val, then write the detailed test results of the final model."""
    data, names = study.data, np.array(study.data.names)
    threshold = rejection_threshold(probs[data.val])
    y, test_probs = data.y[data.test], probs[data.test]
    pred, ids = test_probs.argmax(1), range(len(names))
    study.save("selective_prediction", [selective_scores(test_probs, y, threshold)])

    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=ids, average=None, zero_division=0)
    per_class = {"label": [c["label"] for c in data.classes], "name_vi": names}
    per_class |= {"precision": precision, "recall": recall, "f1": f1, "n_test": support}
    study.save("per_class", pd.DataFrame(per_class).sort_values("f1"))

    matrix = confusion_matrix(y, pred, labels=ids)
    a, b = np.triu_indices(len(names), 1)
    confusions = pd.DataFrame(
        {"dish_a": names[a], "dish_b": names[b], "a_predicted_as_b": matrix[a, b], "b_predicted_as_a": matrix[b, a]}
    )
    confusions["total"] = confusions.a_predicted_as_b + confusions.b_predicted_as_a
    study.save("confusions", confusions.sort_values("total", ascending=False, kind="stable").head(10))
    return threshold


def save_final_model(
    study: Study,
    classifier: LogisticRegression,
    probs: np.ndarray,
    scaler: tuple[np.ndarray, np.ndarray],
    path: Path,
) -> DishModel:
    """Write the detailed results of the final model and the single file that the demo loads."""
    classes, (mean, scale) = study.data.classes, scaler
    model = DishModel(
        labels=np.array([c["label"] for c in classes]),
        names_vi=np.array(study.data.names),
        names_en=np.array([c["name_en"] for c in classes]),
        mean=mean,
        scale=scale,
        coef=classifier.coef_.astype(np.float32),
        intercept=classifier.intercept_.astype(np.float32),
        threshold=save_final_report(study, probs),
    )
    model.save(path)
    return model


def run_study(
    data: FoodData, out: Path, model_path: Path, baselines: bool = False, extra: bool = False, zero_shot: bool = False
) -> Study:
    if baselines and data.images is None:
        raise FileNotFoundError("images.npy is required for the CNN baselines")
    study = Study(data, out)
    if baselines:
        run_scratch_cnn(study)
    scalers = {f: fit_scaler(data.features[f][data.train]) for f in EMBEDDINGS}
    matrices = {f: standardize(data.features[f], *scalers[f]) for f in EMBEDDINGS}
    for features, x in matrices.items():
        study.run("Pretrained embedding", features, x)
    if baselines:
        run_imagenet(study)

    final, clip = study.probs[FINAL][0], study.probs["clip", "logreg"][0]
    save_final_model(study, study.models[FINAL], final, scalers["siglip"], model_path)
    study.save_error_overlap([("clip", "siglip")])
    study.save_per_source(matrices)

    plots.plot_summary(pd.DataFrame(study.rows), FINAL, out / "results.png")
    plots.plot_noodle_confusion(final[data.test], data.y[data.test], data.names, data.noodle_ids, out / "noodles.png")
    if data.images is not None:
        plots.plot_fixed_examples(data, clip, final, out / "examples.jpg")

    if extra or zero_shot:
        from .extra import run_fusion, run_zero_shot

        if extra:
            run_fusion(study, matrices)
        if zero_shot:
            run_zero_shot(study)
    return study
