"""Run the study: single features, fusion, baselines and statistical tests. Writes CSVs, figures, model."""

import itertools
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from tqdm import tqdm

from . import plots
from .classifiers import SEEDS, fit_best, fit_knn, fit_logreg, fit_mlp
from .cnn import (
    HALF_STATS,
    IMAGENET_NETS,
    IMAGENET_STATS,
    imagenet_net,
    make_transforms,
    scratch_cnn,
    train_network,
)
from .data import FoodData
from .features import PCA_DIMS, VLMS, Projection, encode_texts, fuse
from .metrics import contingency, evaluate, macro_f1, mcnemar_p, yule_q
from .model import FusionModel, softmax

FUSION_SETS = (
    ("color", "hog"),
    ("clip", "hog"),
    ("clip", "hog", "color"),
    ("siglip", "hog", "color"),
    ("clip", "siglip"),
    ("clip", "siglip", "hog", "color"),
)
# Each pair differs in exactly one factor, so a significant test can be attributed to it.
MCNEMAR_PAIRS = (
    (("clip+hog+color", "logreg"), ("clip", "logreg")),
    (("clip+hog+color", "mlp"), ("clip", "mlp")),
    (("siglip+hog+color", "mlp"), ("siglip", "mlp")),
    (("clip+siglip+hog+color", "mlp"), ("clip+siglip", "mlp")),
    (("clip+siglip", "mlp"), ("siglip", "mlp")),
    (("clip+hog+color", "mlp"), ("clip+hog+color", "logreg")),
)
HANDCRAFTED_WEIGHTS = (0.25, 0.5, 1.0)
MLP_GRID = {"hidden": (512, 1024), "dropout": (0.3, 0.5), "lr": (1e-3, 3e-4), "weight_decay": (1e-4, 1e-3)}
COVERAGE = 0.9  # share of validation photos that get an answer instead of "not sure"


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


PROMPTS = {
    "vi": lambda c: f"ảnh món {c['name_vi']}",
    "vi_no_accents": lambda c: strip_accents(f"ảnh món {c['name_vi']}"),
    "en": lambda c: f"a photo of {c['name_en']}, a type of Vietnamese food.",
    "vi_description": lambda c: f"ảnh món {c['name_vi']}: {c['desc_vi']}",
}


class Study:
    """Caches preprocessed blocks and collects one result row per (features, classifier)."""

    def __init__(self, data: FoodData, out: Path):
        self.data, self.out = data, out
        self.rows: list[dict] = []
        self.probs: dict[tuple[str, str], list[np.ndarray]] = {}  # one array per seed
        self.projections: dict[str, Projection] = {}
        self.blocks: dict[str, np.ndarray] = {}
        self.weights: dict[tuple[str, ...], list[float]] = {}
        out.mkdir(parents=True, exist_ok=True)

    def block(self, name: str) -> np.ndarray:
        if name not in self.blocks:
            x = self.data.features[name]
            projection = Projection.fit(x[self.data.train], PCA_DIMS.get(name), SEEDS[0])
            self.projections[name] = projection
            self.blocks[name] = projection.transform(x).astype(np.float32)
        return self.blocks[name]

    def fused(self, features: tuple[str, ...]) -> np.ndarray:
        """Fused matrix. Embeddings have weight 1; handcrafted weights are picked by val macro-F1."""
        blocks = [self.block(f) for f in features]
        if features not in self.weights:
            choices = [(1.0,) if f in VLMS else HANDCRAFTED_WEIGHTS for f in features]
            if not set(features) & set(VLMS):
                choices[0] = (1.0,)  # only relative weights matter
            options = list(itertools.product(*choices))
            best_score = -1.0
            for weights in options if len(options) > 1 else []:
                x = fuse(blocks, weights)
                model = LogisticRegression(C=10, max_iter=1000).fit(x[self.data.train], self.data.y[self.data.train])
                score = macro_f1(self.data.y[self.data.val], model.predict(x[self.data.val]))
                if score > best_score:
                    best_score, self.weights[features] = score, list(weights)
            self.weights.setdefault(features, list(options[0]))
        return fuse(blocks, self.weights[features])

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
        self.save("all_runs", self.rows)
        print(f"{features:<24}{classifier:<14} top-1 {row['top1']:.4f}  macro-F1 {row['f1']:.4f}  {params}")

    def run(self, group: str, features: tuple[str, ...]) -> None:
        """Train all three classifiers on one feature set."""
        x, key = self.fused(features), "+".join(features)
        suffix = f" w={self.weights[features]}" if len(features) > 1 else ""
        for classifier, fit in (("knn", fit_knn), ("logreg", fit_logreg)):
            probs, params = fit(x, self.data)
            self.record(group, key, classifier, [probs], params + suffix)
        self.record(group, key, "mlp", [fit_mlp(x, self.data, s)[1] for s in SEEDS], "hidden=512 dropout=0.3" + suffix)

    def correct(self, key: tuple[str, str]) -> np.ndarray:
        test = self.data.test
        return self.probs[key][0][test].argmax(1) == self.data.y[test]

    def save(self, name: str, rows) -> pd.DataFrame:
        table = pd.DataFrame(rows)
        table.to_csv(self.out / f"{name}.csv", index=False)
        return table


def run_zero_shot(study: Study) -> None:
    """Match test images to dish names without any training."""
    data, rows = study.data, []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for vlm in VLMS:
        prompts = [[make(c) for c in data.classes] for make in PROMPTS.values()]
        embeddings, scale = encode_texts(vlm, prompts, device)
        for prompt, text in zip(PROMPTS, embeddings, strict=True):
            probs = softmax(scale * data.features[vlm][data.test] @ text.T)
            rows.append({"model": vlm, "prompt": prompt, **evaluate(probs, data.y[data.test], data.noodle_ids)})
    print(study.save("zero_shot", rows).round(4).to_string(index=False))


def run_baselines(study: Study) -> None:
    """Networks trained end to end on the same split."""
    data, n = study.data, len(study.data.classes)
    if data.images is None:
        raise FileNotFoundError("images.npy is required for the CNN baselines")
    small = make_transforms(128, HALF_STATS)
    probs = [train_network(lambda: scratch_cnn(n), data, s, small, epochs=30, lr=1e-3) for s in SEEDS]
    study.record("CNN from scratch", "pixels", "cnn", probs, "4 conv blocks, 128 px, 30 epochs")
    large = make_transforms(224, IMAGENET_STATS)
    for name in IMAGENET_NETS:
        probs = train_network(
            lambda name=name: imagenet_net(name, n),
            data,
            SEEDS[0],
            large,
            epochs=8,
            lr=1e-4,
            weight_decay=0.05,
        )
        study.record("ImageNet fine-tuning", name, "finetune", [probs], "224 px, 8 epochs")


def run_late_fusion(study: Study) -> None:
    """Control: average class probabilities instead of concatenating features."""
    y, val = study.data.y, study.data.val
    clip, hog, color = (study.probs[f, "logreg"][0] for f in ("clip", "hog", "color"))
    mixes = {
        (wh, wc): (clip + wh * hog + wc * color) / (1 + wh + wc)
        for wh, wc in itertools.product((0, 0.5, 1, 2), repeat=2)
    }
    best = max(mixes, key=lambda w: macro_f1(y[val], mixes[w][val].argmax(1)))
    study.record("Fusion", "clip+hog+color", "late_logreg", [mixes[best]], f"w_hog={best[0]} w_color={best[1]}")


def compare_models(study: Study, best_fused: tuple[str, str], best_single: tuple[str, str]) -> None:
    """Error overlap between features, and McNemar tests for each fusion claim."""
    rows = []
    for a, b in (("hog", "clip"), ("color", "clip"), ("hog", "color"), ("clip", "siglip")):
        hit_a, hit_b = study.correct((a, "logreg")), study.correct((b, "logreg"))
        both, only_a, only_b, neither = contingency(hit_a, hit_b)
        rows.append(
            {
                "a": a, "b": b, "acc_a": hit_a.mean(), "acc_b": hit_b.mean(),
                "both_correct": both, "only_a_correct": only_a, "only_b_correct": only_b, "both_wrong": neither,
                "oracle": 1 - neither / len(hit_a), "yule_q": yule_q(hit_a, hit_b),
            }
        )  # fmt: skip
    study.save("complementarity", rows)

    rows = []
    for a, b in (*MCNEMAR_PAIRS, (best_fused, best_single)):
        hit_a, hit_b = study.correct(a), study.correct(b)
        _, only_a, only_b, _ = contingency(hit_a, hit_b)
        p = mcnemar_p(hit_a, hit_b)
        rows.append(
            {
                "a": "/".join(a), "b": "/".join(b), "acc_a": hit_a.mean(), "acc_b": hit_b.mean(),
                "only_a_correct": only_a, "only_b_correct": only_b, "p_value": p, "significant": p < 0.05,
            }
        )  # fmt: skip
    print(study.save("mcnemar", rows).round(4).to_string(index=False))


def tune_mlp(study: Study, features: str) -> dict:
    """Grid-search the MLP on validation and return the best hyperparameters."""
    x, rows = study.fused(tuple(features.split("+"))), []
    for values in tqdm(list(itertools.product(*MLP_GRID.values())), desc="MLP grid"):
        params = dict(zip(MLP_GRID, values, strict=True))
        _, probs = fit_mlp(x, study.data, SEEDS[0], **params)
        score = macro_f1(study.data.y[study.data.val], probs[study.data.val].argmax(1))
        rows.append({"features": features, **params, "val_f1": score})
    study.save("mlp_grid", rows)
    best = max(rows, key=lambda r: r["val_f1"])
    return {k: best[k] for k in MLP_GRID}


def build_final_model(study: Study, features: str, params: dict) -> FusionModel:
    """Train the MLP ensemble, pick the confidence threshold on val, and report test results."""
    data, key = study.data, tuple(features.split("+"))
    x = study.fused(key)
    nets, probs = zip(*(fit_mlp(x, data, s, **params) for s in SEEDS), strict=True)
    ensemble = np.mean(probs, axis=0)
    description = " ".join(f"{k}={v}" for k, v in params.items())
    study.record("Fusion", features, "mlp_ensemble", [ensemble], description or "hidden=512 dropout=0.3")

    threshold = float(np.quantile(ensemble[data.val].max(1), 1 - COVERAGE))
    y, test_probs = data.y[data.test], ensemble[data.test]
    hit, answered = test_probs.argmax(1) == y, test_probs.max(1) >= threshold
    study.save(
        "selective_prediction",
        [
            {
                "threshold": threshold,
                "coverage": answered.mean(),
                "accuracy_answered": hit[answered].mean(),
                "accuracy_not_sure": hit[~answered].mean() if (~answered).any() else np.nan,
            }
        ],
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y, test_probs.argmax(1), labels=range(len(data.classes)), average=None, zero_division=0
    )
    labels = [c["label"] for c in data.classes]
    per_class = {"label": labels, "name_vi": data.names, "precision": precision, "recall": recall, "f1": f1}
    study.save("per_class", pd.DataFrame(per_class | {"n_test": support}).sort_values("f1"))

    return FusionModel(
        labels=labels,
        names_vi=data.names,
        names_en=[c["name_en"] for c in data.classes],
        features=list(key),
        weights=study.weights[key],
        projections={f: study.projections[f] for f in key},
        mlps=[[p.detach().cpu().numpy() for p in net.parameters()] for net in nets],
        threshold=threshold,
    )


def run_per_source(study: Study) -> None:
    """Repeat the protocol inside each source dataset, with our split and with the leaky original one."""
    data, rows = study.data, []
    splits = {
        "deduplicated": (data.train, data.val, data.test),
        "original": tuple(data.original_split == s for s in ("train", "val", "test")),
    }
    # ponytail: projections stay fitted on the full training set; refit per source for a stricter protocol
    for source, (split, masks) in itertools.product(sorted(set(data.source)), splits.items()):
        train, val, test = (m & (data.source == source) for m in masks)
        labels = np.unique(data.y[train])
        val, test = (m & np.isin(data.y, labels) for m in (val, test))
        if len(labels) < 2 or not val.any() or not test.any():
            continue
        for features in (("clip",), ("siglip",), ("clip", "siglip", "hog", "color")):
            x = study.fused(features)
            candidates = {c: LogisticRegression(C=c, max_iter=2000) for c in (1, 10, 100)}
            c, model = fit_best(candidates, x, data.y, train, val)
            pred = model.predict(x[test])
            rows.append(
                {
                    "source": source, "split": split, "features": "+".join(features), "n_classes": len(labels),
                    "n_train": train.sum(), "n_test": test.sum(), "C": c,
                    "top1": (pred == data.y[test]).mean(), "f1": macro_f1(data.y[test], pred),
                }
            )  # fmt: skip
    study.save("per_source", rows)


def run_study(
    data: FoodData,
    out: Path,
    model_path: Path,
    baselines: bool = False,
    zero_shot: bool = False,
    tune: bool = False,
) -> Study:
    study = Study(data, out)
    for feature in ("color", "hog"):
        study.run("Handcrafted", (feature,))
    for feature in VLMS:
        study.run("Pretrained embedding", (feature,))
    for features in FUSION_SETS:
        study.run("Fusion" if set(features) & set(VLMS) else "Handcrafted", features)
    run_late_fusion(study)

    # Model selection looks at validation only.
    runs = pd.DataFrame(study.rows).sort_values("val_f1", ascending=False, kind="stable")
    fused = runs[runs.group == "Fusion"].iloc[0]
    single = runs[runs.group == "Pretrained embedding"].iloc[0]
    compare_models(study, (fused.features, fused.classifier), (single.features, single.classifier))

    if zero_shot:
        run_zero_shot(study)
    if baselines:
        run_baselines(study)
    params = tune_mlp(study, fused.features) if tune else {}
    build_final_model(study, fused.features, params).save(model_path)
    run_per_source(study)

    runs = pd.DataFrame(study.rows)
    best = runs.loc[runs.groupby(["group", "features"]).val_f1.idxmax()].sort_values("top1")
    plots.plot_summary(study.save("summary", best), out / "summary.png")
    final = study.probs[fused.features, "mlp_ensemble"][0]
    plots.plot_noodle_confusion(final[data.test], data.y[data.test], data.names, data.noodle_ids, out / "noodles.png")
    if data.images is not None:
        plots.plot_fixed_examples(data, study.probs["clip", "logreg"][0], final, out / "examples.png")
    return study
