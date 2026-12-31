"""Additional experiments that are not part of the final model: handcrafted features, fusion and zero-shot.

``docs/additional-experiments.md`` explains the questions and the results.
"""

import itertools
import unicodedata

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from tqdm import tqdm

from . import plots
from .classifiers import SEEDS, fit_mlp, rejection_threshold, selective_scores
from .data import EMBEDDINGS, HANDCRAFTED, FoodData
from .experiments import FINAL, Study
from .features import VLMS, fit_scaler, l2_normalize
from .metrics import contingency, evaluate, macro_f1, mcnemar_p
from .model import softmax

PCA_DIMS = {"color": 128, "hog": 256}
HANDCRAFTED_WEIGHTS = (0.25, 0.5, 1.0)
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
MLP_GRID = {"hidden": (512, 1024), "dropout": (0.3, 0.5), "lr": (1e-3, 3e-4), "weight_decay": (1e-4, 1e-3)}


class Fusion:
    """Early fusion: concatenates L2-normalized blocks, each scaled by a weight picked on validation."""

    def __init__(self, data: FoodData, embeddings: dict[str, np.ndarray]):
        self.data, self.blocks = data, dict(embeddings)
        self.weights: dict[tuple[str, ...], tuple[float, ...]] = {}
        for name in HANDCRAFTED:
            x = data.features[name]
            mean, scale = fit_scaler(x[data.train])
            z = (x - mean) / scale
            train = z[data.train]
            pca = PCA(min(PCA_DIMS[name], *train.shape), random_state=SEEDS[0]).fit(train)
            self.blocks[name] = l2_normalize(pca.transform(z)).astype(np.float32)

    def concatenate(self, features: tuple[str, ...], weights: tuple[float, ...]) -> np.ndarray:
        return np.hstack([w * self.blocks[f] for f, w in zip(features, weights, strict=True)]).astype(np.float32)

    def __call__(self, features: tuple[str, ...]) -> np.ndarray:
        if features not in self.weights:
            self.weights[features] = self.pick_weights(features)
        return self.concatenate(features, self.weights[features])

    def pick_weights(self, features: tuple[str, ...]) -> tuple[float, ...]:
        """Embeddings have weight 1; handcrafted weights maximize the val macro-F1 of a logistic regression."""
        choices = [(1.0,) if f in EMBEDDINGS else HANDCRAFTED_WEIGHTS for f in features]
        if not set(features) & set(EMBEDDINGS):
            choices[0] = (1.0,)  # only relative weights matter
        options = list(itertools.product(*choices))
        if len(options) == 1:
            return options[0]
        y, train, val = self.data.y, self.data.train, self.data.val

        def score(weights: tuple[float, ...]) -> float:
            x = self.concatenate(features, weights)
            return macro_f1(y[val], LogisticRegression(C=10, max_iter=1000).fit(x[train], y[train]).predict(x[val]))

        return max(options, key=score)


def late_fusion(study: Study) -> None:
    """Control: average class probabilities instead of concatenating features."""
    y, val = study.data.y, study.data.val
    clip, hog, color = (study.probs[f, "logreg"][0] for f in ("clip", "hog", "color"))
    mixes = {
        (wh, wc): (clip + wh * hog + wc * color) / (1 + wh + wc)
        for wh, wc in itertools.product((0, 0.5, 1, 2), repeat=2)
    }
    best = max(mixes, key=lambda w: macro_f1(y[val], mixes[w][val].argmax(1)))
    study.record("Fusion", "clip+hog+color", "late_logreg", [mixes[best]], f"w_hog={best[0]} w_color={best[1]}")


def save_mcnemar(study: Study, pairs) -> None:
    """Paired significance tests on the test photos."""
    rows = []
    for a, b in pairs:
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


def tune_mlp(study: Study, features: str, x: np.ndarray) -> dict:
    """Grid-search the MLP on validation and return the best hyperparameters."""
    y, val, rows = study.data.y, study.data.val, []
    for values in tqdm(list(itertools.product(*MLP_GRID.values())), desc="MLP grid"):
        params = dict(zip(MLP_GRID, values, strict=True))
        _, probs = fit_mlp(x, study.data, SEEDS[0], **params)
        rows.append({"features": features, **params, "val_f1": macro_f1(y[val], probs[val].argmax(1))})
    study.save("mlp_grid", rows)
    best = max(rows, key=lambda r: r["val_f1"])
    return {k: best[k] for k in MLP_GRID}


def run_fusion(main: Study, embeddings: dict[str, np.ndarray]) -> Study:
    """Do handcrafted features, or both embeddings together, beat SigLIP2 alone?"""
    data, study, fusion = main.data, Study(main.data, main.out / "extra"), Fusion(main.data, embeddings)
    study.probs |= main.probs
    for features in ((f,) for f in HANDCRAFTED):
        study.run("Handcrafted", features[0], fusion(features))
    for features in FUSION_SETS:
        group = "Fusion" if set(features) & set(EMBEDDINGS) else "Handcrafted"
        x = fusion(features)
        study.run(group, "+".join(features), x, f" w={list(fusion.weights[features])}")
    late_fusion(study)

    # The best fusion is chosen on validation, then tuned, averaged over seeds and compared with the final model.
    runs = pd.DataFrame(study.rows)
    best = runs[runs.group == "Fusion"].sort_values("val_f1", ascending=False, kind="stable").iloc[0]
    x = fusion(tuple(best.features.split("+")))
    save_mcnemar(study, (*MCNEMAR_PAIRS, ((best.features, best.classifier), FINAL)))
    params = tune_mlp(study, best.features, x)
    probs, note = [fit_mlp(x, data, s, **params)[1] for s in SEEDS], " ".join(f"{k}={v}" for k, v in params.items())
    study.record("Fusion", best.features, "mlp_tuned", probs, note)
    ensemble = np.mean(probs, axis=0)
    study.record("Fusion", best.features, "mlp_ensemble", [ensemble], note)
    threshold = rejection_threshold(ensemble[data.val])
    study.save("selective_prediction", [selective_scores(ensemble[data.test], data.y[data.test], threshold)])

    study.save_error_overlap([("hog", "clip"), ("color", "clip"), ("hog", "color")])
    study.save_per_source({best.features: x})
    rows = pd.DataFrame([r for r in main.rows if r["group"] == "Pretrained embedding"] + study.rows)
    plots.plot_summary(rows.loc[rows.groupby("features").val_f1.idxmax()], FINAL, study.out / "fusion.png")
    return study


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


PROMPTS = {
    "vi": lambda c: f"ảnh món {c['name_vi']}",
    "vi_no_accents": lambda c: strip_accents(f"ảnh món {c['name_vi']}"),
    "en": lambda c: f"a photo of {c['name_en']}, a type of Vietnamese food.",
    "vi_description": lambda c: f"ảnh món {c['name_vi']}: {c['desc_vi']}",
}


@torch.inference_mode()
def encode_texts(name: str, prompt_sets: list[list[str]], device: str) -> tuple[list[np.ndarray], float]:
    """Encode several lists of prompts with one pretrained model. Returns the embeddings and the logit scale."""
    arch, weights = VLMS[name]
    model = open_clip.create_model_and_transforms(arch, pretrained=weights, device=device)[0].eval()
    tokenizer = open_clip.get_tokenizer(arch)
    embeddings = [
        F.normalize(model.encode_text(tokenizer(prompts).to(device)).float(), dim=-1).cpu().numpy()
        for prompts in prompt_sets
    ]
    return embeddings, model.logit_scale.exp().item()


def run_zero_shot(main: Study) -> None:
    """Match test images to dish names without any training."""
    data, study, rows = main.data, Study(main.data, main.out / "extra"), []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for vlm in EMBEDDINGS:
        prompts = [[make(c) for c in data.classes] for make in PROMPTS.values()]
        embeddings, scale = encode_texts(vlm, prompts, device)
        for prompt, text in zip(PROMPTS, embeddings, strict=True):
            probs = softmax(scale * data.features[vlm][data.test] @ text.T)
            rows.append({"model": vlm, "prompt": prompt, **evaluate(probs, data.y[data.test], data.noodle_ids)})
    print(study.save("zero_shot", rows).round(4).to_string(index=False))
