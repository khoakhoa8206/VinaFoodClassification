# VinaFood: Vietnamese Dish Recognition

[![CI](https://github.com/khoakhoa8206/VinaFoodClassification/actions/workflows/ci.yml/badge.svg)](https://github.com/khoakhoa8206/VinaFoodClassification/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: GPL v2](https://img.shields.io/badge/license-GPL--2.0-blue)](LICENSE)

Recognizes 103 Vietnamese dishes from a photo with **94.6% top-1 accuracy**, and answers "not sure" when its confidence is low. The project compares a CNN trained from scratch, CLIP and SigLIP2 on the same cleaned dataset. The final model is a logistic regression on frozen SigLIP2 embeddings.

![Web demo: a photo of cao lầu recognized with 99% confidence](assets/demo.png)

**Contents:** [Method](#method) · [Data](#data) · [Results](#results) · [Additional experiments](#additional-experiments) · [Quick start](#quick-start) · [Reproduce](#reproduce-the-experiments) · [Team](#team)

## Method

```mermaid
flowchart LR
    A[Photo] --> B["Model 1<br>CNN from scratch<br>128 px"]
    A --> C["Model 2<br>CLIP ViT-L/14, frozen<br>768 values"]
    A --> D["Model 3 (final)<br>SigLIP2 SO400M/14, frozen<br>1,152 values"]
    C --> E[Standardize + L2]
    D --> E
    E --> F[Logistic regression]
    B --> G[Probabilities of 103 dishes]
    F --> G
    G --> H{"Highest probability<br>at least 0.67?"}
    H -- yes --> I[Top-5 dishes]
    H -- no --> J[Not sure]
```

| Model | Image representation | Trained part | Trained parameters | Role |
|---|---|---|---:|---|
| 1. CNN from scratch | 4 blocks of Conv, BatchNorm, ReLU, MaxPool | whole network | 415,847 | reference without pretraining |
| 2. CLIP + LogReg | OpenAI CLIP, not modified | logistic regression | 79,207 | popular pretrained model |
| **3. SigLIP2 + LogReg** | Google SigLIP2, not modified | logistic regression | 118,759 | **final model** |

## Data

The project uses [VNFood103](https://www.kaggle.com/datasets/meowluvmatcha/vnfood-30-100), a public Kaggle dataset that merges 30VNFoods, 100VNFoods and VinaFood21. About 25% of its validation and test photos have a near-duplicate in the training set, so the photos were cleaned and split again.

| Step | Photos left | Removed |
|---|---:|---:|
| Kaggle dataset | 49,223 | |
| Remove grayscale photos | 48,655 | 568 |
| Remove duplicate groups with conflicting labels | 48,383 | 272 |
| Keep one photo per near-duplicate group (pHash distance ≤ 4) | 40,573 | 7,810 |

The new split has 28,400 training, 6,081 validation and 6,092 test photos. Details: [data preparation](docs/data.md), [exploratory analysis](docs/eda.md).

## Results

All numbers are measured on the 6,092 test photos. Hyperparameters, epochs and the confidence threshold were chosen on validation only. Precision, recall and F1 are averaged over the 103 dishes.

### Main comparison

| Features | Classifier | Top-1 | Top-3 | Top-5 | Precision | Recall | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN from scratch (3 seeds) | softmax | 61.1% | 80.3% | 86.9% | 62.7% | 57.6% | 57.4% |
| CLIP | KNN | 86.1% | 94.1% | 95.2% | 88.0% | 86.6% | 86.9% |
| CLIP | MLP (3 seeds) | 91.8% | 98.0% | 99.0% | 92.2% | 91.8% | 91.8% |
| CLIP | LogReg | 91.8% | 98.0% | 98.9% | 92.7% | 91.8% | 92.1% |
| SigLIP2 | KNN | 90.9% | 96.9% | 97.9% | 92.3% | 91.2% | 91.4% |
| SigLIP2 | MLP (3 seeds) | 94.4% | 98.6% | 99.3% | 94.6% | 94.3% | 94.3% |
| **SigLIP2 (final)** | **LogReg** | **94.6%** | **98.6%** | **99.2%** | **95.1%** | **94.7%** | **94.8%** |

- **Pretraining matters most.** Top-1 rises from 61.1% to 91.8% with CLIP, and to 94.6% with SigLIP2.
- **The representation matters more than the classifier.** Logistic regression matches the MLP and is simpler. KNN is 4 to 6 points lower.
- **Noodle soups cause the most errors.** The most frequent confusions are bún bò Huế with phở (12 photos) and bún mắm with hủ tiếu (8 photos).

### Saying "not sure"

The model declines to answer when its highest probability is below τ = 0.67. The threshold was set so that about 90% of the validation photos get an answer.

| Photos answered | Accuracy when it answers | Accuracy of its best guess when it declines |
|---:|---:|---:|
| 90.5% | 98.3% | 59.8% |

### Does it hold on each source dataset?

SigLIP2 + LogReg, trained and tested inside each source. "Original split" still contains near-duplicates.

| Source | Dishes | Original split | New split |
|---|---:|---:|---:|
| 30VNFoods | 30 | 95.0% | 94.7% |
| 100VNFoods | 100 | 96.3% | 96.2% |
| VinaFood21 | 3 of 21 | 96.9% | 97.3% |

### Is it better than fine-tuning an ImageNet network?

Whole networks fine-tuned on the same split (224 px, 8 epochs, 1 seed). They were not tuned further, so they could still improve.

| Model | Top-1 | Macro-F1 |
|---|---:|---:|
| ViT-B/16 | 84.7% | 83.3% |
| ResNet-50 | 85.4% | 84.4% |
| EfficientNet-B0 | 85.8% | 84.1% |
| **SigLIP2 + LogReg** | **94.6%** | **94.8%** |

<details>
<summary>Chart of all models</summary>

![Top-1 accuracy of the ten models](assets/results.png)

</details>

<details>
<summary>Confusion matrix of the ten noodle dishes</summary>

![Row-normalized confusion matrix of ten noodle dishes](assets/noodles.png)

</details>

## Additional experiments

The team also ran experiments that are not in the slides or the report. None of them changed the final model. Full tables: [docs/additional-experiments.md](docs/additional-experiments.md).

| Question | Answer |
|---|---|
| Are color (HSV) and shape (HOG) features enough? | No. Together they reach 25.7% top-1. |
| Does adding them, or CLIP, to SigLIP2 help? | The best fusion reaches 94.9%, 0.3 points more. |
| Is that gain significant? | No. With logistic regression on both sides, a McNemar test of all four features against SigLIP2 gives p = 0.24. |
| Can the models name dishes without training? | SigLIP2 reaches 77.0% from Vietnamese dish names alone, CLIP 9.0%. |

## Quick start

```bash
git clone https://github.com/khoakhoa8206/VinaFoodClassification.git
cd VinaFoodClassification
pip install -e ".[demo]"

vinafood predict photo.jpg   # top-5 dishes in the terminal
vinafood demo                # web interface
```

The trained classifier is included. The first run downloads the SigLIP2 weights (about 4.5 GB). The demo also downloads 0.2 GB of training embeddings, which it uses to show the training photos most similar to yours. A GPU is optional.

## Reproduce the experiments

```bash
vinafood train                       # CLIP and SigLIP2, final model, each source; runs on CPU, 0.4 GB download
vinafood train --baselines           # adds the CNN and ImageNet networks; needs a GPU and 7.7 GB of data
vinafood train --extra --zero-shot   # adds the additional experiments
```

Precomputed features come from [Hugging Face](https://huggingface.co/datasets/VimHater/VNfood103processed) at a pinned revision. Tables, figures and the model are written to `outputs/`. The published tables in [`results/`](results) come from one full run on a Kaggle T4 GPU.

The classifier in `models/` is a later refit with the same settings (94.5% top-1, 4 fewer correct test photos). The noodle matrix and the tables `per_class.csv`, `confusions.csv` and `selective_prediction.csv` describe this refit, so they differ slightly from the numbers above.

[`notebooks/cnn_vnfood103.ipynb`](notebooks/cnn_vnfood103.ipynb) (in Vietnamese) trains the CNN on its own, with learning curves and an error analysis. The saved run is a repeat of the published one and reaches 60.5% ± 0.9 top-1. Networks trained on a GPU vary slightly between runs.

## Project structure

```
preprocessing/        cleaning, deduplication, split and feature extraction
notebooks/            exploratory data analysis, CNN from scratch
src/vinafood/
  data.py             dataset download and loading, similar training photos
  features.py         CLIP and SigLIP2 embeddings, scaling
  classifiers.py      KNN, logistic regression, MLP, "not sure" threshold
  cnn.py              CNN from scratch and ImageNet fine-tuning
  experiments.py      experiments of the report, final model
  extra.py            additional experiments
  model.py            final classifier, runs on NumPy
  predict.py          photo to prediction
  app.py, cli.py      web demo and command line
results/              tables of the report; extra/ holds the additional experiments
models/               trained classifier
tests/                unit tests and an end-to-end run on synthetic data
```

Run the checks with `pip install -e ".[dev]"`, then `ruff check .` and `pytest`.

## Limitations

- Accuracy on photos from outside the three source datasets has not been measured systematically.
- The model always picks from the 103 known dishes. The threshold was tuned on photos of those dishes, not on other images.
- The classes are imbalanced: the rarest dish has only 57 training photos, so scores of single dishes are noisy.
- 70 of the 103 dishes come from one source with smaller photos, so the model may partly rely on image quality.

## Team

Course project for CS231 (Introduction to Computer Vision), University of Information Technology, VNU-HCM.

| Member | Work |
|---|---|
| [@VimHater](https://github.com/VimHater) | Data cleaning, deduplication, split, CLIP and SigLIP2 feature extraction |
| [@EnnKhang](https://github.com/EnnKhang) | Exploratory data analysis, CNN from scratch, report |
| [@khoakhoa8206](https://github.com/khoakhoa8206) | Classification experiments, verification, confidence threshold, demo, repository |

## References

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021
- Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP), ICCV 2023
- Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders*, arXiv:2502.14786, 2025
- *30VNFoods: A Dataset for Vietnamese Food Images Recognition*, IEEE, 2021
- Nguyen et al., *VinaFood21: A Novel Dataset for Evaluating Vietnamese Food Recognition*, RIVF 2021

## License and data

Copyright (c) 2026 Nguyễn Đăng Khoa and contributors.

The code is free software under the [GNU General Public License](LICENSE), version 2 or any later version. You may use, modify and share it. If you distribute a modified version, you must release its source code under the same license and state your changes. The scripts in `preprocessing/` come from [VNDishClassification](https://github.com/VimHater/VNDishClassification) under the [MIT License](preprocessing/LICENSE).

The dataset is shared under CC BY-NC-SA 4.0. The photos in this repository and the trained model derive from it, so they are for non-commercial use.
