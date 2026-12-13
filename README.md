# VinaFood: Vietnamese Dish Recognition

[![CI](https://github.com/khoakhoa8206/VinaFoodClassification/actions/workflows/ci.yml/badge.svg)](https://github.com/khoakhoa8206/VinaFoodClassification/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: GPL v2](https://img.shields.io/badge/license-GPL--2.0-blue)](LICENSE)

Recognizes 103 Vietnamese dishes from a photo with **94.9% top-1 accuracy**, and answers "not sure" when its confidence is low. The classifier fuses CLIP and SigLIP2 embeddings with HOG and color features, and the project tests statistically whether each of them helps.

![Web demo: a photo of cao lầu recognized with 99% confidence](assets/demo.png)

## Results

All models use the same deduplicated split (28,400 train / 6,081 validation / 6,092 test). Hyperparameters and the final model were selected on validation only.

| Model | Top-1 | Top-5 | Macro-F1 |
|---|---:|---:|---:|
| **CLIP + SigLIP2 + HOG + HSV, MLP ensemble (final)** | **94.9%** | **99.3%** | **0.951** |
| SigLIP2, logistic regression | 94.6% | 99.2% | 0.948 |
| CLIP, MLP | 91.8% | 99.0% | 0.918 |
| EfficientNet-B0, fine-tuned from ImageNet | 85.8% | 97.1% | 0.841 |
| ResNet-50, fine-tuned from ImageNet | 85.4% | 97.1% | 0.844 |
| ViT-B/16, fine-tuned from ImageNet | 84.7% | 96.4% | 0.833 |
| CNN trained from scratch | 61.1% | 86.9% | 0.574 |
| HOG + HSV, MLP | 25.7% | 54.9% | 0.214 |

What the experiments show:

- **Pretrained embeddings matter most.** A linear classifier on frozen SigLIP2 embeddings beats the best fine-tuned ImageNet network by 8.8 points.
- **Fusion adds little.** The final model is 0.3 points above SigLIP2 alone. With logistic regression on both sides, an exact McNemar test between all four features and SigLIP2 alone finds no significant difference (p = 0.24). The other fusion pairs tested give the same answer.
- **The confidence threshold works.** The model answers 89.9% of the test photos and is right on 98.6% of those. On the photos it declines, its best guess is right only 62.1% of the time.
- **Noodle soups are the hardest group.** Top-1 drops to 90.5% on ten look-alike noodle dishes ([confusion matrix](assets/noodles.png)).

Every number comes from the CSV files in [`results/`](results).

<details>
<summary>Chart of all feature sets</summary>

![Top-1 accuracy of every feature set and baseline](assets/results.png)

</details>

<details>
<summary>Test photos that CLIP alone gets wrong and the final model gets right</summary>

![Eight test photos with the correct dish and the wrong answer from CLIP](assets/examples.jpg)

</details>

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[CLIP ViT-L/14]
    A --> C[SigLIP2 SO400M/14]
    A --> D[HOG]
    A --> E[HSV histogram]
    B --> F[Standardize + L2]
    C --> F
    D --> G[Standardize + PCA + L2]
    E --> G
    F --> H[Weighted concatenation]
    G --> H
    H --> I[Ensemble of 3 MLPs]
    I --> J{Confidence above threshold?}
    J -- yes --> K[Dish name]
    J -- no --> L[Not sure]
```

The raw dataset has near-duplicate photos in both its training and test splits, which inflates accuracy by about 3.6 points. The project removes them with perceptual hashing and builds a new split ([data preparation](docs/data.md), [EDA findings](docs/eda.md)).

## Quick start

```bash
git clone https://github.com/khoakhoa8206/VinaFoodClassification.git
cd VinaFoodClassification
pip install -e ".[demo]"

vinafood predict photo.jpg   # top-5 dishes in the terminal
vinafood demo                # web interface
```

The trained classifier is included (15 MB). The first run downloads the CLIP and SigLIP2 weights, about 6 GB. A GPU is optional for prediction.

## Reproduce the experiments

```bash
vinafood train                                   # feature and fusion experiments, 0.8 GB download
vinafood train --tune --zero-shot --baselines    # full study, needs a GPU and 8 GB of data
```

Features are downloaded from [Hugging Face](https://huggingface.co/datasets/VimHater/VNfood103processed) at a pinned revision. Tables, figures and the trained model are written to `outputs/`. The published results come from a full run on a Kaggle T4 GPU. MLP and CNN scores can vary slightly between machines.

## Project structure

```
preprocessing/     cleaning, deduplication, split and feature extraction
notebooks/         exploratory data analysis
src/vinafood/
  data.py          dataset download and loading
  features.py      HSV, HOG, CLIP and SigLIP2 features; projection and fusion
  classifiers.py   KNN, logistic regression, MLP
  cnn.py           CNN from scratch and ImageNet fine-tuning
  experiments.py   ablation, significance tests, final model
  model.py         final classifier, runs on NumPy
  predict.py       photo to prediction
  app.py, cli.py   web demo and command line
tests/             metrics tests and an end-to-end run on synthetic data
models/, results/  trained classifier and result tables
```

Run the checks with `pip install -e ".[dev]"`, then `ruff check .` and `pytest`.

## Limitations

- 70 of the 103 dishes come from a single source with smaller photos, so the model may partly rely on image quality.
- Two labels, *bò lá lốt* and *bò nướng lá lốt*, describe the same dish.
- The model always picks from the 103 known dishes. The threshold was tuned on dish photos and not tested on other images.

## Team

Course project for CS231 (Introduction to Computer Vision), University of Information Technology, VNU-HCM.

| Member | Work |
|---|---|
| [@VimHater](https://github.com/VimHater) | Data cleaning, deduplication, split, feature extraction |
| [@EnnKhang](https://github.com/EnnKhang) | Exploratory data analysis |
| [@khoakhoa8206](https://github.com/khoakhoa8206) | Classification experiments, model tuning, evaluation, demo |

## License and data

Copyright (c) 2026 Nguyễn Đăng Khoa and contributors.

The code is free software under the [GNU General Public License](LICENSE), version 2 or any later version. You may use, modify and share it. If you distribute a modified version, you must release its source code under the same license and state your changes. The scripts in `preprocessing/`, and the feature extraction code derived from them, come from [VNDishClassification](https://github.com/VimHater/VNDishClassification) under the [MIT License](preprocessing/LICENSE).

The dataset is [`meowluvmatcha/vnfood-30-100`](https://www.kaggle.com/datasets/meowluvmatcha/vnfood-30-100), which merges 30VNFoods, 100VNFoods and VinaFood21 and is shared under CC BY-NC-SA 4.0. The photos in this README and the trained model derive from it, so they are for non-commercial use.
