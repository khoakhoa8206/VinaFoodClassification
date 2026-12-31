# Additional experiments

These experiments are not part of the final model, the report or the slides. They ask whether anything beats a logistic regression on SigLIP2 embeddings. They use the same split and the same rule as the main study: every choice is made on validation, and the test set is only used to report.

Tables are in [`results/extra/`](../results/extra), code is in [`extra.py`](../src/vinafood/extra.py).

## 1. Handcrafted features and fusion

Two classic descriptors were added to the embeddings: an HSV color histogram (256 values) and HOG (1,764 values). Each block is standardized, reduced with PCA (handcrafted blocks only), L2-normalized, multiplied by a weight and concatenated. The table shows the classifier with the best validation score for each feature set.

| Features | Classifier | Top-1 | Top-5 | Macro-F1 |
|---|---|---:|---:|---:|
| HOG | KNN | 11.1% | 20.5% | 9.2% |
| HSV | MLP | 23.3% | 51.9% | 18.5% |
| HSV + HOG | MLP | 25.7% | 54.9% | 21.4% |
| CLIP + HOG | MLP | 91.7% | 98.9% | 91.6% |
| CLIP + HOG + HSV | MLP | 91.9% | 98.9% | 91.9% |
| **SigLIP2 (final model)** | **LogReg** | **94.6%** | **99.2%** | **94.8%** |
| SigLIP2 + HOG + HSV | LogReg | 94.8% | 99.2% | 95.1% |
| CLIP + SigLIP2 | LogReg | 94.9% | 99.3% | 95.3% |
| CLIP + SigLIP2 + HOG + HSV | tuned ensemble of 3 MLPs | 94.9% | 99.3% | 95.1% |

![Top-1 accuracy of every feature set](../assets/extra/fusion.png)

**Color and shape alone are weak.** Most dishes share the same yellow-orange tones, and many are served in the same round bowl.

**Fusion gains at most 0.3 points.** The tuned ensemble needs both encoders, two handcrafted descriptors and three networks for that gain, so the project keeps the simpler model.

## 2. Is the gain real?

An exact McNemar test compares two models on the same 6,092 test photos. No pair shows a significant difference at the 5% level.

| Model A | Model B | Only A correct | Only B correct | p-value |
|---|---|---:|---:|---:|
| CLIP + HOG + HSV, LogReg | CLIP, LogReg | 53 | 44 | 0.42 |
| CLIP + HOG + HSV, MLP | CLIP, MLP | 86 | 73 | 0.34 |
| SigLIP2 + HOG + HSV, MLP | SigLIP2, MLP | 49 | 48 | 1.00 |
| CLIP + SigLIP2 + HOG + HSV, MLP | CLIP + SigLIP2, MLP | 46 | 38 | 0.45 |
| CLIP + SigLIP2, MLP | SigLIP2, MLP | 74 | 59 | 0.22 |
| CLIP + HOG + HSV, MLP | CLIP + HOG + HSV, LogReg | 99 | 98 | 1.00 |
| CLIP + SigLIP2 + HOG + HSV, LogReg | SigLIP2, LogReg | 80 | 65 | 0.24 |

CLIP and SigLIP2 do fail on partly different photos: a perfect selector between them would reach 96.3%. Concatenating their embeddings recovers little of that margin.

## 3. Look-alike noodle soups

Ten noodle dishes were also scored as a group. SigLIP2 with logistic regression reaches 90.0% top-1 on them, and the tuned ensemble 90.5%. The matrix below belongs to the ensemble.

![Confusion matrix of the ensemble on ten noodle dishes](../assets/extra/noodles.png)

Eight test photos that CLIP gets wrong and the ensemble gets right (first line: correct dish):

![Test photos with the correct dish and the wrong answer from CLIP](../assets/extra/examples.jpg)

## 4. Zero-shot recognition

Without any training, each photo is matched to the text embedding of the dish names. Top-1 on the test set:

| Text prompt | CLIP | SigLIP2 |
|---|---:|---:|
| Vietnamese name | 9.0% | 77.0% |
| Vietnamese name without accents | 15.2% | 70.7% |
| English name | 39.2% | 61.8% |
| Vietnamese name and description | 4.2% | 76.1% |

SigLIP2 was trained on multilingual text and already knows most Vietnamese dish names. CLIP does not.

## Reproduce

```bash
vinafood train --extra --zero-shot   # writes outputs/extra/
```
