# Exploratory data analysis

Main findings from [`notebooks/eda.ipynb`](../notebooks/eda.ipynb). Feature comparisons use a nearest-neighbor classifier fitted on train and scored on validation. The test set is used only to measure leakage.

## 1. The original split inflates accuracy by 3.6 points

23% of the original test photos have a near-duplicate in the original training set (30% for 100VNFoods). On the same test photos, 1-NN with CLIP embeddings scores 85.9% when those duplicates stay in training and 82.3% when they are removed. This is why the project uses its own deduplicated split.

## 2. Classes are imbalanced

The largest dish (bún bò Huế, 1,507 photos) has 18.6 times as many photos as the smallest (nậm pịa, 81). Results are therefore reported with macro-F1 next to accuracy.

## 3. Color and HOG are weak on their own

| Feature | 1-NN accuracy | 1-NN macro-F1 |
|---|---:|---:|
| SigLIP2 | 88.5% | 0.891 |
| CLIP | 82.0% | 0.823 |
| HSV histogram | 14.6% | 0.131 |
| HOG | 10.8% | 0.087 |

- 91 of the 103 dishes share the same dominant hue, a yellow-orange.
- HOG captures the layout of a photo, such as a round bowl seen from above, which most noodle soups share.

## 4. Handcrafted features rarely fix CLIP errors

HOG is right on 44 of the 6,081 validation photos where CLIP is wrong (0.7%), and color on 64 (1.1%). A perfect selector between CLIP and HOG would gain about one point. This predicts the small effect of fusion seen in the [additional experiments](additional-experiments.md).

## 5. Some confusions come from the labels

- **Bò lá lốt / bò nướng lá lốt** are the same dish under two names: 19 duplicate groups carry both labels.
- **Lươn om chuối đậu / ba ba nấu chuối đậu** are different dishes that look almost identical.
- The most frequent CLIP confusions are between noodle soups, led by bún bò Huế / bún riêu and bún bò Huế / phở.

## 6. The photo source is still partly detectable

Among the 30 dishes that appear in two collections, CLIP embeddings identify the source with 61.9% accuracy (chance is 50%). 70 dishes come only from 100VNFoods, whose photos are smaller, so a model can use image quality as a shortcut.

## 7. SigLIP2 understands Vietnamese dish names, CLIP does not

Zero-shot accuracy on validation, averaged over dishes:

| Model | Vietnamese name | Without accents | English name |
|---|---:|---:|---:|
| CLIP | 5.6% | 9.1% | 38.0% |
| SigLIP2 | 77.5% | 66.5% | 61.4% |
