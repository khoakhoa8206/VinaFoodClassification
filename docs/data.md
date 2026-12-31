# Data preparation

The raw dataset is VNFood103, published on Kaggle as [`meowluvmatcha/vnfood-30-100`](https://www.kaggle.com/datasets/meowluvmatcha/vnfood-30-100): 49,223 photos of 103 Vietnamese dishes, merged from three collections. The processed version is on Hugging Face as [`VimHater/VNfood103processed`](https://huggingface.co/datasets/VimHater/VNfood103processed).

## Problems in the raw data

- **Leakage.** 3,565 groups of duplicate or near-duplicate photos span more than one of the original train / val / test splits.
- **Conflicting labels.** Some duplicates carry two labels, for example `bo-la-lot` and `bo-nuong-la-lot`.
- **Grayscale copies.** 568 photos are gray versions of color photos, nearly all from VinaFood21.
- **Wrong extensions.** Some `.jpg` files are PNG, MPO or BMP.

## Steps

The scripts need `pip install -e ".[preprocessing]"`.

1. **Clean** (`preprocessing/prep.py`). Read files by content, apply EXIF rotation, convert to RGB, drop grayscale photos, shrink the short side to at most 512 px and save as JPEG without metadata.
2. **Deduplicate.** Compute a 64-bit perceptual hash per photo and link photos with a Hamming distance of 4 or less, transitively. Drop every group that contains more than one label. In the other groups, keep the photo with the highest original resolution.
3. **Split.** Assign groups to train / val / test (70 / 15 / 15) per dish with seed 42, so no duplicate group crosses a split.
4. **Extract features** (`preprocessing/features.py`). Compute 224 px thumbnails, the HSV histogram, HOG, and the CLIP and SigLIP2 embeddings.

## Result

| Source | Raw | Gray | Conflict | Duplicate | Kept |
|---|---:|---:|---:|---:|---:|
| 30VNFoods | 25,136 | 4 | 129 | 3,208 | 21,795 |
| 100VNFoods | 20,700 | 0 | 112 | 4,543 | 16,045 |
| VinaFood21 | 3,387 | 564 | 31 | 59 | 2,733 |
| **Total** | **49,223** | **568** | **272** | **7,810** | **40,573** |

The final split has 28,400 train, 6,081 validation and 6,092 test photos. The smallest dish has 57 / 12 / 12.

## Files

Every `.npy` file has 48,655 rows in the order of `splits.csv`, including removed duplicates. Only rows with an empty `reason` column belong to a split; `vinafood.data.load_data` applies this filter.

| File | Shape | Content |
|---|---|---|
| `splits.csv` | 48,655 rows | split, label, removal reason, hash group, source |
| `classes.json` | 103 entries | Vietnamese and English names, visual descriptions |
| `images.npy` | 48,655 × 224 × 224 × 3 | center-cropped thumbnails |
| `feat_clip.npy` | 48,655 × 768 | CLIP ViT-L/14 |
| `feat_siglip.npy` | 48,655 × 1,152 | SigLIP2 ViT-SO400M/14 |
| `feat_color.npy` | 48,655 × 256 | HSV histogram, 16 × 4 × 4 bins (additional experiments only) |
| `feat_hog.npy` | 48,655 × 1,764 | HOG on 128 px grayscale, 16 px cells, 2 × 2 blocks, 9 orientations (additional experiments only) |
