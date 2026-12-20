# Breast Ultrasound Lesion Segmentation (BUSI)

A U-Net (ResNet34 encoder) that outlines lesions in breast ultrasound images, built as a medical-imaging learning project. The focus is on **honest evaluation**: duplicate-aware data splits, threshold tuning on validation only, and a written review of where the model fails.

**[Try the live demo](https://huggingface.co/spaces/shams742/busi-segmentation)**: upload an ultrasound image and see the predicted lesion. The model runs in your browser (ONNX Runtime Web), so images are not uploaded anywhere.

> Research and learning code only. Not a medical device and not for clinical use.

![Dataset samples: image, ground-truth mask, and overlay](assets/dataset_samples.png)

## Results

Held-out **test set (98 images)**, model `best_grouped_split.pt`, threshold 0.30 chosen on validation:

| Model | Threshold | Validation Dice / IoU | Test Dice / IoU |
|---|---:|---:|---:|
| Original | 0.30 | 0.819 / 0.729 | **0.772 / 0.688** |
| Balanced sampling | 0.35 | 0.835 / 0.745 | 0.768 / 0.681 |

![Test-set examples: image, ground truth, prediction overlay](assets/test_examples.png)

*Two best and two median test cases. Red: prediction. Green outline: ground truth.*

![Mean Dice by model and class](assets/dice_comparison.png)

- **Malignant lesions are harder**: validation Dice 0.73 vs 0.86 for benign lesions. Malignant lesions often have irregular borders, which are harder to trace.
- **Balanced sampling** (oversampling malignant cases) raised malignant validation Dice from 0.73 to 0.76, but did **not** improve the test result. Both checkpoints are kept and both results are reported.

## How the data was split (and why it matters)

BUSI contains near-identical images. A random split would put copies of the same image in both training and test sets and inflate the score.

1. **Duplicate audit:** 60 near-duplicate pairs were found and reviewed by eye (`duplicate_pairs.csv`). Four of them are the same image labelled once as benign and once as malignant, which is a label-quality issue in the source data.
2. **Grouped split:** duplicates were merged into groups (union-find), and `StratifiedGroupKFold` kept every group inside one split, stratified by class. A check in `train.py` fails if any group crosses splits.
3. **Result:** 647 images (437 benign, 210 malignant; "normal" images have no lesion and were excluded), 589 groups. Train 449 / validation 100 / test 98. The full assignment is saved in `split_manifest.csv` so every result can be reproduced.
4. **No test-set tuning:** the probability threshold was selected on validation (0.30), and the test set was evaluated once.

## Where the model fails

![Lowest-Dice test cases: image, ground truth, prediction](assets/test_failures_worst8.png)

Six of the 98 test images score Dice 0. Reviewing them:

- **Wrong structure:** in several cases the model segments a different dark region instead of the annotated lesion. Three of these are near-identical views of the same axilla scan ("LT AXILLA"), so they count as one failure pattern repeated.
- **Missed lesions:** two cases produce an empty mask; the model finds no lesion at all.
- **Wrong size and place:** in the last two cases the prediction is much larger than the annotation and mostly misses it.

Mean Dice hides this: most images are segmented well, and a small group fails completely. In a clinical setting, those complete failures matter most.

## Run it

```bash
pip install -r requirements.txt      # install PyTorch for your machine first
```

Download BUSI and place it at `Dataset_BUSI_with_GT/` (with `benign/` and `malignant/` folders). Then:

```bash
python train.py                      # grouped split + training, ~30 epochs; writes best_grouped_split.pt
python train_balanced.py             # same split with malignant oversampling
python predict.py path/to/image.png --out prediction.png
python make_figures.py               # writes example and failure figures to assets/
```

Runs on a GPU if one is available, otherwise on the CPU (slow for training). Model weights (`*.pt`, about 98 MB) are not stored in the repository.

## Repository layout

| Path | Purpose |
|---|---|
| `train.py` | Data loading, duplicate-aware split, U-Net training, Dice/IoU |
| `train_balanced.py` | Same split, malignant oversampling |
| `predict.py` | Segment a single image and save an overlay |
| `make_figures.py` | Regenerate the test-set figures (`assets/test_examples.png`, `assets/test_failures.png`) |
| `web/` | The live demo: a static page that runs the model in the browser with ONNX Runtime Web. `web/export_onnx.py` writes the 49 MB `model.onnx` (float16 weights; same masks as the PyTorch model on the test set) |
| `demo/` | Alternative Gradio demo that runs the model on a Python server (`python demo/app.py`) |
| `duplicate_pairs.csv` | Manually reviewed near-duplicate pairs |
| `split_manifest.csv` | Train / validation / test assignment for every image |
| `experiments/` | Day-by-day experiment scripts and their outputs (threshold search, failure review, per-class metrics, paired comparison) |
| `PROJECT_REPORT.md` | Short written summary of the experiments |

Experiment scripts are run from the repository root, for example `python experiments/day6_threshold.py`.

## Limitations and next steps

- Results come from a single split of a small dataset (647 images from one source). Cross-validation over several grouped splits would give a more reliable estimate.
- Images are resized to 256×256, which loses detail on small lesions.
- Next: post-processing to keep the most likely lesion region, a loss that penalises empty predictions, and testing on an external ultrasound dataset.

## Dataset

Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. *Dataset of breast ultrasound images.* Data in Brief, 28, 104863 (2020). https://doi.org/10.1016/j.dib.2019.104863

Check the dataset's license on its source page before redistributing images. Only a few sample figures are included here.

## Tech

Python · PyTorch · segmentation-models-pytorch · Albumentations · OpenCV · scikit-learn · Matplotlib
