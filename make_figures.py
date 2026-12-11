"""Make the result figures used in the README.

Run from the repo root after training (needs Dataset_BUSI_with_GT/, split_manifest.csv
and best_grouped_split.pt):

    python make_figures.py

Writes:
    assets/test_examples.png   - best and typical test cases (image, ground truth, prediction overlay)
    assets/test_failures.png   - lowest-Dice test cases, to show where the model fails
"""
import csv
import os

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch

import train as T

MANIFEST = "split_manifest.csv"
CHECKPOINT = "best_grouped_split.pt"
THRESHOLD = 0.30  # selected on the validation set (see experiments/day6_results.md)
OUT_DIR = "assets"

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def load_test_set():
    items, _ = T.get_samples()
    ids = [os.path.relpath(img, T.ROOT).replace("\\", "/") for img, _ in items]
    with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
        split = {row["image"]: row["split"] for row in csv.DictReader(f)}
    test = [item for item, i in zip(items, ids) if split.get(i) == "test"]
    if not test:
        raise ValueError("No test images found in split_manifest.csv")
    return T.BUSI(test, A.Compose([]))


def overlay(image, truth, pred):
    """Ground truth outline in green, prediction filled in red."""
    out = image.copy()
    red = np.zeros_like(out)
    red[..., 0] = 1.0
    out[pred] = 0.55 * out[pred] + 0.45 * red[pred]
    edge = truth ^ np.roll(truth, 1, 0) | truth ^ np.roll(truth, 1, 1)
    out[edge] = [0.1, 1.0, 0.1]
    return out


def draw(rows, title, path):
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3 * len(rows)), squeeze=False)
    for r, (dice, image, truth, pred, name, cls) in enumerate(rows):
        axes[r, 0].imshow(image)
        axes[r, 0].set_title(f"{cls} - {name}", fontsize=9)
        axes[r, 1].imshow(truth, cmap="gray")
        axes[r, 1].set_title("Ground truth", fontsize=9)
        axes[r, 2].imshow(overlay(image, truth, pred))
        axes[r, 2].set_title(f"Prediction (red) vs truth (green)  Dice {dice:.2f}", fontsize=9)
        for a in axes[r]:
            a.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    dataset = load_test_set()
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).to(T.DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=T.DEVICE))
    model.eval()

    results = []
    with torch.no_grad():
        for i in range(len(dataset)):
            x, y = dataset[i]
            prob = torch.sigmoid(model(x.unsqueeze(0).to(T.DEVICE))).cpu().numpy()[0, 0]
            pred = prob > THRESHOLD
            truth = y.numpy()[0] > 0.5
            denom = pred.sum() + truth.sum()
            dice = 2 * np.logical_and(pred, truth).sum() / denom if denom else 1.0
            image = (x.numpy().transpose(1, 2, 0) * STD + MEAN).clip(0, 1)
            path = dataset.items[i][0]
            cls = os.path.basename(os.path.dirname(path))
            results.append((float(dice), image, truth, pred, os.path.basename(path), cls))

    results.sort(key=lambda r: r[0])
    dices = [r[0] for r in results]
    print(f"test images: {len(results)}  mean Dice: {np.mean(dices):.3f}  median: {np.median(dices):.3f}")

    # 2 best + 2 around the median, so the examples are representative, not cherry-picked.
    mid = len(results) // 2
    examples = [results[-1], results[-2], results[mid], results[mid - 1]]
    draw(examples, "Test-set examples (2 best, 2 median)", os.path.join(OUT_DIR, "test_examples.png"))
    draw(results[:4], "Lowest-Dice test cases", os.path.join(OUT_DIR, "test_failures.png"))


if __name__ == "__main__":
    main()
