"""Segment the lesion in one breast ultrasound image.

    python predict.py path/to/image.png --out result.png

Uses best_grouped_split.pt and the validation-selected threshold (0.30).
Research/learning code only - not for clinical use.
"""
import argparse

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def load_model(checkpoint):
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()
    return model


def predict(model, image_rgb, threshold=0.30):
    """Return a binary mask at the original image size."""
    h, w = image_rgb.shape[:2]
    x = cv2.resize(image_rgb, (SIZE, SIZE)) / 255.0
    x = (x - MEAN) / STD
    x = torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = torch.sigmoid(model(x)).cpu().numpy()[0, 0]
    prob = cv2.resize(prob, (w, h))
    return prob > threshold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--checkpoint", default="best_grouped_split.pt")
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--out", default="prediction.png")
    args = ap.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(args.image)
    mask = predict(load_model(args.checkpoint), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), args.threshold)

    out = bgr.copy()
    out[mask] = (0.55 * out[mask] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 0, 255), 2)
    cv2.imwrite(args.out, out)
    print(f"lesion pixels: {int(mask.sum())}  saved {args.out}")


if __name__ == "__main__":
    main()
