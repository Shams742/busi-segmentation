"""Gradio demo: breast ultrasound lesion segmentation (BUSI, U-Net ResNet34).

Runs on CPU. Expects the model weights in model_fp16.pt next to this file
(created by export_weights.py from best_grouped_split.pt).
Research and learning demo only - not a medical device.
"""
import os

import cv2
import gradio as gr
import numpy as np
import segmentation_models_pytorch as smp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "model_fp16.pt")
SIZE = 256
THRESHOLD = 0.30  # chosen on the validation set
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def load_model():
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
    state = torch.load(WEIGHTS, map_location="cpu")
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.eval()


MODEL = load_model()


def segment(image_rgb):
    if image_rgb is None:
        return None, "Upload a breast ultrasound image or pick an example."
    if image_rgb.ndim == 2:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    image_rgb = image_rgb[..., :3]
    h, w = image_rgb.shape[:2]

    x = cv2.resize(image_rgb, (SIZE, SIZE)) / 255.0
    x = (x - MEAN) / STD
    x = torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        prob = torch.sigmoid(MODEL(x))[0, 0].numpy()
    mask = cv2.resize(prob, (w, h)) > THRESHOLD

    overlay = image_rgb.copy()
    overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)

    # Count regions, ignoring specks smaller than 0.1% of the image.
    regions = sum(1 for c in contours if cv2.contourArea(c) >= 0.001 * h * w)
    if not mask.any():
        info = "No lesion found by the model."
    else:
        info = (f"Lesion area: {100 * mask.mean():.1f}% of the image "
                f"({regions} region{'s' if regions != 1 else ''}).")
    return overlay, info


EXAMPLES = [os.path.join(HERE, "examples", f) for f in sorted(os.listdir(os.path.join(HERE, "examples")))]

DESCRIPTION = """
Outlines the lesion (red) in a breast ultrasound image. U-Net with a ResNet34 encoder trained on the
[BUSI dataset](https://doi.org/10.1016/j.dib.2019.104863). **Test Dice 0.77 / IoU 0.69** on 98 held-out images,
using a duplicate-aware split. Code and full evaluation: [github.com/Shams742/busi-segmentation](https://github.com/Shams742/busi-segmentation).

The examples are from the held-out test set, so the model never saw them in training.

> **Research and learning demo only.** Not a medical device. Do not use it for diagnosis or any clinical decision.
"""

demo = gr.Interface(
    fn=segment,
    inputs=gr.Image(type="numpy", label="Ultrasound image"),
    outputs=[gr.Image(type="numpy", label="Predicted lesion"), gr.Textbox(label="Result")],
    examples=EXAMPLES,
    title="Breast Ultrasound Lesion Segmentation",
    description=DESCRIPTION,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
