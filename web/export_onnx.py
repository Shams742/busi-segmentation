"""Export best_grouped_split.pt to ONNX for the in-browser demo.

    python web/export_onnx.py

Writes web/model.onnx (float16 weights, float32 input/output, about 49 MB).
"""
import os

import onnx
import segmentation_models_pytorch as smp
import torch
from onnxconverter_common import float16

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "best_grouped_split.pt")
FP32 = os.path.join(ROOT, "web", "model_fp32.onnx")
OUT = os.path.join(ROOT, "web", "model.onnx")

model = smp.Unet("resnet34", encoder_weights=None, in_channels=3, classes=1)
model.load_state_dict(torch.load(SRC, map_location="cpu"))
model.eval()

torch.onnx.export(
    model, torch.zeros(1, 3, 256, 256), FP32,
    input_names=["image"], output_names=["logits"], opset_version=17, dynamo=False,
)
fp16 = float16.convert_float_to_float16(onnx.load(FP32), keep_io_types=True)
onnx.save(fp16, OUT)
os.remove(FP32)
print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")
