"""Write a half-precision copy of best_grouped_split.pt for the demo (about 49 MB instead of 98 MB).

    python demo/export_weights.py
"""
import os

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = os.path.join(ROOT, "best_grouped_split.pt")
dst = os.path.join(ROOT, "demo", "model_fp16.pt")

state = torch.load(src, map_location="cpu")
torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, dst)
print(f"wrote {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")
