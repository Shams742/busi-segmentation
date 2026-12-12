---
title: Breast Ultrasound Lesion Segmentation
emoji: 🩺
colorFrom: blue
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
short_description: U-Net lesion segmentation on BUSI ultrasound (Dice 0.77)
---

# Breast Ultrasound Lesion Segmentation

Upload a breast ultrasound image and the model outlines the lesion.

- Model: U-Net with a ResNet34 encoder, trained on the BUSI dataset with a duplicate-aware split.
- Held-out test set (98 images): Dice 0.77 / IoU 0.69, threshold 0.30 chosen on validation.
- Code and evaluation: https://github.com/Shams742/busi-segmentation

Research and learning demo only. Not a medical device and not for clinical use.

Dataset: Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. *Dataset of breast ultrasound images.* Data in Brief, 2020. https://doi.org/10.1016/j.dib.2019.104863
