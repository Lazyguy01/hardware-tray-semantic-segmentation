# Hardware Tray Semantic Segmentation (NPPE1-DLGenAI)

Pixel-level multi-class semantic segmentation pipeline for robotic parts sorting across 7 classes (`background`, `hex_nut`, `washer`, `bolt`, `ball_bearing`, `spring`, `o_ring`).

## Implementation (`kaggle_notebook.py`)
- PyTorch AMP mixed-precision training pipeline (`384×384` resolution, `GradScaler`)
- Geometric and photometric augmentations via `albumentations`
- Problem overview in `nppe-info.txt`
