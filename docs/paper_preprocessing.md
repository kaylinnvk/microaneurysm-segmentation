# Paper-based preprocessing experiment

Use `--preprocessing paper` to select the Atada et al. five-stage path. It always creates a 768×768 canvas, so use 256-pixel non-overlapping patches for exactly nine patches per image:

```powershell
python scripts/analyze_patches.py --split train
python scripts/visualize_paper_preprocessing.py --split train --index 0
python -m src.training.train_patch_unet --preprocessing baseline
python -m src.training.train_patch_unet --preprocessing paper --patch-size 256 --stride 256
```

The baseline retains the existing raw-image patch extraction and its prior stride/sampling. FOV patch filtering is disabled by default (`min_retina_coverage=0.0`). Paper mode transforms RGB and MA masks together before patch generation and retains its separate fundus mask for background suppression; that mask is only used for optional patch filtering when `min_retina_coverage > 0`, and is never substituted for MA labels.

The paper gives no profile threshold or residual min/max convention. The implementation uses red-column mean `>10` (matching the stated FOV threshold), clips gamma values to uint8 for contour detection, uses half-open/clamped crop bounds, and min-max scales across all RGB residual values. Failed localization safely falls back to the full image and records `detection_failed` in metadata.
