"""Save an eight-panel audit visualization for a manifest sample."""
import argparse
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_processing.datasets import _read_manifest, PROJECT_ROOT
from src.data_processing.preprocessing import _resize_pad, paper_preprocess


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--output", default="outputs/paper_preprocessing.png")
    args = p.parse_args()
    print(f"[visualization] Loading DDR {args.split} sample {args.index}...", flush=True)
    row = _read_manifest(PROJECT_ROOT / "data/splits/ddr" / f"{args.split}.csv")[args.index]
    with Image.open(PROJECT_ROOT / row["image_path"]) as src, Image.open(PROJECT_ROOT / row["mask_path"]) as ann:
        original, ma = src.convert("RGB"), ann.copy()
    print("[visualization] Running paper preprocessing (localize, standardize, mask, enhance)...", flush=True)
    enhanced, transformed, fundus, meta = paper_preprocess(original, ma)
    print(f"[visualization] Localization {'fell back to full image' if meta['detection_failed'] else 'succeeded'}; rendering panels...", flush=True)
    x0, y0, x1, y1 = meta["crop_box"]
    standardized, _, _, _ = _resize_pad(np.asarray(original)[y0:y1, x0:x1],
                                        (np.asarray(ma)[y0:y1, x0:x1] > 0).astype(np.uint8), 768)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes[0, 0].imshow(original); axes[0, 0].set_title("Original")
    axes[0, 1].imshow(original); axes[0,1].add_patch(plt.Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color="lime")); axes[0,1].set_title("Detected crop")
    axes[0, 2].imshow(standardized); axes[0, 2].set_title("Standardized 768×768")
    axes[0, 3].imshow(fundus, cmap="gray"); axes[0, 3].set_title("Fundus mask")
    axes[1, 0].imshow(enhanced); axes[1, 0].set_title("Background-subtracted")
    axes[1, 1].imshow(transformed, cmap="gray"); axes[1, 1].set_title("Transformed MA mask")
    axes[1, 2].imshow(enhanced); axes[1,2].imshow(transformed, cmap="Reds", alpha=.55); axes[1,2].set_title("MA overlay")
    axes[1, 3].imshow(enhanced); [axes[1,3].axvline(i*256,color="white") for i in range(1,3)]; [axes[1,3].axhline(i*256,color="white") for i in range(1,3)]; axes[1,3].set_title("3 x 3 patch grid")
    for ax in axes.flat: ax.axis("off")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True); fig.tight_layout(); fig.savefig(args.output, dpi=150)
    print(f"[visualization] Saved {args.output}", flush=True)
