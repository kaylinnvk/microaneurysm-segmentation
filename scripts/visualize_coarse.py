import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.models.coarse_unet import CoarseUNet


ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.limit < 1 or not 0 <= args.threshold <= 1:
        parser.error("limit must be positive and threshold in [0,1]")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CoarseUNet(**checkpoint["settings"]["model"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    coarse_dataset = RetinalDataset(
        "ddr",
        "valid",
        mode="coarse",
        image_size=tuple(checkpoint["settings"]["image_size"]),
        root=ROOT,
    )
    original_dataset = RetinalDataset("ddr", "valid", mode="original", root=ROOT)

    output = checkpoint_path.parent / (
        f"visual_checks_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output.mkdir(parents=True, exist_ok=False)

    threshold = args.threshold
    print("Saved epoch:", checkpoint["epoch"], flush=True)
    print("Saving figures to:", output, flush=True)

    with torch.inference_mode():
        for index in range(min(args.limit, len(coarse_dataset))):
            print(
                f"Processing image {index + 1}/"
                f"{min(args.limit, len(coarse_dataset))}...",
                flush=True,
            )

            coarse = coarse_dataset[index]
            original = original_dataset[index]
            assert coarse["image_id"] == original["image_id"]

            logits = model(coarse["image"][None].to(device))
            coarse_probs = logits.sigmoid()[0].cpu()

            # Restore probabilities, then threshold at original resolution.
            probability = restore_probability_map(
                coarse_probs, coarse["metadata"]
            ).squeeze(0).numpy()

            image = original["image"].permute(1, 2, 0).numpy()
            truth = original["mask"].squeeze(0).numpy() > 0
            prediction = probability > threshold

            height, width = truth.shape
            assert probability.shape == truth.shape

            # Choose a reproducible lesion-centred crop for inspection.
            # Ground truth is used only to select this display crop.
            ys, xs = np.nonzero(truth)
            if len(ys):
                position = len(ys) // 2
                center_y = int(ys[position])
                center_x = int(xs[position])
                crop_label = "lesion-centred crop"
            else:
                center_y, center_x = height // 2, width // 2
                crop_label = "centre crop; empty ground truth"

            crop_h = min(256, height)
            crop_w = min(256, width)
            top = max(0, min(center_y - crop_h // 2, height - crop_h))
            left = max(0, min(center_x - crop_w // 2, width - crop_w))
            crop = np.s_[top:top + crop_h, left:left + crop_w]

            fig, axes = plt.subplots(2, 4, figsize=(16, 8))

            panels = [
                (image, "RGB image", None),
                (truth, "Ground-truth mask", "gray"),
                (probability, "Lesion probability", "magma"),
                (prediction, f"Prediction > {threshold:g}", "gray"),
            ]

            for column, (array, title, cmap) in enumerate(panels):
                for row in range(2):
                    shown = array if row == 0 else array[crop]
                    options = {"cmap": cmap} if cmap else {}
                    if column > 0:
                        options.update(vmin=0, vmax=1)
                    axes[row, column].imshow(
                        shown, interpolation="nearest", **options
                    )
                    axes[row, column].set_title(
                        title if row == 0 else f"{title} — zoom"
                    )
                    axes[row, column].axis("off")

            fig.suptitle(
                f"{original['image_id']} | epoch {checkpoint['epoch']} | "
                f"original resolution | {crop_label}\n"
                f"Crop: x={left}, y={top}, "
                f"width={crop_w}, height={crop_h}"
            )
            fig.tight_layout(rect=(0, 0, 1, 0.92))

            filename = output / f"{original['image_id']}.png"
            fig.savefig(filename, dpi=150)
            plt.close(fig)

            print("Saved:", filename, flush=True)

    print("\nFinished. Dataset and checkpoints were unchanged.", flush=True)


if __name__ == "__main__":
    main()