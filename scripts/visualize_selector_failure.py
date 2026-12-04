"""Find and visualize an IDRiD case with excess learned-selector false positives."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from src.data_processing.datasets import RetinalDataset
from src.evaluation.metrics import (
    SegmentationMetricsAccumulator,
    SegmentationMetricTarget,
)
from src.models.selector import load_selector_checkpoint
from src.pipeline import run_pipeline
from src.selection.strategies import LearnedBenefitSelector, select_probability
from src.training.selector_targets import (
    _load_coarse_checkpoint,
    _load_patch_checkpoint,
    _write_json_atomic,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    coarse, image_size, _ = _load_coarse_checkpoint(
        args.plan / "runs/coarse/selector-validation/best_dice.pt", device,
    )
    patch, settings, _ = _load_patch_checkpoint(
        args.plan / "runs/patch/selector-validation/best.pt", device,
    )
    model, scaler, meta = load_selector_checkpoint(args.plan / "selector_model/best.pt")
    learned = LearnedBenefitSelector(model, scaler, meta["feature_names"])
    resized = RetinalDataset("idrid", "test", image_size=image_size)
    original = RetinalDataset("idrid", "test", mode="original")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "idrid_k200_progress.json"
    rows = json.loads(checkpoint.read_text(encoding="utf-8"))["rows"] if checkpoint.exists() else []

    def compare(index):
        sample = original[index]
        coarse_sample = resized[index]
        target = SegmentationMetricTarget.from_tensor(sample["mask"])
        predictions = {}
        counts = {}
        for name, selector in (("probability", select_probability), ("learned", learned)):
            result = run_pipeline(
                coarse, patch, coarse_sample, sample, budget=200,
                patch_size=settings["patch_size"], stride=settings["stride"],
                patch_batch_size=8, selector=selector,
            )
            mask = (result["final_probs"] >= 0.5).cpu()
            accumulator = SegmentationMetricsAccumulator(0.5)
            accumulator.update(mask, target)
            counts[name] = accumulator.false_positives
            predictions[name] = mask[0].numpy()
        return sample, target, predictions, counts

    for index in tqdm(
        range(len(rows), len(original)), total=len(original), initial=len(rows),
        desc="Checking IDRiD cases", unit="image", disable=False,
    ):
        sample, _, _, counts = compare(index)
        rows.append({
            "image_id": sample["image_id"], "probability_fp": counts["probability"],
            "learned_fp": counts["learned"],
            "learned_minus_probability_fp": counts["learned"] - counts["probability"],
        })
        _write_json_atomic(checkpoint, {"rows": rows})

    with (args.output / "idrid_k200_per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best_index, best = max(
        enumerate(rows), key=lambda item: item[1]["learned_minus_probability_fp"],
    )
    if best["learned_minus_probability_fp"] <= 0:
        print("No positive false-positive gap was found")
        return
    sample, target, predictions, counts = compare(best_index)
    image_id, rgb, truth = sample["image_id"], sample["image"], target.mask
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    image = rgb.permute(1, 2, 0).numpy()
    panels = [
        ("Fundus image", None),
        ("Ground truth", truth),
        (f"Coarse probability ({counts['probability']} FP)", predictions["probability"]),
        (f"Learned benefit ({counts['learned']} FP)", predictions["learned"]),
    ]
    for ax, (label, mask) in zip(axes, panels, strict=True):
        ax.imshow(image)
        if mask is not None:
            # Use pixel coordinates across all panels. Mark foreground visibly at page scale.
            y, x = mask.nonzero()
            ax.scatter(x, y, s=1, color="#00FFFF", alpha=0.65, linewidths=0,
                       rasterized=True)
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"{image_id} · IDRiD test · budget 200 · cyan marks mask pixels")
    fig.savefig(args.output / "idrid_k200_failure.pdf", dpi=200)
    plt.close(fig)
    print(f"Selected {image_id}: learned {counts['learned']} FP; "
          f"coarse probability {counts['probability']} FP")


if __name__ == "__main__":
    main()
