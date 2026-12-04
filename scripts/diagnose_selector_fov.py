"""Compare coarse and refined predictions around the retinal field of view."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from PIL import Image

from src.data_processing.datasets import RetinalDataset
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.evaluation.valid_region_metrics import estimate_retinal_fov
from src.models.selector import load_selector_checkpoint
from src.pipeline import run_pipeline
from src.selection.strategies import LearnedBenefitSelector, select_probability
from src.training.selector_targets import (
    _load_coarse_checkpoint,
    _load_patch_checkpoint,
    _write_json_atomic,
)

THRESHOLD = 0.5


def summarize(coarse, prediction, fov, truth):
    outside = ~fov
    full = SegmentationMetricsAccumulator(THRESHOLD)
    restricted = SegmentationMetricsAccumulator(THRESHOLD)
    return {
        "outside_positive_pixels": int((prediction & outside).sum()),
        "outside_pixels_added_by_refinement": int((prediction & ~coarse & outside).sum()),
        "outside_pixels_removed_by_refinement": int((coarse & ~prediction & outside).sum()),
        "outside_positive_pixels_retained": int((coarse & prediction & outside).sum()),
        "full_image_metrics": full.update(prediction, truth),
        "fov_restricted_metrics": restricted.update(prediction & fov, truth & fov),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-id", default="IDRiD_73")
    args = parser.parse_args()
    device = torch.device("cuda")
    coarse_model, size, _ = _load_coarse_checkpoint(
        args.plan / "runs/coarse/selector-validation/best_dice.pt", device,
    )
    patch_model, settings, _ = _load_patch_checkpoint(
        args.plan / "runs/patch/selector-validation/best.pt", device,
    )
    model, scaler, meta = load_selector_checkpoint(args.plan / "selector_model/best.pt")
    learned = LearnedBenefitSelector(model, scaler, meta["feature_names"])
    original = RetinalDataset("idrid", "test", mode="original")
    resized = RetinalDataset("idrid", "test", image_size=size)
    lookup = {sample["image_id"]: index for index, sample in enumerate(original.samples)}
    if args.image_id not in lookup:
        parser.error(f"Unknown IDRiD test image: {args.image_id}")
    index = lookup[args.image_id]
    sample = original[index]
    coarse_sample = resized[index]
    image = sample["image"]
    truth = sample["mask"][0].bool()
    fov = estimate_retinal_fov(image)
    patch_size = settings["patch_size"]
    report = {
        "image_id": args.image_id, "threshold": THRESHOLD, "patch_budget": 200,
        "estimated_fov_coverage": fov.float().mean().item(),
        "ground_truth_pixels_excluded": int((truth & ~fov).sum()),
        "comparisons": {},
    }
    outputs = {}
    exports = {}
    for name, selector in (("Coarse probability", select_probability), ("Learned benefit", learned)):
        print(f"Running {name} at budget 200", flush=True)
        result = run_pipeline(
            coarse_model, patch_model, coarse_sample, sample, budget=200,
            patch_size=patch_size, stride=settings["stride"], selector=selector,
            export_fov_mask=True, mask_threshold=THRESHOLD,
        )
        coarse = (result["coarse_probs"][0] >= THRESHOLD).cpu()
        refined = (result["final_probs"][0] >= THRESHOLD).cpu()
        exported = result["final_mask"][0].cpu()
        if (exported & ~fov).any() or (exported[fov] != refined[fov]).any():
            raise RuntimeError(f"{name}: exported mask failed the FOV verification")
        exports[name] = exported
        outputs[name] = (refined, result["selected_coordinates"])
        report["comparisons"][name] = summarize(coarse, refined, fov, truth)
        report["comparisons"][name]["exported_outside_positive_pixels"] = int(
            (exported & ~fov).sum()
        )
    outputs = {"Coarse only": (coarse, []), **outputs}
    report["comparisons"]["Coarse only"] = summarize(coarse, coarse, fov, truth)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, mask in exports.items():
        filename = name.lower().replace(" ", "_") + "_fov_mask.png"
        Image.fromarray((mask.to(torch.uint8) * 255).numpy()).save(args.output / filename)
    _write_json_atomic(args.output / "fov_diagnostic.json", report)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, (name, (mask, coordinates)) in zip(axes, outputs.items(), strict=True):
        ax.imshow(image.permute(1, 2, 0).numpy())
        ax.contour(fov.numpy(), levels=[0.5], colors=["white"], linewidths=0.7)
        for x, y in coordinates:
            ax.add_patch(Rectangle((x, y), patch_size, patch_size, fill=False,
                                   edgecolor="#FFD166", linewidth=0.25, alpha=0.4))
        outside = mask & ~fov
        y, x = outside.nonzero(as_tuple=True)
        ax.scatter(x.numpy(), y.numpy(), color="#00FFFF", s=1, linewidths=0, rasterized=True)
        ax.set_title(name)
        ax.axis("off")
    fig.suptitle(f"{args.image_id} · white: estimated FOV · gold: selected patches · cyan: outside predictions")
    fig.savefig(args.output / "fov_diagnostic.pdf", dpi=200)
    plt.close(fig)

    comparisons = report["comparisons"]
    probability_count = int(comparisons["Coarse probability"]["fov_restricted_metrics"][
        "false_positives_per_image"
    ])
    learned_full_count = int(comparisons["Learned benefit"]["full_image_metrics"][
        "false_positives_per_image"
    ])
    learned_fov_count = int(comparisons["Learned benefit"]["fov_restricted_metrics"][
        "false_positives_per_image"
    ])
    panels = (
        ("Ground truth", truth),
        (f"Coarse probability, FOV ({probability_count} FP)", exports["Coarse probability"]),
        (f"Learned, full image ({learned_full_count} FP)", outputs["Learned benefit"][0]),
        (f"Learned, FOV ({learned_fov_count} FP)", exports["Learned benefit"]),
    )
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.3), layout="constrained")
    rgb = image.permute(1, 2, 0).numpy()
    for ax, (title, mask) in zip(axes, panels, strict=True):
        ax.imshow(rgb)
        ax.contour(fov.numpy(), levels=[0.5], colors="white", linewidths=0.6)
        y, x = mask.nonzero(as_tuple=True)
        ax.scatter(x.numpy(), y.numpy(), color="#00FFFF", s=1, linewidths=0, rasterized=True)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{args.image_id} · budget 200 · cyan: mask pixels · white: estimated retinal FOV")
    fig.savefig(args.output / "fov_export_comparison.pdf", dpi=200)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
