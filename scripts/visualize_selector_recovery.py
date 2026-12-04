"""Find a DDR test lesion overlapped by learned refinement but missed by coarse inference."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.data_processing.datasets import RetinalDataset
from src.evaluation.metrics import SegmentationMetricTarget
from src.models.selector import load_selector_checkpoint
from src.pipeline import run_pipeline
from src.selection.strategies import LearnedBenefitSelector
from src.training.selector_targets import (
    _load_coarse_checkpoint,
    _load_patch_checkpoint,
    _write_json_atomic,
)

THRESHOLD = 0.5
BUDGET = 50


def find_recovered_lesion(target, coarse, refined):
    """Return one ground-truth component with refined overlap and zero coarse overlap."""
    labels = target.component_labels
    missed = np.setdiff1d(np.unique(labels[refined]), np.unique(labels[coarse]))
    recovered = missed[missed != 0]
    return int(recovered[0]) if recovered.size else None


def save_figure(path, sample, lesion, coarse, refined):
    y, x = lesion.nonzero()
    height, width = lesion.shape
    top, bottom = max(0, y.min() - 64), min(height, y.max() + 65)
    left, right = max(0, x.min() - 64), min(width, x.max() + 65)
    region = np.s_[top:bottom, left:right]
    rgb = sample["image"].permute(1, 2, 0).numpy()[region]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), layout="constrained")
    for ax, label, mask in zip(
        axes, ("Original crop", "Ground-truth lesion", "Coarse only", "Learned refinement"),
        (None, lesion, coarse, refined), strict=True,
    ):
        ax.imshow(rgb)
        if mask is not None:
            ys, xs = mask[region].nonzero()
            ax.scatter(xs, ys, marker="s", s=2, color="#00FFFF", linewidths=0, alpha=0.65)
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"{sample['image_id']} · DDR test · budget {BUDGET} · threshold {THRESHOLD}")
    fig.savefig(path, format="pdf", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    progress = args.output / "ddr_k50_recovery_progress.json"
    figure = args.output / "ddr_k50_recovery.pdf"
    state = (
        json.loads(progress.read_text(encoding="utf-8"))
        if progress.exists() else {"next_index": 0}
    )
    if state.get("image_id") and figure.is_file():
        print(f"Recovery figure already saved for {state['image_id']} at {figure}")
        return

    device = torch.device(args.device)
    coarse, image_size, _ = _load_coarse_checkpoint(
        args.plan / "runs/coarse/selector-validation/best_dice.pt", device,
    )
    patch, settings, _ = _load_patch_checkpoint(
        args.plan / "runs/patch/selector-validation/best.pt", device,
    )
    model, scaler, meta = load_selector_checkpoint(args.plan / "selector_model/best.pt")
    learned = LearnedBenefitSelector(model, scaler, meta["feature_names"])
    resized = RetinalDataset("ddr", "test", image_size=image_size)
    original = RetinalDataset("ddr", "test", mode="original")
    start = state["next_index"]
    with tqdm(total=len(original), initial=start, desc="Searching DDR", unit="image",
              disable=False) as bar:
        for index in range(start, len(original)):
            sample = original[index]
            target = SegmentationMetricTarget.from_tensor(sample["mask"])
            if target.component_count:
                result = run_pipeline(
                    coarse, patch, resized[index], sample, budget=BUDGET,
                    patch_size=settings["patch_size"], stride=settings["stride"],
                    patch_batch_size=8, selector=learned,
                )
                coarse_mask = (result["coarse_probs"][0] >= THRESHOLD).cpu().numpy()
                refined_mask = (result["final_probs"][0] >= THRESHOLD).cpu().numpy()
                component = find_recovered_lesion(target, coarse_mask, refined_mask)
                if component is not None:
                    lesion = target.component_labels == component
                    save_figure(figure, sample, lesion, coarse_mask, refined_mask)
                    _write_json_atomic(progress, {
                        "next_index": index, "image_id": sample["image_id"],
                        "component_label": component,
                        "coarse_overlap_pixels": 0,
                        "refined_overlap_pixels": int(np.count_nonzero(lesion & refined_mask)),
                    })
                    bar.update()
                    print(f"Saved recovery for {sample['image_id']} to {figure}", flush=True)
                    return
            _write_json_atomic(progress, {"next_index": index + 1})
            bar.update()
    print("No recovered ground-truth lesion was found at budget 50.")


if __name__ == "__main__":
    main()
