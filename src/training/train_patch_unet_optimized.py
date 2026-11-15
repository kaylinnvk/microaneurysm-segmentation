"""Additive optimized trainer for resuming the Patch U-Net baseline."""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_processing.datasets import PatchDataset, RetinalDataset
from src.evaluation.full_image_optimized import evaluate_full_images
from src.models.patch_unet import PatchUNet, WeightedBCEDiceLoss
from src.training.checkpoints import load_checkpoint, save_checkpoint
from src.training.patch_checkpoint_preflight import (
    baseline_expected_config,
    baseline_model_config,
    inspect_checkpoint,
)
from src.training.train_patch_unet import (
    _should_run_full_validation,
    _stratified_subset_indices,
)


def _epoch(model, loader, criterion, device, optimizer=None):
    """Run one epoch; accumulate detached batch losses without per-batch sync."""
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    batches = 0
    non_blocking = torch.device(device).type == "cuda"
    for batch in loader:
        images = batch["image"].to(device, non_blocking=non_blocking)
        masks = batch["mask"].to(device, non_blocking=non_blocking)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()
        total_loss.add_(loss.detach().to(torch.float64))
        batches += 1
    return (total_loss / max(batches, 1)).item()


def _should_run_patch_validation(epoch: int, interval: int) -> bool:
    return epoch % interval == 0


def _make_loader(dataset, *, batch_size, workers, shuffle=False, generator=None,
                 pin_memory=False):
    options = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": False,
    }
    if generator is not None:
        options["generator"] = generator
    if workers > 0:
        options["prefetch_factor"] = 2
    return DataLoader(**options)


def train(config: dict) -> dict:
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        config["device"] if config["device"] != "auto"
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    if config["resume"] is None or config["best_checkpoint"] is None:
        raise ValueError("optimized resume requires --resume and --best-checkpoint")

    expected_config = baseline_expected_config(
        config["epochs"], config["patch_validation_every"]
    )
    expected_model = baseline_model_config()
    preflight = inspect_checkpoint(
        config["resume"], config["best_checkpoint"], expected_config,
        expected_model, device=str(device),
        allow_missing_rng=config["allow_missing_rng"],
    )
    print("Resume preflight passed:")
    print(json.dumps(preflight, default=str))

    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config["best_checkpoint"], output / "best.pt")

    model = PatchUNet(
        channels=tuple(config["channels"]), norm_groups=config["norm_groups"]
    ).to(device)
    criterion = WeightedBCEDiceLoss(
        config["bce_weight"], config["dice_weight"], config["positive_weight"]
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    train_ds = PatchDataset(
        dataset="ddr", split="train", sampling="balanced",
        patch_size=config["patch_size"], stride=config["stride"],
        patches_per_image=config["patches_per_image"],
        positive_fraction=config["positive_fraction"], seed=seed,
        cache=True, patch_cache=config["patch_cache"],
    )
    valid_patches = PatchDataset(
        dataset="ddr", split="valid", sampling="grid",
        patch_size=config["patch_size"], stride=config["stride"], cache=True,
    )
    subset_indices = _stratified_subset_indices(
        valid_patches, config["patch_validation_samples"], seed + 1
    )
    patch_valid_subset = Subset(valid_patches, subset_indices)
    print(
        f"Patch validation patches: {len(valid_patches)} original, "
        f"{len(patch_valid_subset)} selected; validation frequency: "
        f"every {config['patch_validation_every']} epoch(s)"
    )
    valid_images = RetinalDataset("ddr", "valid", mode="original")
    print(
        f"Exhaustive full-image validation: {len(valid_images)} images; "
        f"{len(valid_patches)} patches on the matching 256/128 grid"
    )
    if len(valid_images) != 149:
        raise ValueError(
            f"Expected exhaustive DDR validation over 149 images; found {len(valid_images)}"
        )

    generator = torch.Generator().manual_seed(seed)
    pin_memory = device.type == "cuda"
    train_loader = _make_loader(
        train_ds, batch_size=config["batch_size"], workers=config["workers"],
        shuffle=True, generator=generator, pin_memory=pin_memory,
    )
    valid_loader = _make_loader(
        patch_valid_subset, batch_size=config["batch_size"],
        workers=config["workers"], pin_memory=pin_memory,
    )

    checkpoint = load_checkpoint(
        config["resume"], model, optimizer, device, generator=generator
    )
    start_epoch = checkpoint["epoch"] + 1
    best_dice = float(checkpoint["best_full_image_dice"])
    history = []
    for epoch in range(start_epoch, config["epochs"] + 1):
        train_loss = _epoch(model, train_loader, criterion, device, optimizer)
        patch_validation_due = _should_run_patch_validation(
            epoch, config["patch_validation_every"]
        )
        patch_valid_loss = (
            _epoch(model, valid_loader, criterion, device)
            if patch_validation_due else None
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "patch_valid_loss": patch_valid_loss,
            "patch_validation_evaluated": patch_validation_due,
        }
        if _should_run_full_validation(
            epoch, config["epochs"], config["full_validation_every"]
        ):
            full_metrics = evaluate_full_images(
                model, valid_images, config["patch_size"], config["stride"],
                config["batch_size"], config["threshold"], device,
            )
            if len(full_metrics["image_ids"]) != 149:
                raise RuntimeError(
                    "Full-image validation did not evaluate all 149 DDR-valid images"
                )
            record["full_image"] = full_metrics
            if full_metrics["dice"] > best_dice:
                best_dice = full_metrics["dice"]
                save_checkpoint(
                    output / "best.pt", model, optimizer, epoch, config,
                    full_metrics, best_dice, generator,
                )
        record["best_full_image_dice"] = best_dice
        save_checkpoint(
            output / "latest.pt", model, optimizer, epoch, config,
            record, best_dice, generator,
        )
        history.append(record)
        print(json.dumps(record, default=str))
    return {"history": history, "best_full_image_dice": best_dice}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--patches-per-image", type=int, default=32)
    parser.add_argument("--positive-fraction", type=float, default=0.5)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--patch-validation-samples", type=int, default=8192)
    parser.add_argument("--patch-validation-every", type=int, default=1)
    parser.add_argument("--full-validation-every", type=int, default=5)
    parser.add_argument("--channels", type=lambda value: [int(v) for v in value.split(",")],
                        default=[16, 32, 64, 128])
    parser.add_argument("--norm-groups", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", required=True)
    parser.add_argument("--best-checkpoint", required=True)
    parser.add_argument("--patch-cache", action="store_true")
    parser.add_argument("--allow-missing-rng", action="store_true")
    args = vars(parser.parse_args())
    if (args["epochs"] <= 0 or args["batch_size"] <= 0 or args["workers"] < 0
            or args["patch_validation_samples"] <= 0
            or args["patch_validation_every"] <= 0
            or args["full_validation_every"] <= 0):
        parser.error("epoch, batch, worker and validation values are invalid")
    if tuple(args["channels"]) != (16, 32, 64, 128) or args["norm_groups"] != 8:
        parser.error("this additive optimized trainer is locked to the baseline architecture")
    train(args)


if __name__ == "__main__":
    main()
