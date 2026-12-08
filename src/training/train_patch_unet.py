"""Train the original-resolution Patch U-Net on DDR train/valid only."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data_processing.datasets import PatchDataset, RetinalDataset
from src.evaluation.full_image_optimized import evaluate_full_images
from src.models.patch_unet import PatchUNet, WeightedBCEDiceLoss
from src.training.checkpoints import load_checkpoint, save_checkpoint


def _stratified_subset_indices(dataset, sample_count: int, seed: int) -> list[int]:
    """Select a fixed, proportional, image-stratified subset without replacement."""
    if sample_count <= 0:
        raise ValueError("patch validation sample count must be positive")
    entries = getattr(dataset, "patches", None)
    if entries is None:
        raise ValueError("validation dataset must expose patch image_id metadata")
    if len(entries) != len(dataset):
        raise ValueError("validation patch metadata length does not match dataset")
    if sample_count >= len(entries):
        return list(range(len(entries)))

    groups: dict[str, list[int]] = {}
    for index, entry in enumerate(entries):
        image_id = entry.get("image_id")
        if image_id is None:
            raise ValueError("every validation patch must have an image_id")
        groups.setdefault(image_id, []).append(index)

    counts = [len(indices) for indices in groups.values()]
    allocations = [0] * len(groups)
    if sample_count >= len(groups):
        allocations = [1] * len(groups)
    remaining = sample_count - sum(allocations)

    while remaining > 0:
        capacities = [count - allocated for count, allocated in zip(counts, allocations)]
        total_capacity = sum(capacities)
        quotas = [remaining * capacity / total_capacity for capacity in capacities]
        additions = [min(capacity, int(quota)) for capacity, quota in zip(capacities, quotas)]
        for index, addition in enumerate(additions):
            allocations[index] += addition
        remaining -= sum(additions)
        if remaining == 0:
            break
        fractional_order = sorted(
            range(len(groups)),
            key=lambda index: (-(quotas[index] - int(quotas[index])), index),
        )
        for index in fractional_order:
            if remaining == 0:
                break
            if allocations[index] < counts[index]:
                allocations[index] += 1
                remaining -= 1

    generator = torch.Generator().manual_seed(seed)
    selected = []
    for (_, indices), count in zip(groups.items(), allocations):
        order = torch.randperm(len(indices), generator=generator)[:count].tolist()
        selected.extend(indices[position] for position in order)
    if len(selected) > 1:
        order = torch.randperm(len(selected), generator=generator).tolist()
        selected = [selected[position] for position in order]
    return selected


def _should_run_full_validation(epoch: int, epochs: int, interval: int) -> bool:
    return epoch % interval == 0 or epoch == epochs


def _should_run_patch_validation(epoch: int, interval: int) -> bool:
    return epoch % interval == 0


def _epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    label="epoch",
    scaler=None,
    amp_enabled=False,
):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros((), dtype=torch.float64, device=device)
    batches = 0
    total_batches = len(loader)
    progress_interval = max(1, total_batches // 10)
    non_blocking = torch.device(device).type == "cuda"
    for batch_index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=non_blocking)
        masks = batch["mask"].to(device, non_blocking=non_blocking)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                torch.device(device).type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(images)
            loss = criterion(logits.float(), masks.float())
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        total.add_(loss.detach().to(torch.float64))
        batches += 1
        if batch_index % progress_interval == 0 or batch_index == total_batches:
            print(f"[{label}] batch {batch_index}/{total_batches}", flush=True)
    return (total / max(batches, 1)).item()


def train(config: dict) -> dict:
    preprocessing = config.get("preprocessing", "baseline")
    print(f"[setup] Preprocessing: {preprocessing}; device requested: {config['device']}", flush=True)
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(config["device"] if config["device"] != "auto"
                          else "cuda" if torch.cuda.is_available() else "cpu")
    model = PatchUNet(channels=tuple(config["channels"]),
                      norm_groups=config["norm_groups"]).to(device)
    criterion = WeightedBCEDiceLoss(config["bce_weight"], config["dice_weight"],
                                    config["positive_weight"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    amp_enabled = bool(config["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    print("[setup] Building training patch dataset...", flush=True)
    train_ds = PatchDataset(dataset="ddr", split="train", sampling="balanced",
                            patch_size=config["patch_size"], stride=config["stride"],
                            patches_per_image=config["patches_per_image"],
                            positive_fraction=config["positive_fraction"], seed=seed,
                            cache=True, patch_cache=config["patch_cache"],
                            preprocessing=preprocessing)
    print(f"[setup] Training dataset ready: {len(train_ds)} patches.", flush=True)
    print("[setup] Building validation patch dataset...", flush=True)
    valid_patches = PatchDataset(dataset="ddr", split="valid", sampling="grid",
                                 patch_size=config["patch_size"], stride=config["stride"],
                                 cache=True, preprocessing=preprocessing)
    print(f"[setup] Validation dataset ready: {len(valid_patches)} patches.", flush=True)
    subset_indices = _stratified_subset_indices(
        valid_patches, config["patch_validation_samples"], seed + 1
    )
    patch_valid_subset = Subset(valid_patches, subset_indices)
    print(
        f"Patch validation patches: {len(valid_patches)} original, "
        f"{len(patch_valid_subset)} selected"
    )
    valid_images = RetinalDataset("ddr", "valid", mode=("paper" if preprocessing == "paper" else "original"),
                                  image_size=(768, 768))
    generator = torch.Generator().manual_seed(seed)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["workers"], generator=generator,
                              pin_memory=pin_memory)
    valid_loader = DataLoader(patch_valid_subset, batch_size=config["batch_size"], shuffle=False,
                              num_workers=config["workers"], pin_memory=pin_memory)
    output = Path(config["output_dir"])
    best_dice = float("-inf")
    start_epoch = 1
    if config["resume"]:
        saved = load_checkpoint(
            config["resume"], model, optimizer, device, generator=generator,
            expected_preprocessing=preprocessing,
            scaler=scaler,
        )
        start_epoch = int(saved["epoch"]) + 1
        best_dice = float(saved.get("best_full_image_dice", float("-inf")))
    history = []
    for epoch in range(start_epoch, config["epochs"] + 1):
        print(f"[epoch {epoch}/{config['epochs']}] Training...", flush=True)
        train_loss = _epoch(
            model, train_loader, criterion, device, optimizer,
            f"epoch {epoch} train", scaler, amp_enabled,
        )
        validate_patches = _should_run_patch_validation(
            epoch, config["patch_validation_every"]
        )
        valid_loss = None
        if validate_patches:
            print(f"[epoch {epoch}/{config['epochs']}] Patch validation...", flush=True)
            valid_loss = _epoch(
                model, valid_loader, criterion, device,
                label=f"epoch {epoch} validation",
                scaler=scaler, amp_enabled=amp_enabled,
            )
        record = {"epoch": epoch, "train_loss": train_loss,
                  "patch_valid_loss": valid_loss,
                  "patch_validation_evaluated": validate_patches}
        validate_full = _should_run_full_validation(
            epoch, config["epochs"], config["full_validation_every"]
        )
        if validate_full:
            print(f"[epoch {epoch}/{config['epochs']}] Full-image validation...", flush=True)
            metrics = evaluate_full_images(model, valid_images, config["patch_size"],
                                           config["stride"], config["batch_size"],
                                           config["threshold"], device)
            record["full_image"] = metrics
            if metrics["dice"] > best_dice:
                best_dice = metrics["dice"]
                save_checkpoint(output / "best.pt", model, optimizer, epoch,
                                config, metrics, best_dice, generator, scaler)
        save_checkpoint(output / "latest.pt", model, optimizer, epoch,
                        config, record, best_dice, generator, scaler)
        record["best_full_image_dice"] = best_dice
        history.append(record)
        print(json.dumps(record, default=str))
    return {"history": history, "best_full_image_dice": best_dice}


def _parse_channels(value: str) -> list[int]:
    try:
        result = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("channels must be comma-separated integers") from exc
    if len(result) < 2 or any(width <= 0 for width in result):
        raise argparse.ArgumentTypeError("channels needs two or more positive widths")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--channels", type=_parse_channels, default=[16, 32, 64, 128])
    parser.add_argument("--norm-groups", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/patch_unet")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--patch-cache", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--preprocessing", choices=("baseline", "paper"), default="baseline")
    args = vars(parser.parse_args())
    if (args["epochs"] < 1 or args["batch_size"] < 1
            or args["full_validation_every"] < 1
            or args["patch_validation_samples"] <= 0
            or args["patch_validation_every"] < 1):
        parser.error("epochs, batch size, validation interval and validation sample count must be positive")
    train(args)


if __name__ == "__main__":
    main()
