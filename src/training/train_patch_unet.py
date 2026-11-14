"""Train the original-resolution Patch U-Net on DDR train/valid only."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data_processing.datasets import PatchDataset, RetinalDataset
from src.evaluation.full_image import evaluate_full_images
from src.models.patch_unet import PatchUNet, WeightedBCEDiceLoss
from src.training.checkpoints import load_checkpoint, save_checkpoint


def _epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    batches = 0
    for batch in loader:
        images, masks = batch["image"].to(device), batch["mask"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()
        total += loss.detach().item()
        batches += 1
    return total / max(batches, 1)


def train(config: dict) -> dict:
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
    train_ds = PatchDataset(dataset="ddr", split="train", sampling="balanced",
                            patch_size=config["patch_size"], stride=config["stride"],
                            patches_per_image=config["patches_per_image"],
                            positive_fraction=config["positive_fraction"], seed=seed,
                            cache=True, patch_cache=config["patch_cache"])
    valid_patches = PatchDataset(dataset="ddr", split="valid", sampling="grid",
                                 patch_size=config["patch_size"], stride=config["stride"],
                                 cache=True)
    valid_images = RetinalDataset("ddr", "valid", mode="original")
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True,
                              num_workers=config["workers"], generator=generator)
    valid_loader = DataLoader(valid_patches, batch_size=config["batch_size"], shuffle=False,
                              num_workers=config["workers"])
    output = Path(config["output_dir"])
    best_dice = float("-inf")
    start_epoch = 1
    if config["resume"]:
        saved = load_checkpoint(
            config["resume"], model, optimizer, device, generator=generator
        )
        start_epoch = int(saved["epoch"]) + 1
        best_dice = float(saved.get("best_full_image_dice", float("-inf")))
    history = []
    for epoch in range(start_epoch, config["epochs"] + 1):
        train_loss = _epoch(model, train_loader, criterion, device, optimizer)
        valid_loss = _epoch(model, valid_loader, criterion, device)
        record = {"epoch": epoch, "train_loss": train_loss,
                  "patch_valid_loss": valid_loss}
        validate_full = epoch % config["full_validation_every"] == 0 or epoch == config["epochs"]
        if validate_full:
            metrics = evaluate_full_images(model, valid_images, config["patch_size"],
                                           config["stride"], config["batch_size"],
                                           config["threshold"], device)
            record["full_image"] = metrics
            if metrics["dice"] > best_dice:
                best_dice = metrics["dice"]
                save_checkpoint(output / "best.pt", model, optimizer, epoch,
                                config, metrics, best_dice, generator)
        save_checkpoint(output / "latest.pt", model, optimizer, epoch,
                        config, record, best_dice, generator)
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
    parser.add_argument("--full-validation-every", type=int, default=4)
    parser.add_argument("--channels", type=_parse_channels, default=[16, 32, 64, 128])
    parser.add_argument("--norm-groups", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/patch_unet")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--patch-cache", action="store_true")
    args = vars(parser.parse_args())
    if args["epochs"] < 1 or args["batch_size"] < 1 or args["full_validation_every"] < 1:
        parser.error("epochs, batch size and validation interval must be positive")
    train(args)


if __name__ == "__main__":
    main()
