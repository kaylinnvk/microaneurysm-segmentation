"""Train coarse U-Net on DDR train; validate using DDR valid."""

import argparse
import math
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, get_worker_info
from tqdm import tqdm

from src.data_processing.datasets import RetinalDataset
from src.models.coarse_unet import CoarseUNet
from src.training.coarse_loss import masked_loss
from src.training.coarse_io import (
    append_diagnostic,
    atomic_save,
    determinism_settings,
    diagnostic_runtime,
    enable_strict_determinism,
    fingerprints,
    git_revision,
    prepare_run,
    publish_epoch,
    restore_rng,
    rng_state,
    seed_all,
    tensor_fingerprint,
)


ROOT = Path(__file__).resolve().parents[2]
PLATEAU_POLICIES = {
    "plateau": ("valid_resized_dice", "max"),
    "plateau-loss": ("valid_loss", "min"),
}
PLATEAU_OPTIONS = {
    "factor": 0.5,
    "patience": 5,
    "threshold": 0.0,
    "threshold_mode": "abs",
    "min_lr": 1e-6,
}


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)

    transform = get_worker_info().dataset.transform
    if transform is not None:
        transform.set_random_seed(seed)


def make_loader(dataset, settings, epoch, training):
    # Recreate shuffle and worker seeds from the epoch number.
    seed = (
        settings["seed"] + 2 * epoch + int(not training)
    ) % (2**32)

    if dataset.transform is not None:
        dataset.transform.set_random_seed(seed)

    options = {
        "batch_size": settings["batch_size"],
        "shuffle": training,
        "num_workers": settings["workers"],
        "pin_memory": settings["device"].startswith("cuda"),
        "generator": torch.Generator().manual_seed(seed),
        "worker_init_fn": seed_worker,
    }

    if settings["workers"]:
        options.update(
            prefetch_factor=2,
            persistent_workers=False,
        )

    return DataLoader(dataset, **options)


def run_epoch(
    model, loader, device, optimizer, scaler, settings, *,
    diagnostic_path=None, diagnostic_batches=0, epoch=None,
):
    training = optimizer is not None
    model.train(training)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()

    # Accumulate metrics on the device instead of reading every
    # individual metric back to the CPU for every batch.
    totals = torch.zeros(
        4, dtype=torch.float64, device=device
    )
    images = skipped = updates = 0

    batches = min(
        len(loader),
        settings["max_batches"] or len(loader),
    )
    iterator = iter(loader)

    for batch_index in tqdm(
        range(1, batches + 1),
        desc="Train" if training else "Valid",
    ):
        batch = next(iterator)
        log_batch = (
            training and diagnostic_path is not None
            and batch_index <= diagnostic_batches
        )
        if log_batch:
            skipped_before = skipped
        image, target, valid = [
            batch[key].to(device, non_blocking=True)
            for key in ("image", "mask", "valid_mask")
        ]

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device.type,
                dtype=torch.float16,
                enabled=settings["amp"],
            ):
                logits = model(image)
                loss = masked_loss(
                    logits,
                    target,
                    valid,
                    settings["positive_weight"],
                )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite loss; stopped before updating weights."
                )

            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    1.0,
                    error_if_nonfinite=False,
                )

                if torch.isfinite(norm).item():
                    scaler.step(optimizer)
                    scaler.update()
                    updates += 1

                elif settings["amp"]:
                    optimizer.zero_grad(set_to_none=True)
                    # unscale_ recorded any non-finite gradient. Let AMP
                    # apply its backoff and reset its growth tracker.
                    previous_scale = scaler.get_scale()
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        raise RuntimeError("Gradient norm overflow with finite gradients.")
                    skipped += 1
                    tqdm.write(
                        "Skipped invalid gradient update; "
                        "reduced AMP scale."
                    )

                else:
                    raise RuntimeError(
                        "Non-finite gradients without AMP."
                    )

        if log_batch:
            # Inspect the collated CPU batch already consumed by training.
            append_diagnostic(
                diagnostic_path, event="train_batch", epoch=epoch,
                batch=batch_index, image_ids=list(batch["image_id"]),
                sha256={
                    key: tensor_fingerprint({key: batch[key]})
                    for key in ("image", "mask", "valid_mask")
                },
                learning_rate=optimizer.param_groups[0]["lr"],
                loss=loss.detach().item(),
                skipped_update=skipped > skipped_before,
            )

        with torch.no_grad():
            # Resized pixel Dice at probability >= 0.5.
            valid_pixels = valid.bool()
            pred = (logits >= 0) & valid_pixels
            truth = (target > 0) & valid_pixels
            count = image.shape[0]

            totals += torch.stack([
                loss.detach().double() * count,
                (pred & truth).sum().double(),
                pred.sum().double(),
                truth.sum().double(),
            ])
            images += count

    # Release workers, including after a limited trial.
    del iterator

    if training and not updates:
        raise RuntimeError("No optimizer updates in this epoch. Check AMP and gradients.")

    loss_sum, overlap, predicted, actual = totals.cpu().tolist()
    seconds = time.perf_counter() - started

    return {
        "loss": loss_sum / images,
        "resized_dice": (
            2 * overlap / (predicted + actual)
            if predicted + actual else 1.0
        ),
        "images": images,
        "seconds": seconds,
        "images_per_second": images / seconds,
        "skipped_updates": skipped,
        "optimizer_updates": updates,
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
            if device.type == "cuda" else 0.0
        ),
    }


def main(args):
    with (ROOT / "configs/data.yaml").open() as handle:
        data = yaml.safe_load(handle)

    with (ROOT / "configs/experiment.yaml").open() as handle:
        config = yaml.safe_load(handle)

    requested = config["runtime"]["device"]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "auto" else requested
    )
    if args.deterministic:
        enable_strict_determinism(device)

    transform = None
    packages = ["torch", "numpy", "Pillow"]
    if args.augmentation != "none":
        from src.data_processing.augmentation import get_augmentation

        transform = get_augmentation(
            "train", geometric=True, photometric=args.augmentation == "all"
        )
        packages.append("albumentationsx")

    scheduler_settings = None
    if args.scheduler != "none":
        monitor, mode = PLATEAU_POLICIES[args.scheduler]
        scheduler_settings = {
            "name": "ReduceLROnPlateau",
            "monitor": monitor,
            "options": {**PLATEAU_OPTIONS, "mode": mode},
        }

    settings = {
        "format_version": 4,
        "seed": args.seed if args.seed is not None else int(config["experiment"]["seed"]),
        "epochs": (
            args.epochs if args.epochs is not None
            else int(config["training"]["epochs"])
        ),
        "batch_size": args.batch_size,
        "workers": (
            args.workers if args.workers is not None
            else int(config["runtime"]["num_workers"])
        ),
        "learning_rate": float(
            config["training"]["learning_rate"]
        ),
        "weight_decay": 1e-4,
        "positive_weight": args.positive_weight,
        "model": {"base_channels": 16},
        "image_size": list(
            data["preprocessing"]["image_size"]
        ),
        "augmentation": args.augmentation,
        "augmentation_transform": transform.to_dict() if transform is not None else None,
        "scheduler": scheduler_settings,
        "amp": device.type == "cuda" and not args.no_amp,
        "device": str(device),
        "max_batches": args.max_batches,
        "loss": "masked weighted BCE + per-image soft Dice",
        "diagnostic_threshold": (
            "probability >= 0.5 at resized resolution"
        ),
        "versions": {name: version(name) for name in packages},
        "source_hashes": fingerprints(ROOT),
        "git_commit": git_revision(ROOT),
    }
    if args.deterministic:
        settings["determinism"] = determinism_settings()

    if (
        settings["epochs"] < 1
        or settings["batch_size"] < 1
        or settings["workers"] < 0
    ):
        raise ValueError(
            "Epochs/batch size must be positive; "
            "workers must be nonnegative."
        )

    datasets = {
        split: RetinalDataset(
            "ddr",
            split,
            mode="coarse",
            image_size=tuple(settings["image_size"]),
            root=ROOT,
            transform=transform if split == "train" else None,
        )
        for split in ("train", "valid")
    }

    # All policies start with the same weights, independent of transform setup.
    seed_all(settings["seed"])
    model = CoarseUNet(**settings["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"],
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, **scheduler_settings["options"]
        )
        if scheduler_settings is not None else None
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=settings["amp"]
    )

    directory, saved = prepare_run(
        ROOT,
        config["output"]["directory"],
        settings,
        args.resume,
        output_dir=args.output_dir,
    )

    history = []
    start = 1
    best_loss = float("inf")
    best_dice = float("-inf")

    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])

        history = saved["history"]
        start = saved["epoch"] + 1
        best_loss = saved["best_valid_loss"]
        best_dice = saved["best_valid_dice"]

        restore_rng(saved["rng_state"])
        publish_epoch(directory, saved)

    diagnostic_path = None
    if args.diagnostic_batches:
        diagnostic_path = directory / "diagnostics.jsonl"
        append_diagnostic(
            diagnostic_path, event="start", start_epoch=start,
            git_commit=settings["git_commit"], seed=settings["seed"],
            batch_size=settings["batch_size"], workers=settings["workers"],
            amp=settings["amp"], augmentation=settings["augmentation"],
            deterministic_requested=args.deterministic,
            scheduler=scheduler_settings, diagnostic_batches=args.diagnostic_batches,
            initial_model_sha256=tensor_fingerprint(model.state_dict()),
            runtime=diagnostic_runtime(device),
        )

    print(
        f"Device: {device}; AMP: {settings['amp']}; "
        f"outputs: {directory}",
        flush=True,
    )
    print(
        f"Train: {len(datasets['train'])}; "
        f"valid: {len(datasets['valid'])}; "
        f"batch: {settings['batch_size']}; "
        f"workers: {settings['workers']}; "
        f"positive weight: {settings['positive_weight']}",
        flush=True,
    )

    for epoch in range(start, settings["epochs"] + 1):
        print(
            f"\nEpoch {epoch}/{settings['epochs']}",
            flush=True,
        )
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"]}

        for split in ("train", "valid"):
            loader = make_loader(
                datasets[split],
                settings,
                epoch,
                split == "train",
            )
            stats = run_epoch(
                model,
                loader,
                device,
                optimizer if split == "train" else None,
                scaler,
                settings,
                diagnostic_path=diagnostic_path,
                diagnostic_batches=args.diagnostic_batches,
                epoch=epoch,
            )
            row.update({
                f"{split}_{key}": value
                for key, value in stats.items()
            })

        if scheduler is not None:
            scheduler.step(row[scheduler_settings["monitor"]])
        row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
        better_loss = row["valid_loss"] < best_loss
        better_dice = row["valid_resized_dice"] > best_dice

        best_loss = min(best_loss, row["valid_loss"])
        best_dice = max(
            best_dice, row["valid_resized_dice"]
        )
        history.append(row)

        payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict(),
            "best_valid_loss": best_loss,
            "best_valid_dice": best_dice,
            "is_best_loss": better_loss,
            "is_best_dice": better_dice,
            "settings": settings,
            "rng_state": rng_state(),
            "history": history,
        }

        atomic_save(directory / "last.pt", payload)
        publish_epoch(directory, payload)

        if diagnostic_path is not None:
            append_diagnostic(
                diagnostic_path, event="epoch", epoch=epoch,
                **{key: row[key] for key in (
                    "learning_rate", "next_learning_rate", "train_loss",
                    "valid_loss", "valid_resized_dice", "train_skipped_updates",
                    "train_optimizer_updates",
                )},
            )

        print(
            f"Loss train/valid: "
            f"{row['train_loss']:.4f}/{row['valid_loss']:.4f}; "
            f"resized valid Dice: "
            f"{row['valid_resized_dice']:.4f}; "
            f"LR used/next: {row['learning_rate']:.6g}/"
            f"{row['next_learning_rate']:.6g}; "
            f"skipped: {row['train_skipped_updates']}",
            flush=True,
        )
        print(
            f"Train: {row['train_seconds']:.1f}s; "
            f"{row['train_images_per_second']:.2f} images/s; "
            f"peak allocated: "
            f"{row['train_peak_allocated_gib']:.2f} GiB",
            flush=True,
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()

    for name in ("epochs", "workers", "max-batches"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument(
        "--seed", type=int, help="Override experiment.seed from configs/experiment.yaml"
    )
    parser.add_argument(
        "--batch-size", type=int, default=2, help="Coarse baseline batch size: 2"
    )

    parser.add_argument(
        "--positive-weight", type=float, default=100.0
    )
    parser.add_argument(
        "--augmentation",
        choices=("none", "geometric", "all"),
        default="none",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--deterministic", action="store_true",
        help="Use strict deterministic PyTorch algorithms and cuDNN settings",
    )
    parser.add_argument(
        "--diagnostic-batches", type=int, default=0, metavar="N",
        help="Log initial state, runtime and the first N training batches per epoch (0 disables)",
    )
    parser.add_argument(
        "--scheduler", choices=("none", *PLATEAU_POLICIES), default="none",
        help="plateau monitors validation Dice; plateau-loss monitors validation loss",
    )
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--resume", help="Continue a compatible last.pt")
    destination.add_argument(
        "--output-dir", help="Exact new run directory, relative to repo or absolute"
    )
    args = parser.parse_args(argv)

    for name in ("epochs", "batch_size", "max_batches"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")

    if args.workers is not None and args.workers < 0:
        parser.error("workers must be nonnegative")

    if args.seed is not None and not -(2**63) <= args.seed < 2**64:
        parser.error("seed must be between -2**63 and 2**64 - 1")

    if args.diagnostic_batches < 0:
        parser.error("diagnostic-batches must be nonnegative")

    if (
        not math.isfinite(args.positive_weight)
        or args.positive_weight <= 0
    ):
        parser.error("positive-weight must be finite and positive")

    return args


if __name__ == "__main__":
    main(parse_args())
