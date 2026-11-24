"""Train PaperPatchUNet on the complete non-overlapping DDR patch grid."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data_processing.datasets import PROJECT_ROOT, PatchDataset, _read_manifest
from src.data_processing.patches import generate_patch_coordinates
from src.models.paper_patch_unet import PaperPatchUNet
from src.training.coarse_io import atomic_save, restore_rng, rng_state, seed_all


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paper_patch_unet.yaml"
CHECKPOINT_FORMAT = "paper_patch_unet_v1"
PATCH_SETTINGS = {
    "dataset": "ddr",
    "preprocessing": "paper",
    "paper_canvas_size": 768,
    "patch_size": 256,
    "stride": 256,
    "sampling": "grid",
    "min_retina_coverage": 0.0,
    "cache": False,
    "patch_cache": False,
    "transform": None,
}
ADAM_SETTINGS = {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0, "amsgrad": False}
SCHEDULER_SETTINGS = {"mode": "min", "factor": 0.5, "threshold": 0.0}


@dataclass(frozen=True)
class TrainingConfig:
    data_root: str = "."
    output_root: str = "outputs/paper_patch_unet"
    device: str = "auto"
    seed: int = 42
    batch_size: int = 4
    num_workers: int = 0
    max_epochs: int = 200
    learning_rate: float = 1e-4
    scheduler_patience: int = 5
    early_stopping_patience: int = 20
    min_delta: float = 0.0

    def __post_init__(self):
        for name, minimum in (
            ("batch_size", 1), ("num_workers", 0), ("max_epochs", 1),
            ("scheduler_patience", 0), ("early_stopping_patience", 1), ("seed", 0),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**32:
            raise ValueError("seed must be below 2**32")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and nonnegative")


def encode_paper_targets(mask: torch.Tensor) -> torch.Tensor:
    """Place a batched float32 binary MA mask in the green RGB channel."""
    if mask.ndim != 4 or mask.shape[1] != 1 or mask.dtype != torch.float32:
        raise ValueError("Expected a float32 mask with shape [B, 1, H, W]")
    batch, _, height, width = mask.shape
    target = mask.new_zeros((batch, 3, height, width))
    target[:, 1] = mask[:, 0]
    return target


def _loader_settings(config: TrainingConfig, device: str | torch.device) -> dict:
    use_workers = config.num_workers > 0
    return {
        "num_workers": config.num_workers,
        "persistent_workers": use_workers,
        "multiprocessing_context": "spawn" if use_workers else None,
        "prefetch_factor": 2 if use_workers else None,
        "pin_memory": torch.device(device).type == "cuda",
    }


class _PersistentPaperLoader(DataLoader):
    def __iter__(self):
        if self._iterator is not None:
            # Reusing workers skips the base-seed draw of a fresh iterator.
            # Preserve the previous shuffle and main-process RNG streams.
            torch.empty((), dtype=torch.int64).random_(generator=self.generator)
        return super().__iter__()


def build_loaders(
    config: TrainingConfig, generator: torch.Generator, *, device: str | torch.device = "cpu",
):
    """Keep all tiles, including empty tiles, and preserve patch sample metadata."""
    origins = generate_patch_coordinates((768, 768), 256, 256)
    settings = _loader_settings(config, device)
    loader_type = _PersistentPaperLoader if settings["persistent_workers"] else DataLoader
    loader_kwargs = {key: value for key, value in settings.items() if value is not None}
    loaders = []
    for split in ("train", "valid"):
        dataset = PatchDataset(split=split, root=config.data_root, **PATCH_SETTINGS)
        grids = {}
        for patch in dataset.patches:
            grids.setdefault(patch["image_id"], []).append((patch["x"], patch["y"]))
        manifest = Path(config.data_root) / "data" / "splits" / "ddr" / f"{split}.csv"
        if list(grids) != [sample["image_id"] for sample in _read_manifest(manifest)]:
            raise ValueError(f"DDR {split} patch grid must contain every manifest image in order")
        for image_id, coordinates in grids.items():
            if coordinates != origins:
                raise ValueError(f"DDR {split} image {image_id} needs the complete nine-patch grid")
        training = split == "train"
        loaders.append(loader_type(
            dataset, batch_size=config.batch_size, **loader_kwargs,
            shuffle=training, drop_last=False, generator=generator if training else None,
        ))
    return tuple(loaders)


def run_epoch(model, loader, criterion, device, optimizer=None) -> float:
    """Return sample-weighted mean MSE over all patches and RGB channels."""
    training = optimizer is not None
    non_blocking = torch.device(device).type == "cuda"
    model.train(training)
    total = torch.zeros((), device=device, dtype=torch.float64)
    samples = 0
    with torch.enable_grad() if training else torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=non_blocking)
            target = encode_paper_targets(batch["mask"].to(device, non_blocking=non_blocking))
            if training:
                optimizer.zero_grad(set_to_none=True)
            probabilities = model(image)
            if probabilities.shape != target.shape:
                raise ValueError("PaperPatchUNet probabilities and RGB targets must have equal shapes")
            loss = criterion(probabilities, target)
            if training:
                loss.backward()
                optimizer.step()
            total.add_(loss.detach(), alpha=image.shape[0])
            samples += image.shape[0]
    if not samples:
        raise ValueError("Cannot compute MSE for an empty patch loader")
    mse = total.item() / samples
    if not math.isfinite(mse):
        raise FloatingPointError("Non-finite epoch MSE")
    return mse


@dataclass
class ValidationProgress:
    best_loss: float = math.inf
    best_epoch: int = 0
    early_stopping_reference: float = math.inf
    stalled_epochs: int = 0
    stopped: bool = False

    def update(self, loss: float, epoch: int, *, patience: int, min_delta: float) -> bool:
        new_best = loss < self.best_loss
        if new_best:
            self.best_loss = loss
            self.best_epoch = epoch
        if loss < self.early_stopping_reference - min_delta:
            self.early_stopping_reference = loss
            self.stalled_epochs = 0
        else:
            self.stalled_epochs += 1
        self.stopped = self.stalled_epochs >= patience
        return new_best


def _resolved_config(config: TrainingConfig, device: torch.device) -> dict:
    resolved = asdict(config)
    resolved.update(
        data_root=str(Path(config.data_root).resolve()),
        output_root=str(Path(config.output_root).resolve()),
        device=str(device),
        data_loader=_loader_settings(config, device),
        patch_dataset=PATCH_SETTINGS,
        target="rgb_green_only_float32",
        loss="mean_squared_error_all_rgb_channels",
        optimizer={"name": "Adam", **ADAM_SETTINGS},
        scheduler={"name": "ReduceLROnPlateau", **SCHEDULER_SETTINGS},
        ddr_manifest_sha256={
            split: hashlib.sha256(
                (Path(config.data_root) / "data" / "splits" / "ddr" / f"{split}.csv").read_bytes()
            ).hexdigest()
            for split in ("train", "valid")
        },
    )
    return resolved


def _save_rng(generator: torch.Generator) -> dict:
    state = rng_state()
    name, keys, position, has_gauss, cached = state["numpy"]
    state["numpy"] = (name, keys.tolist(), position, has_gauss, cached)
    state["shuffle"] = generator.get_state()
    return state


def _resume_rng(state: dict, generator: torch.Generator) -> None:
    name, keys, position, has_gauss, cached = state["numpy"]
    restore_rng({**state, "numpy": (name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)})
    generator.set_state(state["shuffle"])


def _load_resume(path: Path, resolved: dict) -> dict:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != CHECKPOINT_FORMAT or saved.get("kind") != "last":
        raise ValueError("Resume requires a paper Patch U-Net last_checkpoint.pt")
    allowed_changes = {"max_epochs", "output_root"}
    if "data_loader" not in saved["config"]:
        # Earlier checkpoints record the worker count and device separately.
        allowed_changes.add("data_loader")
    previous = {k: v for k, v in saved["config"].items() if k not in allowed_changes}
    current = {k: v for k, v in resolved.items() if k not in allowed_changes}
    if previous != current:
        raise ValueError("Resume requires the same resolved settings and DDR manifests")
    if saved["epoch"] >= resolved["max_epochs"] or saved["validation_progress"]["stopped"]:
        raise ValueError("Checkpoint has already stopped or reached the requested maximum epoch")
    return saved


def _write_history(directory: Path, history: list[dict]) -> None:
    temporary = directory / "training_history.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(directory / "training_history.csv")


def train(config: TrainingConfig, resume: str | Path | None = None) -> Path:
    """Run the paper experiment in a fresh directory, including on continuation."""
    requested = config.device
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    resolved = _resolved_config(config, device)
    resume_path = Path(resume).resolve() if resume is not None else None
    saved = _load_resume(resume_path, resolved) if resume_path is not None else None

    seed_all(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    model = PaperPatchUNet().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, **ADAM_SETTINGS)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=config.scheduler_patience, **SCHEDULER_SETTINGS,
    )
    train_loader, valid_loader = build_loaders(config, generator, device=device)
    history = []
    progress = ValidationProgress()
    best_checkpoint = None
    start_epoch = 1
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        history = saved["history"]
        progress = ValidationProgress(**saved["validation_progress"])
        best_checkpoint = saved["best_checkpoint"]
        start_epoch = saved["epoch"] + 1
        _resume_rng(saved["rng_state"], generator)

    output_root = Path(resolved["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="paper_patch_unet_", dir=output_root))
    with (directory / "resolved_config.yaml").open("x", encoding="utf-8") as handle:
        yaml.safe_dump(
            {**resolved, "resume_checkpoint": str(resume_path) if resume_path is not None else None},
            handle,
        )
    if best_checkpoint is not None:
        atomic_save(directory / "best_model.pt", best_checkpoint)
        _write_history(directory, history)
    print(f"PaperPatchUNet run: {directory}", flush=True)
    for split, loader in (("train", train_loader), ("valid", valid_loader)):
        count = len(loader.dataset)
        print(f"DDR {split}: {count // 9} images, {count} patches", flush=True)

    for epoch in range(start_epoch, config.max_epochs + 1):
        started = perf_counter()
        train_mse = run_epoch(model, train_loader, criterion, device, optimizer)
        valid_mse = run_epoch(model, valid_loader, criterion, device)
        scheduler.step(valid_mse)
        new_best = progress.update(
            valid_mse, epoch, patience=config.early_stopping_patience, min_delta=config.min_delta,
        )
        row = {
            "epoch": epoch,
            "train_mse": train_mse,
            "validation_mse": valid_mse,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "duration_seconds": perf_counter() - started,
            "best_validation_loss": progress.best_loss,
            "stalled_epochs": progress.stalled_epochs,
            "early_stopped": progress.stopped,
        }
        history.append(row)
        checkpoint = {
            "format": CHECKPOINT_FORMAT,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_validation_loss": progress.best_loss,
            "config": resolved,
            "seed": config.seed,
        }
        if new_best:
            best_path = directory / "best_model.pt"
            atomic_save(best_path, {**checkpoint, "kind": "best"})
            # Keep a CPU snapshot so a continuation can recover its inherited best.
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
        atomic_save(directory / "last_checkpoint.pt", {
            **checkpoint,
            "kind": "last",
            "best_checkpoint": best_checkpoint,
            "validation_progress": asdict(progress),
            "rng_state": _save_rng(generator),
            "history": history,
        })
        _write_history(directory, history)
        print(json.dumps(row), flush=True)
        if progress.stopped:
            break
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", type=Path, help="Continue a paper last checkpoint in a new run directory")
    parser.add_argument("--data-root", help="Root containing data/splits/ddr and its referenced files")
    parser.add_argument("--output-root", help="Parent directory for new run directories")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--scheduler-patience", type=int)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--min-delta", type=float)
    parser.add_argument("--seed", type=int)
    args = vars(parser.parse_args())
    config_path = args.pop("config")
    resume = args.pop("resume")
    try:
        with config_path.open(encoding="utf-8") as handle:
            settings = yaml.safe_load(handle)
        if not isinstance(settings, dict):
            raise ValueError("Configuration must be a YAML mapping")
        config = TrainingConfig(**{**settings, **{k: v for k, v in args.items() if v is not None}})
    except (OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    train(config, resume)


if __name__ == "__main__":
    main()
