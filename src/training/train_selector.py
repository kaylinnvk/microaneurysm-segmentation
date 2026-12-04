"""Train the learned benefit-aware patch selector."""

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.models.selector import (
    BenefitMLP,
    FeatureStandardizer,
    save_selector_checkpoint,
)
from src.selection.features import FEATURE_NAMES


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _data_fingerprint(
    features: torch.Tensor,
    targets: torch.Tensor,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    arrays = (
        features.detach().cpu().contiguous().numpy(),
        targets.detach().cpu().contiguous().numpy(),
        np.asarray(train_indices, dtype=np.int64),
        np.asarray(valid_indices, dtype=np.int64),
    )
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(repr(contiguous.shape).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _rng_state(generator: torch.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
        "generator": generator.get_state(),
    }


def _restore_rng_state(state: dict, generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [value.cpu() for value in state["torch_cuda"]]
        )
    generator.set_state(state["generator"].cpu())


def _atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _atomic_selector_save(
    path: Path,
    model: BenefitMLP,
    scaler: FeatureStandardizer,
    config: dict,
    history: dict,
) -> None:
    temporary = path.with_name(path.name + ".tmp")
    save_selector_checkpoint(
        temporary,
        model,
        scaler,
        FEATURE_NAMES,
        config,
        history,
    )
    temporary.replace(path)


def train_selector(
    features: torch.Tensor,
    targets: torch.Tensor,
    train_indices: np.ndarray,
    valid_indices: np.ndarray,
    hidden_sizes: tuple[int, ...] = (32, 16),
    dropout: float = 0.0,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    epochs: int = 100,
    patience: int = 10,
    seed: int = 42,
    device: str | torch.device = "cpu",
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    show_progress: bool = False,
) -> tuple[BenefitMLP, FeatureStandardizer, dict]:
    """Train and return the best validation checkpoint state.

    ``train_indices`` and ``valid_indices`` must be disjoint image-level or
    candidate-level splits chosen before this function is called.
    """
    seed_all(seed)

    features = torch.as_tensor(features).detach().float().cpu()
    targets = torch.as_tensor(targets).detach().float().flatten().cpu()
    if features.ndim != 2:
        raise ValueError("features must have shape [N,F]")
    if targets.shape != (features.shape[0],):
        raise ValueError("targets must have shape [N]")
    if not torch.isfinite(features).all().item():
        raise ValueError("features must contain only finite values")
    if not torch.isfinite(targets).all().item():
        raise ValueError("targets must contain only finite values")
    if batch_size <= 0 or epochs <= 0 or patience <= 0:
        raise ValueError("batch_size, epochs, and patience must be positive")

    train_indices = np.asarray(train_indices, dtype=np.int64)
    valid_indices = np.asarray(valid_indices, dtype=np.int64)
    if not len(train_indices) or not len(valid_indices):
        raise ValueError("training and validation splits must both be nonempty")
    if set(train_indices.tolist()) & set(valid_indices.tolist()):
        raise ValueError("training and validation indices must be disjoint")

    all_indices = set(range(features.shape[0]))
    if (
        set(train_indices.tolist()) - all_indices
        or set(valid_indices.tolist()) - all_indices
    ):
        raise ValueError("split indices are outside the feature matrix")

    train_features = features[torch.as_tensor(train_indices)]
    valid_features = features[torch.as_tensor(valid_indices)]
    train_targets = targets[torch.as_tensor(train_indices)]
    valid_targets = targets[torch.as_tensor(valid_indices)]

    scaler = FeatureStandardizer().fit(train_features)
    train_features = scaler.transform(train_features)
    valid_features = scaler.transform(valid_features)
    best_scaler = FeatureStandardizer()
    best_scaler.load_state_dict(scaler.state_dict())

    torch_device = torch.device(
        device if str(device) != "auto"
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = BenefitMLP(
        input_size=features.shape[1],
        hidden_sizes=hidden_sizes,
        dropout=dropout,
    ).to(torch_device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    criterion = torch.nn.MSELoss()

    generator = torch.Generator().manual_seed(seed)
    train_features = train_features.to(torch_device)
    train_targets = train_targets.to(torch_device)
    valid_features = valid_features.to(torch_device)
    valid_targets = valid_targets.to(torch_device)

    history = {
        "train_loss": [],
        "valid_loss": [],
        "epoch": [],
    }
    best_model = None
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    training_config = {
        "hidden_sizes": tuple(hidden_sizes),
        "dropout": float(dropout),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "batch_size": int(batch_size),
        "epochs": int(epochs),
        "patience": int(patience),
        "seed": int(seed),
        "data_fingerprint": _data_fingerprint(
            features, targets, train_indices, valid_indices
        ),
    }
    checkpoint_path = (
        Path(checkpoint_dir) if checkpoint_dir is not None else None
    )
    if resume_from is not None and checkpoint_path is None:
        checkpoint_path = Path(resume_from).parent

    start_epoch = 1
    if resume_from is not None:
        checkpoint = torch.load(
            Path(resume_from),
            map_location="cpu",
            weights_only=False,
        )
        if checkpoint.get("training_config") != training_config:
            raise ValueError(
                "Resume checkpoint does not match the data or training settings"
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint["history"]
        best_model = checkpoint["best_model_state_dict"]
        best_loss = float(checkpoint["best_loss"])
        best_epoch = int(checkpoint["best_epoch"])
        stale_epochs = int(checkpoint["stale_epochs"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if stale_epochs >= patience:
            start_epoch = epochs + 1
        _restore_rng_state(checkpoint["rng_state"], generator)

    steps_per_epoch = (len(train_features) + batch_size - 1) // batch_size
    progress = tqdm(
        total=epochs * steps_per_epoch,
        initial=(start_epoch - 1) * steps_per_epoch,
        desc="Training selector",
        unit="batch",
        disable=not show_progress,
        mininterval=5,
    )

    try:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            order = torch.randperm(
                len(train_features), generator=generator
            ).to(torch_device)
            train_loss_total = torch.zeros((), device=torch_device)

            for start in range(0, len(train_features), batch_size):
                batch_indices = order[start : start + batch_size]
                batch_features = train_features.index_select(0, batch_indices)
                batch_targets = train_targets.index_select(0, batch_indices)
                optimizer.zero_grad(set_to_none=True)
                predictions = model(batch_features, check_finite=False)
                loss = criterion(predictions, batch_targets)
                loss.backward()
                optimizer.step()
                train_loss_total.add_(loss.detach() * len(batch_targets))
                progress.update()

            model.eval()
            with torch.no_grad():
                valid_predictions = model(valid_features, check_finite=False)
                valid_loss_tensor = criterion(valid_predictions, valid_targets)

            train_loss = (train_loss_total / len(train_features)).item()
            valid_loss = valid_loss_tensor.item()
            if not np.isfinite(train_loss) or not np.isfinite(valid_loss):
                raise RuntimeError("Non-finite selector training or validation loss")

            history["epoch"].append(epoch)
            history["train_loss"].append(float(train_loss))
            history["valid_loss"].append(float(valid_loss))

            is_best = valid_loss < best_loss
            if is_best:
                best_loss = valid_loss
                best_epoch = epoch
                stale_epochs = 0
                best_model = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                stale_epochs += 1

            history["best_epoch"] = best_epoch
            history["best_valid_loss"] = best_loss
            progress.set_postfix(
                epoch=f"{epoch}/{epochs}",
                train_loss=f"{train_loss:.5g}",
                valid_loss=f"{valid_loss:.5g}",
                best_epoch=best_epoch,
            )

            if checkpoint_path is not None:
                if is_best:
                    _atomic_selector_save(
                        checkpoint_path / "best.pt",
                        model,
                        scaler,
                        training_config,
                        history,
                    )
                _atomic_torch_save(
                    checkpoint_path / "last.pt",
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "training_config": training_config,
                        "history": history,
                        "best_model_state_dict": best_model,
                        "best_loss": best_loss,
                        "best_epoch": best_epoch,
                        "stale_epochs": stale_epochs,
                        "rng_state": _rng_state(generator),
                    },
                )

            if stale_epochs >= patience:
                break
    finally:
        progress.close()

    if best_model is None:
        raise RuntimeError("Training did not produce a valid model")

    model.load_state_dict(best_model)
    model = model.cpu()
    return model, best_scaler, history


def load_npz_training_data(path: str | Path) -> tuple[torch.Tensor, torch.Tensor,
                                                       np.ndarray, np.ndarray]:
    """Load [N,F], [N], and train/valid boolean arrays from an NPZ artifact."""
    with np.load(Path(path), allow_pickle=False) as data:
        required = {"features", "benefits", "train", "valid"}
        if not required.issubset(data.files):
            raise ValueError(
                f"NPZ must contain: {sorted(required)}"
            )
        features = torch.from_numpy(data["features"].astype(np.float32))
        targets = torch.from_numpy(data["benefits"].astype(np.float32))
        train_mask = data["train"].astype(bool)
        valid_mask = data["valid"].astype(bool)

    train_indices = np.flatnonzero(train_mask)
    valid_indices = np.flatnonzero(valid_mask)
    if np.any(train_mask & valid_mask):
        raise ValueError("train and valid masks must be disjoint")
    return features, targets, train_indices, valid_indices


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the benefit-aware patch selector"
    )
    parser.add_argument("--data", required=True,
                        help="NPZ with features, benefits, train, valid")
    parser.add_argument("--output-dir", default="outputs/selector")
    parser.add_argument("--hidden-sizes", default="32,16")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume from a compatible last.pt checkpoint",
    )
    args = parser.parse_args()

    hidden_sizes = tuple(
        int(part.strip())
        for part in args.hidden_sizes.split(",")
        if part.strip()
    )
    if not hidden_sizes or any(size <= 0 for size in hidden_sizes):
        parser.error("--hidden-sizes must contain positive comma-separated integers")

    features, targets, train_indices, valid_indices = load_npz_training_data(
        args.data
    )
    output = Path(args.output_dir)
    if args.resume is None and (
        (output / "best.pt").exists() or (output / "last.pt").exists()
    ):
        parser.error(
            f"{output} already contains selector checkpoints; use --resume "
            "with last.pt or choose a new output directory"
        )
    model, scaler, history = train_selector(
        features,
        targets,
        train_indices,
        valid_indices,
        hidden_sizes=hidden_sizes,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        checkpoint_dir=output,
        resume_from=args.resume,
        show_progress=True,
    )

    _atomic_selector_save(
        output / "best.pt",
        model,
        scaler,
        {
            "seed": args.seed,
            "hidden_sizes": hidden_sizes,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
        },
        history,
    )
    history_temporary = output / "training_history.npz.tmp"
    with history_temporary.open("wb") as stream:
        np.savez(
            stream,
            **{
                key: np.asarray(value)
                for key, value in history.items()
            },
        )
    history_temporary.replace(
        output / "training_history.npz"
    )
    print(
        f"Saved selector checkpoint to {output / 'best.pt'} "
        f"(best epoch={history['best_epoch']}, "
        f"valid MSE={history['best_valid_loss']:.6g})"
    )


if __name__ == "__main__":
    main()
