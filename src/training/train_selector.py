"""Train the learned benefit-aware patch selector."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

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
) -> tuple[BenefitMLP, FeatureStandardizer, dict]:
    """Train and return the best validation checkpoint state.

    ``train_indices`` and ``valid_indices`` must be disjoint image-level or
    candidate-level splits chosen before this function is called.
    """
    seed_all(seed)

    features = torch.as_tensor(features).detach().float()
    targets = torch.as_tensor(targets).detach().float().flatten()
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
    train_loader = DataLoader(
        TensorDataset(train_features, train_targets),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    history = {
        "train_loss": [],
        "valid_loss": [],
        "epoch": [],
    }
    best_model = None
    best_scaler = None
    best_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_examples = 0

        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(torch_device)
            batch_targets = batch_targets.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_features)
            loss = criterion(predictions, batch_targets)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            train_loss_total += loss.detach().item() * len(batch_targets)
            train_examples += len(batch_targets)

        model.eval()
        with torch.no_grad():
            valid_predictions = model(valid_features.to(torch_device))
            valid_loss = criterion(
                valid_predictions,
                valid_targets.to(torch_device),
            ).item()

        train_loss = train_loss_total / max(train_examples, 1)
        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["valid_loss"].append(float(valid_loss))

        if valid_loss < best_loss:
            best_loss = valid_loss
            best_epoch = epoch
            stale_epochs = 0
            best_model = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_scaler = FeatureStandardizer()
            best_scaler.load_state_dict(scaler.state_dict())
        else:
            stale_epochs += 1

        if stale_epochs >= patience:
            break

    if best_model is None or best_scaler is None:
        raise RuntimeError("Training did not produce a valid model")

    model.load_state_dict(best_model)
    model = model.cpu()
    history["best_epoch"] = best_epoch
    history["best_valid_loss"] = best_loss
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
    )

    output = Path(args.output_dir)
    save_selector_checkpoint(
        output / "best.pt",
        model,
        scaler,
        FEATURE_NAMES,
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
    np.savez(
        output / "training_history.npz",
        **{
            key: np.asarray(value)
            for key, value in history.items()
        },
    )
    print(
        f"Saved selector checkpoint to {output / 'best.pt'} "
        f"(best epoch={history['best_epoch']}, "
        f"valid MSE={history['best_valid_loss']:.6g})"
    )


if __name__ == "__main__":
    main()
