"""Experiment storage and random states for coarse U-Net training."""

import csv
import hashlib
import random
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml


# Format-4 source fingerprints at 1c0a1f4, for LF and CRLF checkouts.
# The loss policy addition preserves the legacy training and resume semantics.
LEGACY_SCHEDULER_SOURCE_HASHES = {
    "src/training/train_coarse_unet.py": {
        "500bed27f0271522cb4218b80c6864c47d5fdb51a8c6468e5be473b7243dc7f0",
        "604e85b8a628f4419e4eabbb6dd27b19a098425afdfccba20b240fd5d55ebbd0",
    },
    "src/training/coarse_io.py": {
        "669828856955ac2004682d3bb7f874835ac3c32e772ef7a841f7ea10f3cab941",
        "b743b521f6979abf4596f85a19e7190f826c278fce9b6f05e5ed5bd75ca6e7b3",
    },
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        ),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())

    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [value.cpu() for value in state["cuda"]]
        )


def atomic_save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def write_history(directory, history):
    temporary = directory / "history.tmp"

    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(history[0])
        )
        writer.writeheader()
        writer.writerows(history)

    temporary.replace(directory / "history.csv")


def publish_epoch(directory, saved):
    """Publish derived files only after last.pt commits the whole epoch."""
    for name, selected in (
        ("best.pt", saved["is_best_loss"]),
        ("best_dice.pt", saved["is_best_dice"]),
    ):
        if selected:
            target = directory / name
            temporary = target.with_suffix(".tmp")
            shutil.copyfile(directory / "last.pt", temporary)
            temporary.replace(target)
    write_history(directory, saved["history"])


def fingerprints(root):
    names = [
        "src/models/coarse_unet.py",
        "src/training/train_coarse_unet.py",
        "src/training/coarse_loss.py",
        "src/training/coarse_io.py",
        "configs/data.yaml",
        "configs/experiment.yaml",
        "data/splits/ddr/train.csv",
        "data/splits/ddr/valid.csv",
    ]

    names += [
        str(path.relative_to(root)).replace("\\", "/")
        for path in sorted(
            (root / "src/data_processing").glob("*.py")
        )
    ]

    return {
        name: hashlib.sha256(
            (root / name).read_bytes()
        ).hexdigest()
        for name in names
    }


def git_revision(root):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None  # Source hashes also identify checkouts copied without .git.


def prepare_run(root, output_root, settings, resume, output_dir=None):
    if resume:
        path = Path(resume).resolve()

        if path.name != "last.pt":
            raise ValueError(
                "Resume from last.pt, not a best checkpoint."
            )

        # Load only your own trusted checkpoints.
        saved = torch.load(
            path, map_location="cpu", weights_only=False
        )

        previous = dict(saved["settings"])
        current = dict(settings)
        for recorded in (previous, current):
            recorded.pop("epochs", None)
            # Source/config/manifest hashes carry compatibility across commits.
            recorded.pop("git_commit", None)

        policy = current["scheduler"]
        if previous["format_version"] == 4 and (
            policy is None or policy["monitor"] == "valid_resized_dice"
        ):
            previous_hashes = dict(previous["source_hashes"])
            for name, hashes in LEGACY_SCHEDULER_SOURCE_HASHES.items():
                if previous_hashes.get(name) in hashes:
                    previous_hashes[name] = current["source_hashes"][name]
            previous["source_hashes"] = previous_hashes

        if previous != current:
            raise ValueError(
                "Resume requires the same code and settings "
                "except the total epoch count."
            )

        if settings["epochs"] < saved["epoch"]:
            raise ValueError(
                "Total epochs cannot be less than the saved epoch."
            )

        directory = path.parent

    else:
        saved = None
        output_root = Path(output_root)

        if not output_root.is_absolute():
            output_root = root / output_root

        label = "smoke" if settings["max_batches"] else "train"
        if output_dir is None:
            directory = output_root / (
                f"coarse_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
            )
        else:
            directory = root / output_dir
        directory.mkdir(parents=True, exist_ok=False)

        # Copy code/configuration/manifests, never raw datasets.
        for name in settings["source_hashes"]:
            target = directory / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, target)

    name = (
        f"resume_{datetime.now():%Y%m%d_%H%M%S_%f}.yaml"
        if resume else "settings.yaml"
    )

    with (directory / name).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(settings, handle)

    return directory, saved
