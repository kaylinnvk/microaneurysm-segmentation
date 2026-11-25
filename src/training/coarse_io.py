"""Experiment storage and random states for coarse U-Net training."""

import csv
import hashlib
import json
import os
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

# Format-4 fingerprints at 626927b, 115d7ff and 2dae028. These versions can
# resume with matching settings, including the effective seed and policy.
COMPATIBLE_SOURCE_HASHES = {
    "src/training/train_coarse_unet.py": {
        "50f5746f8c10f9657f5908302566ca98662f6c7d75d09c52dfbf0a54e46c96da",
        "cf7d9a6ccf57c9c4a8e6cc3671222b3cb99e6501a21dd444ed7d569de114bff1",
        "c6d64dd510022e8bc67fbb062bfc3150aba8d227418776886f37f76c9b3e86a0",
        "29dcd39234da5ff69f6e448faafd7e87e1cc6c2714ae88543c5d73554aed7920",
        "fc89f802fc37c22766a576bae12da4eb7c0334d2574e9407e00f7d2f8918a0f0",
        "0edc7a91591af77bb0029e9b81a7b90f1fbe792a20e9eb8569b8aae5cbec010c",
    },
    "src/training/coarse_io.py": {
        "3b07f50c6996fd9d360ae5bebdc31ff16cfc7ee1652c4b03a41a1371cea73bbc",
        "06396dde082f660b28ccd93d598144d4be8a60fb9dec381b73015ec9171c2fe8",
        "78fdbeea9d37cef8b894fe2742066e0001faae2bfe9d4ea1d68d7c01aea3f416",
        "f21c444d96d8b0e11e5389248d16306197a3acfc2577db69bf6b5cba208703c0",
        "af63ac8bab5c3ae0ee138a20e9c1253de1c297408b9e1eb801fcceda1a2f834d",
        "5f06ca2d329a4d45f818487822e6ef5e26903a10b94f74787eb7e496c2aa6e0a",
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


def tensor_fingerprint(tensors):
    """Hash names, shapes, dtypes and logical tensor bytes in stable order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)])
        digest.update(header.encode("utf-8") + b"\n")
        data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(data.numpy()))
    return digest.hexdigest()


def determinism_settings():
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def enable_strict_determinism(device):
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if device.type == "cuda" and workspace not in {":4096:8", ":16:8"}:
        raise RuntimeError(
            "--deterministic on CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 "
            "or :16:8 in the environment before starting Python."
        )
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def diagnostic_runtime(device):
    runtime = {
        "torch": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        **determinism_settings(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        gpu = torch.cuda.get_device_properties(index)
        runtime["gpu"] = {
            "index": index,
            "name": gpu.name,
            "compute_capability": [gpu.major, gpu.minor],
            "uuid": str(gpu.uuid) if hasattr(gpu, "uuid") else None,
        }
    return runtime


def append_diagnostic(path, **record):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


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
        if previous.get("seed") != current.get("seed"):
            raise ValueError(
                f"Resume seed mismatch: checkpoint uses {previous.get('seed')}, "
                f"but this run resolves to {current.get('seed')}."
            )
        for recorded in (previous, current):
            recorded.pop("epochs", None)
            # Source/config/manifest hashes carry compatibility across commits.
            recorded.pop("git_commit", None)

        policy = current["scheduler"]
        if previous["format_version"] == 4:
            previous_hashes = dict(previous["source_hashes"])
            for name, hashes in COMPATIBLE_SOURCE_HASHES.items():
                if policy is None or policy["monitor"] == "valid_resized_dice":
                    hashes = hashes | LEGACY_SCHEDULER_SOURCE_HASHES[name]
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
