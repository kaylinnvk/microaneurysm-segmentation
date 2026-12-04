"""Prepare image-level OOF worktrees and a provenance manifest; trains no models."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def _read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"image_id", "image_path", "mask_path"}.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(f"Invalid image manifest: {path}")
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    ids = [row["image_id"] for row in rows]
    if not rows or any(not image_id for image_id in ids):
        raise ValueError(f"Manifest is empty or contains an empty image_id: {path}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Manifest contains duplicate image IDs: {path}")
    return rows, fields


def _lesion_presence(root: Path, rows: list[dict[str, str]]) -> dict[str, bool]:
    result = {}
    for row in rows:
        with Image.open(root / row["mask_path"]) as mask:
            result[row["image_id"]] = bool(np.asarray(mask).any())
    return result


def stratified_folds(
    image_ids: list[str],
    labels: dict[str, bool],
    fold_count: int,
    seed: int,
) -> list[list[str]]:
    if fold_count < 2:
        raise ValueError("fold_count must be at least 2")
    if set(image_ids) != set(labels):
        raise ValueError("Every image ID must have exactly one stratification label")
    if len(image_ids) < fold_count:
        raise ValueError("There must be at least one target image per fold")

    rng = random.Random(seed)
    folds: list[list[str]] = [[] for _ in range(fold_count)]
    fold_sizes = [0] * fold_count

    groups = {
        label: [image_id for image_id in image_ids if labels[image_id] == label]
        for label in (True, False)
    }
    if any(len(group) < fold_count for group in groups.values()):
        raise ValueError("Each lesion-presence stratum must cover every fold")

    tie_order = rng.sample(range(fold_count), fold_count)
    tie_rank = {fold: rank for rank, fold in enumerate(tie_order)}
    for label in (True, False):
        group = groups[label][:]
        rng.shuffle(group)
        base, remainder = divmod(len(group), fold_count)
        allocations = [base] * fold_count
        recipients = sorted(
            range(fold_count),
            key=lambda fold: (fold_sizes[fold], tie_rank[fold]),
        )[:remainder]
        for fold in recipients:
            allocations[fold] += 1

        offset = 0
        for fold, count in enumerate(allocations):
            folds[fold].extend(group[offset : offset + count])
            fold_sizes[fold] += count
            offset += count

    return folds


def stratified_selector_split(
    image_ids: list[str],
    labels: dict[str, bool],
    valid_fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    if not 0 < valid_fraction < 1:
        raise ValueError("valid_fraction must be between 0 and 1")
    if set(image_ids) != set(labels):
        raise ValueError("Every image ID must have exactly one stratification label")

    valid_count = int(len(image_ids) * valid_fraction)
    if valid_count <= 0 or valid_count >= len(image_ids):
        raise ValueError("The requested selector split leaves an empty partition")

    group_ids = {
        label: [image_id for image_id in image_ids if labels[image_id] == label]
        for label in (True, False)
    }
    exact = {
        label: valid_count * len(group) / len(image_ids)
        for label, group in group_ids.items()
    }
    allocations = {label: int(value) for label, value in exact.items()}
    remainder = valid_count - sum(allocations.values())
    for label in sorted(
        exact,
        key=lambda item: exact[item] - allocations[item],
        reverse=True,
    )[:remainder]:
        allocations[label] += 1

    rng = random.Random(seed)
    valid_ids = set()
    for label, group in group_ids.items():
        if allocations[label] >= len(group):
            raise ValueError("Selector validation split would consume a stratum")
        shuffled = group[:]
        rng.shuffle(shuffled)
        valid_ids.update(shuffled[: allocations[label]])

    selector_valid = [image_id for image_id in image_ids if image_id in valid_ids]
    selector_train = [image_id for image_id in image_ids if image_id not in valid_ids]
    return selector_train, selector_valid


def build_nested_fold_specs(
    image_ids: list[str],
    labels: dict[str, bool],
    selector_train_ids: list[str],
    selector_valid_ids: list[str],
    fold_count: int,
    seed: int,
) -> list[dict]:
    selector_train_set = set(selector_train_ids)
    selector_valid_set = set(selector_valid_ids)
    if len(selector_train_set) != len(selector_train_ids) or len(
        selector_valid_set
    ) != len(selector_valid_ids):
        raise ValueError("Selector train and validation image IDs must be unique")
    if selector_train_set & selector_valid_set:
        raise ValueError("Selector train and validation image IDs overlap")
    if selector_train_set | selector_valid_set != set(image_ids):
        raise ValueError("Selector split must cover every training image exactly")

    specs = []
    train_folds = stratified_folds(
        selector_train_ids,
        {image_id: labels[image_id] for image_id in selector_train_ids},
        fold_count=fold_count,
        seed=seed,
    )
    for fold_index, target_ids in enumerate(train_folds):
        target_set = set(target_ids)
        training_ids = [
            image_id
            for image_id in image_ids
            if image_id in selector_train_set and image_id not in target_set
        ]
        specs.append({
            "name": f"fold-{fold_index}",
            "role": "selector-train-oof",
            "image_ids": target_ids,
            "training_image_ids": training_ids,
        })

    specs.append({
        "name": "selector-validation",
        "role": "selector-validation",
        "image_ids": selector_valid_ids,
        "training_image_ids": [
            image_id for image_id in image_ids if image_id in selector_train_set
        ],
    })
    return specs


def _write_rows(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(root: Path, output: Path, fold_count: int, seed: int) -> dict:
    root = root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output}")

    raw_root = root / "data" / "raw"
    if not raw_root.is_dir():
        raise FileNotFoundError(f"DDR raw-data root not found: {raw_root}")
    split_root = root / "data" / "splits" / "ddr"
    train_rows, fields = _read_rows(split_root / "train.csv")
    valid_rows, _ = _read_rows(split_root / "valid.csv")
    train_ids = [row["image_id"] for row in train_rows]
    valid_ids = [row["image_id"] for row in valid_rows]
    if set(train_ids) & set(valid_ids):
        raise ValueError("DDR train and validation image IDs overlap")

    labels = _lesion_presence(root, train_rows)
    selector_train_ids, selector_valid_ids = stratified_selector_split(
        train_ids, labels, valid_fraction=0.2, seed=seed + 1
    )
    fold_specs = build_nested_fold_specs(
        train_ids,
        labels,
        selector_train_ids,
        selector_valid_ids,
        fold_count,
        seed,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()

    output.mkdir(parents=True)
    worktree_root = output / "worktrees"
    worktree_root.mkdir()
    run_root = output / "runs"
    fold_records = []
    assignment_rows = []

    for fold_spec in fold_specs:
        fold_name = fold_spec["name"]
        target_ids = fold_spec["image_ids"]
        target_set = set(target_ids)
        training_ids = fold_spec["training_image_ids"]
        if target_set & set(training_ids) or target_set & set(valid_ids):
            raise RuntimeError(f"{fold_name} target IDs overlap training or selection")

        worktree = worktree_root / fold_name
        subprocess.run(
            [
                "git", "-C", str(root), "worktree", "add", "--detach",
                str(worktree), revision,
            ],
            check=True,
        )
        raw_link = worktree / "data" / "raw"
        if raw_link.exists() or raw_link.is_symlink():
            raise FileExistsError(f"Refusing to replace worktree data path: {raw_link}")
        raw_link.symlink_to(raw_root, target_is_directory=True)

        fold_train_rows = [
            row for row in train_rows if row["image_id"] in set(training_ids)
        ]
        _write_rows(worktree / "data" / "splits" / "ddr" / "train.csv",
                    fold_train_rows, fields)

        coarse_path = run_root / "coarse" / fold_name / "best_dice.pt"
        patch_path = run_root / "patch" / fold_name / "best.pt"
        fold_records.append({
            "name": fold_name,
            "role": fold_spec["role"],
            "image_ids": target_ids,
            "coarse_checkpoint": str(coarse_path),
            "patch_checkpoint": str(patch_path),
            "coarse_training_image_ids": training_ids,
            "coarse_selection_image_ids": valid_ids,
            "patch_training_image_ids": training_ids,
            "patch_selection_image_ids": valid_ids,
            "worktree": str(worktree),
        })
        for image_id in target_ids:
            assignment_rows.append({
                "image_id": image_id,
                "fold": fold_name,
                "selector_role": (
                    "train" if image_id in set(selector_train_ids) else "valid"
                ),
                "lesion_present": labels[image_id],
            })

    manifest = {
        "schema_version": 2,
        "dataset": "ddr",
        "fold_strategy": (
            "five-fold stratified cross-fitting within selector-train images, "
            "plus a held-out selector-validation fold"
        ),
        "seed": seed,
        "git_revision": revision,
        "selector_train_image_ids": selector_train_ids,
        "selector_valid_image_ids": selector_valid_ids,
        "selection_split": "DDR valid",
        "selection_image_ids": valid_ids,
        "folds": fold_records,
    }
    (output / "oof_folds.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "fold_assignments.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["image_id", "fold", "selector_role", "lesion_present"],
        )
        writer.writeheader()
        writer.writerows(assignment_rows)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare stratified OOF worktrees and manifests without training."
    )
    parser.add_argument("--root", required=True, help="AIStation repository root")
    parser.add_argument("--output-dir", required=True,
                        help="New directory under approved persistent storage")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.folds != 5:
        parser.error("This reviewed plan uses exactly 5 folds")

    manifest = prepare(
        Path(args.root), Path(args.output_dir), args.folds, args.seed
    )
    print(f"Prepared {len(manifest['folds'])} fold worktrees.")
    print(f"Manifest: {Path(args.output_dir).resolve() / 'oof_folds.json'}")
    print(f"Assignments: {Path(args.output_dir).resolve() / 'fold_assignments.csv'}")
    print(f"Selector image split: train={len(manifest['selector_train_image_ids'])}, "
          f"valid={len(manifest['selector_valid_image_ids'])}")
    for fold in manifest["folds"]:
        print(f"{fold['name']} ({fold['role']}): "
              f"targets={len(fold['image_ids'])}, "
              f"training={len(fold['coarse_training_image_ids'])}, "
              f"selection={len(fold['coarse_selection_image_ids'])}")


if __name__ == "__main__":
    main()
