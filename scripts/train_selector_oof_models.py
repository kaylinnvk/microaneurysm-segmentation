"""Train the segmentation models for a prepared selector OOF plan."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch


def _run_logged(command: list[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running in {cwd}: {' '.join(command)}", flush=True)
    print(f"Log: {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nCOMMAND: {' '.join(command)}\n")
        log.flush()
        try:
            subprocess.run(
                command,
                cwd=cwd,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            log.flush()
            lines = log_path.read_text(encoding="utf-8").splitlines()
            tail = "\n".join(lines[-40:])
            raise RuntimeError(
                f"Training command failed with exit code {error.returncode}.\n"
                f"Last log lines:\n{tail}"
            ) from error


def _training_command(
    worktree: Path,
    output_dir: Path,
    checkpoint_name: str,
    latest_name: str,
    module: str,
    options: list[str],
) -> list[str] | None:
    best_checkpoint = output_dir / checkpoint_name
    latest_checkpoint = output_dir / latest_name

    try:
        target_epochs = int(options[options.index("--epochs") + 1])
    except (IndexError, ValueError) as error:
        raise ValueError("Training options must include a valid --epochs value") from error

    if latest_checkpoint.is_file():
        checkpoint = torch.load(
            latest_checkpoint, map_location="cpu", weights_only=False
        )
        latest_epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
        if type(latest_epoch) is not int:
            raise ValueError(
                f"Latest checkpoint has no valid epoch number: {latest_checkpoint}"
            )
        if latest_epoch >= target_epochs:
            if not best_checkpoint.is_file():
                raise RuntimeError(
                    "Latest checkpoint reached the target epoch, but the best "
                    f"checkpoint is missing: {best_checkpoint}"
                )
            print(
                f"Already complete at epoch {latest_epoch}; "
                f"keeping existing checkpoint: {best_checkpoint}"
            )
            return None
    elif best_checkpoint.is_file():
        raise FileExistsError(
            "Best checkpoint exists without a resumable latest checkpoint. "
            f"Inspect it before continuing: {output_dir}"
        )

    command = [sys.executable, "-m", module, *options]
    if latest_checkpoint.is_file():
        command.extend(["--resume", str(latest_checkpoint)])
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Training output exists but has no resumable latest checkpoint. "
            f"Inspect it before continuing: {output_dir}"
        )
    command.extend(["--output-dir", str(output_dir)])
    return command


def _patch_training_options() -> list[str]:
    return [
        "--epochs", "50",
        "--batch-size", "8",
        "--workers", "2",
        "--seed", "42",
        "--patch-size", "256",
        "--stride", "128",
        "--patches-per-image", "32",
        "--positive-fraction", "0.5",
        "--threshold", "0.5",
        "--patch-validation-every", "50",
        "--full-validation-every", "5",
        "--device", "cuda",
        "--preprocessing", "baseline",
        "--patch-cache",
        "--amp",
    ]


def train_plan(plan_dir: Path, selected_folds: list[str] | None = None) -> None:
    if os.name != "posix":
        raise RuntimeError(
            "This runner requires Linux/AIStation because prepared worktrees "
            "use symlinks to the shared raw dataset."
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. "
            "Use the AIStation GPU runtime."
        )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    manifest_path = plan_dir / "oof_folds.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"OOF manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    folds = manifest.get("folds")
    if not isinstance(folds, list) or not folds:
        raise ValueError("OOF manifest must contain a nonempty folds list")

    fold_by_name = {fold["name"]: fold for fold in folds}
    if len(fold_by_name) != len(folds):
        raise ValueError("OOF fold names must be unique")
    names = selected_folds or [fold["name"] for fold in folds]
    unknown = set(names) - set(fold_by_name)
    if unknown:
        raise ValueError(f"Unknown folds requested: {sorted(unknown)}")

    for fold_name in names:
        fold = fold_by_name[fold_name]
        worktree = Path(fold["worktree"]).resolve()
        if not (worktree / "data" / "raw").is_dir():
            raise FileNotFoundError(
                f"Fold worktree cannot access raw data: {worktree / 'data' / 'raw'}"
            )

        coarse_output = Path(fold["coarse_checkpoint"]).resolve().parent
        patch_output = Path(fold["patch_checkpoint"]).resolve().parent

        coarse_command = _training_command(
            worktree,
            coarse_output,
            checkpoint_name="best_dice.pt",
            latest_name="last.pt",
            module="src.training.train_coarse_unet",
            options=[
                "--epochs", "50",
                "--batch-size", "2",
                "--workers", "2",
                "--seed", "42",
                "--positive-weight", "100",
                "--augmentation", "geometric",
                "--deterministic",
            ],
        )
        if coarse_command:
            _run_logged(
                coarse_command,
                worktree,
                plan_dir / "logs" / fold_name / "coarse.log",
            )
        if not (coarse_output / "best_dice.pt").is_file():
            raise RuntimeError(
                f"Coarse training did not create {coarse_output / 'best_dice.pt'}"
            )

        patch_command = _training_command(
            worktree,
            patch_output,
            checkpoint_name="best.pt",
            latest_name="latest.pt",
            module="src.training.train_patch_unet",
            options=_patch_training_options(),
        )
        if patch_command:
            _run_logged(
                patch_command,
                worktree,
                plan_dir / "logs" / fold_name / "patch.log",
            )
        if not (patch_output / "best.pt").is_file():
            raise RuntimeError(
                f"Patch training did not create {patch_output / 'best.pt'}"
            )
        print(f"Completed OOF fold {fold_name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train coarse and Patch U-Nets for a prepared five-fold OOF plan. "
            "Requires AIStation/Linux with CUDA."
        )
    )
    parser.add_argument("--plan-dir", required=True)
    parser.add_argument(
        "--fold",
        action="append",
        help="Run only this fold; repeat to run multiple folds. Defaults to all.",
    )
    args = parser.parse_args()
    train_plan(Path(args.plan_dir).resolve(), args.fold)


if __name__ == "__main__":
    main()
