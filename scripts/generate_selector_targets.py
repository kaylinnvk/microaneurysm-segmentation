"""Generate DDR train OOF benefit labels for the learned patch selector."""

import argparse
from pathlib import Path

from src.training.selector_targets import generate_selector_target_dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate selector features and benefit labels using "
            "out-of-fold coarse and Patch U-Net checkpoints."
        )
    )
    parser.add_argument(
        "--fold-manifest",
        required=True,
        help="JSON file describing OOF folds, checkpoints, and image provenance",
    )
    parser.add_argument(
        "--output",
        default="outputs/selector/benefits_ddr_train.npz",
        help="Output NPZ path; existing files are never overwritten",
    )
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--patch-batch-size", type=int, default=8)
    parser.add_argument("--lambda-fp", type=float, default=1.0)
    parser.add_argument("--lesion-threshold", type=float, default=0.5)
    args = parser.parse_args()

    if args.patch_batch_size <= 0:
        parser.error("--patch-batch-size must be positive")
    if args.lambda_fp < 0:
        parser.error("--lambda-fp must be nonnegative")
    if not 0 <= args.lesion_threshold <= 1:
        parser.error("--lesion-threshold must be between 0 and 1")

    root = Path(args.root)
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    fold_manifest = Path(args.fold_manifest)
    if not fold_manifest.is_absolute():
        fold_manifest = root / fold_manifest

    metadata = generate_selector_target_dataset(
        root=root,
        fold_manifest_path=fold_manifest,
        output_path=output,
        device=args.device,
        patch_batch_size=args.patch_batch_size,
        lambda_fp=args.lambda_fp,
        lesion_threshold=args.lesion_threshold,
    )
    print(
        f"Saved {metadata['candidate_count']} OOF candidate labels from "
        f"{metadata['image_count']} DDR train images to {output}"
    )
    print(f"Metadata: {output.with_suffix(output.suffix + '.json')}")


if __name__ == "__main__":
    main()
