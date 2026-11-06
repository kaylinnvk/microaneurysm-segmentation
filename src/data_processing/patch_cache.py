"""Disk cache for unaugmented retinal image/mask patches."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


PATCH_CACHE_VERSION = 1


class PatchDiskCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(
        self,
        image_path: str | Path,
        mask_path: str | Path,
        x: int,
        y: int,
        patch_size: int,
    ) -> Path:
        """Create a key identifying the source files and crop."""
        image_path = Path(image_path).resolve()
        mask_path = Path(mask_path).resolve()

        image_stat = image_path.stat()
        mask_stat = mask_path.stat()

        parameters = {
            "version": PATCH_CACHE_VERSION,
            "image_path": str(image_path),
            "image_size": image_stat.st_size,
            "image_mtime": image_stat.st_mtime_ns,
            "mask_path": str(mask_path),
            "mask_size": mask_stat.st_size,
            "mask_mtime": mask_stat.st_mtime_ns,
            "x": int(x),
            "y": int(y),
            "patch_size": int(patch_size),
        }

        key = hashlib.sha256(
            json.dumps(
                parameters,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        return self.root / key[:2] / f"{key}.npz"

    def load(self, path: Path):
        """Return cached image/mask or None."""
        if not path.is_file():
            return None

        try:
            with np.load(path, allow_pickle=False) as data:
                image = data["image"].copy()
                mask = data["mask"].copy()

            if (
                image.dtype != np.uint8
                or image.ndim != 3
                or image.shape[2] != 3
                or mask.ndim != 2
                or image.shape[:2] != mask.shape
            ):
                return None

            return image, mask

        except (OSError, ValueError, KeyError, EOFError):
            return None

    def save(
        self,
        path: Path,
        image: np.ndarray,
        mask: np.ndarray,
    ):
        """Atomically write one unaugmented patch."""
        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent,
                suffix=".npz",
                delete=False,
            ) as f:
                temp_path = Path(f.name)

                # Uncompressed for faster loading.
                np.savez(
                    f,
                    image=image,
                    mask=mask,
                )

                f.flush()
                os.fsync(f.fileno())

            os.replace(temp_path, path)

        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
