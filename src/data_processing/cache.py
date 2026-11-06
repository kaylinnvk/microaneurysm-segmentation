"""Utilities for caching deterministic patch coordinates."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

CACHE_VERSION = 2

def make_cache_key(parameters: dict) -> str:
    """Generate a deterministic hash from cache parameters."""
    payload = {
        "version": CACHE_VERSION,
        "parameters": parameters,
    }

    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()[:16]


def load_cache(
    cache_path: Path,
    parameters: dict | None = None,
    return_payload: bool = False,
):
    """Load a cache payload, returning ``None`` if it is unusable.

    The caller validates coordinates against the image grids because those
    checks need per-image dimensions.  Storing parameters in the payload makes
    a cache self-describing and protects against an accidentally reused file.
    """
    if not cache_path.is_file():
        return None

    try:
        with cache_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if (
            not isinstance(payload, dict)
            or payload.get("version") != CACHE_VERSION
            or not isinstance(payload.get("coordinates"), dict)
        ):
            return None

        if parameters is not None and payload.get("parameters") != parameters:
            return None

        return payload if return_payload else payload["coordinates"]

    except (OSError, ValueError, KeyError, TypeError):
        # Corrupted or incompatible cache: recompute it.
        return None


def save_cache(
    cache_path: Path,
    coordinates: dict,
    parameters: dict | None = None,
):
    """Save patch coordinates as JSON."""
    cache_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "version": CACHE_VERSION,
        "parameters": parameters or {},
        "coordinates": coordinates,
    }

    # Write to a temporary file before replacing the cache.
    # This avoids leaving a partially written JSON file.
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache_path.parent,
            suffix=".tmp",
            delete=False,
        ) as f:
            temp_path = Path(f.name)
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, cache_path)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
