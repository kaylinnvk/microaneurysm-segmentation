"""Write common evaluation results without replacing an existing run."""

import csv
import json
import math
from pathlib import Path

import yaml


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: "NaN" if isinstance(value, float) and math.isnan(value) else value
                for key, value in row.items()
            })


def write_evaluation_report(result: dict, directory: str | Path) -> Path:
    """Export an evaluated result to a new directory. JSON null represents NaN."""
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=False)
    aggregate = {
        key: value for key, value in result.items() if key not in {"per_image", "threshold_analysis"}
    }
    if "fov_diagnostic" in aggregate:
        aggregate["fov_diagnostic"] = {
            key: value for key, value in aggregate["fov_diagnostic"].items() if key != "per_image"
        }
    with (output / "aggregate_metrics.json").open("x", encoding="utf-8") as handle:
        json.dump(_json_safe(aggregate), handle, indent=2, allow_nan=False)
        handle.write("\n")
    with (output / "evaluation_config.yaml").open("x", encoding="utf-8") as handle:
        yaml.safe_dump(result["config"], handle, sort_keys=False)
    _write_csv(output / "per_image_metrics.csv", [
        {
            "image_id": row["image_id"], "original_height": row["original_size"][0],
            "original_width": row["original_size"][1], "threshold": result["config"]["threshold"],
            **row["pixel"], **row["crop_support"],
        }
        for row in result["per_image"]
    ])
    lesion_rows = []
    regions = [("full_image", result["full_image"], result["per_image"])]
    if "fov_diagnostic" in result:
        fov = result["fov_diagnostic"]
        regions.append((fov["region"], fov, fov["per_image"]))
    for region, summary, per_image in regions:
        for scope, image_id, lesions in [
            ("pooled", "", summary["lesions"]),
            *(("per_image", row["image_id"], row["lesions"]) for row in per_image),
        ]:
            for protocol, metrics in lesions.items():
                lesion_rows.append({
                    "region": region, "scope": scope, "image_id": image_id,
                    "threshold": result["config"]["threshold"], "protocol": protocol, **metrics,
                })
    _write_csv(output / "lesion_metrics.csv", lesion_rows)
    if result["threshold_analysis"]:
        _write_csv(output / "threshold_analysis.csv", result["threshold_analysis"])
    return output
