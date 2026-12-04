"""Stream, compare, and resumably diagnose frozen prediction caches on CPU.

No model is loaded.  Each record is released before the next is loaded, so
memory is bounded by a single cache entry instead of the full cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.diagnostics.cached_analysis import (PredictionCache, candidate_coverage,
    fuse_probabilities, lesion_complementarity, oracle_select,
    oracle_select_dice_gain, weighted_reconstruct)
from src.evaluation.metrics import SegmentationMetricsAccumulator

ANALYSIS_VERSION = 3


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temp, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows: return
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    os.replace(temp, path)


def ram_gib() -> float | None:
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    except (ImportError, AttributeError):
        return None


def logger_for(output: Path, level: str) -> logging.Logger:
    log = logging.getLogger("cached_diagnostics"); log.handlers.clear(); log.setLevel(level)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output / "analysis.log", encoding="utf-8")):
        handler.setFormatter(formatter); log.addHandler(handler)
    return log


def config_for(args, metadata: dict) -> dict:
    # Preserve the former --prediction coarse_probs / patch_probs behaviour
    # when callers have not opted into fusion configuration lists.
    alphas = args.fusion_alphas or ([args.fusion_alpha] if args.fusion_alpha is not None else [0.0 if args.prediction == "coarse_probs" else 1.0])
    weights = args.overlap_weights or [args.overlap_weight]
    return {"version": ANALYSIS_VERSION, "metadata": metadata, "thresholds": args.thresholds,
            "lesion_threshold": args.lesion_threshold, "max_images": args.max_images,
            "configs": [{"name": f"{weight}_a{alpha:g}", "overlap_weight": weight, "fusion_alpha": alpha}
                        for weight in weights for alpha in alphas],
            "oracle_budgets": args.oracle_budgets, "dice_oracle_budgets": args.dice_oracle_budgets}


def config_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def probabilities(record: dict, item: dict, patch_size: int) -> torch.Tensor:
    patch = record["patch_probs"] if item["overlap_weight"] == "uniform" else weighted_reconstruct(
        record["coarse_probs"], record["individual_patch_probs"], record["coordinates"], patch_size, "hann")[0]
    return fuse_probabilities(record["coarse_probs"], patch, item["fusion_alpha"])


def accumulators_from(state: dict, config: dict) -> dict:
    saved = state.get("accumulators", {}); result = {}
    for item in config["configs"]:
        result[item["name"]] = {}
        for threshold in config["thresholds"]:
            old = saved.get(item["name"], {}).get(str(threshold))
            result[item["name"]][threshold] = SegmentationMetricsAccumulator.from_state_dict(old) if old else SegmentationMetricsAccumulator(threshold)
    return result


def save_state(path: Path, state: dict, accs: dict) -> None:
    state["accumulators"] = {name: {str(t): a.state_dict() for t, a in values.items()} for name, values in accs.items()}
    atomic_json(path, state)


def report_progress(log, stage, index, total, image_id, started, every):
    if index != total and index % every: return
    elapsed = time.perf_counter() - started; eta = (total - index) * elapsed / index; ram = ram_gib()
    log.info("%s [%d/%d] image=%s | elapsed=%.0fs | ETA=%.0fs%s", stage, index, total, image_id, elapsed, eta, f" | RAM={ram:.2f} GiB" if ram is not None else "")


def run_oracle(cache, ids, args, config, output, log, kind, budgets):
    if not budgets:
        log.info("Skipping %s oracle: no budgets requested", kind); return
    root = output / "intermediate" / f"oracle_{kind}"
    log.info("Starting %s oracle; budgets=%s", kind, budgets); maximum = max(budgets)
    all_rows = []
    fields = ("tp", "fp", "fn", "matched", "lesions", "false_positives",
              "empty_image_false_positives", "empty_images", "image_count")
    for item in config["configs"]:
        stage = root / item["name"]; stage.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        for index, image_id in enumerate(ids, 1):
            destination = stage / f"{image_id}.json"
            if not (args.resume and destination.is_file()):
                record = cache.load(image_id)
                if record is None: continue
                selected = (oracle_select(record["target"], record["coordinates"], args.patch_size, maximum) if kind == "coverage" else oracle_select_dice_gain(
                    record["coarse_probs"], record["individual_patch_probs"], record["coordinates"], record["target"], args.patch_size, maximum, args.lesion_threshold, item["fusion_alpha"], item["overlap_weight"]))
                rows = []
                for budget in budgets: # Nested budgets deliberately reuse one greedy prefix.
                    coords = selected[:budget]; indices = [record["coordinates"].index(c) for c in coords]
                    patch, _ = weighted_reconstruct(record["coarse_probs"], record["individual_patch_probs"][indices], coords, args.patch_size, item["overlap_weight"])
                    metric = SegmentationMetricsAccumulator(args.lesion_threshold); metric.update(fuse_probabilities(record["coarse_probs"], patch, item["fusion_alpha"]), record["target"])
                    rows.append({"requested_budget": budget, "actual_selected_patch_count": len(coords), "accumulator_state": metric.state_dict(), **metric.compute()})
                atomic_json(destination, {"analysis_version": ANALYSIS_VERSION, "configuration": item, "image_id": image_id, "rows": rows})
            report_progress(log, f"{kind} oracle {item['name']}", index, len(ids), image_id, started, args.progress_every)
        combined = {budget: SegmentationMetricsAccumulator(args.lesion_threshold) for budget in budgets}
        actual_counts = {budget: 0 for budget in budgets}; image_counts = {budget: 0 for budget in budgets}
        for path in stage.glob("*.json"):
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("analysis_version") != ANALYSIS_VERSION or saved.get("configuration") != item:
                raise ValueError(f"incompatible oracle checkpoint: {path}")
            for row in saved["rows"]:
                budget = row["requested_budget"]; target = combined[budget]
                actual_counts[budget] += row["actual_selected_patch_count"]; image_counts[budget] += 1
                for field in fields: setattr(target, field, getattr(target, field) + int(row["accumulator_state"][field]))
        for budget, accumulator in combined.items():
            all_rows.append({"configuration": item["name"], "fusion_alpha": item["fusion_alpha"], "overlap_weight": item["overlap_weight"], "requested_budget": budget, "actual_selected_patch_count_total": actual_counts[budget], "actual_selected_patch_count_mean": actual_counts[budget] / image_counts[budget] if image_counts[budget] else 0, **accumulator.compute()})
    write_csv(output / ("oracle_budget.csv" if kind == "coverage" else "dice_gain_oracle_budget.csv"),
              all_rows)
    plot_oracle(output, kind, all_rows)
    log.info("Finished %s oracle; per-image checkpoints=%s", kind, root)


def plot_oracle(output, kind, rows):
    plt.figure()
    for name in sorted({row["configuration"] for row in rows}):
        group = [row for row in rows if row["configuration"] == name]
        plt.plot([row["requested_budget"] for row in group], [row["dice"] for row in group], marker="o", label=name)
    plt.xlabel("Requested patch budget"); plt.ylabel("Pooled Dice"); plt.legend(); plt.tight_layout()
    plt.savefig(output / ("oracle_performance_vs_budget.png" if kind == "coverage" else "dice_gain_oracle_performance_vs_budget.png"), dpi=160); plt.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", required=True); p.add_argument("--output-dir", required=True)
    p.add_argument("--thresholds", type=float, nargs="+", default=[.05,.1,.2,.3,.4,.5,.6,.7,.8,.9])
    p.add_argument("--prediction", choices=("coarse_probs", "patch_probs"), default="patch_probs", help="Legacy option; alpha 1 remains the default.")
    p.add_argument("--patch-size", type=int, required=True); p.add_argument("--fusion-alpha", type=float)
    p.add_argument("--fusion-alphas", type=float, nargs="+"); p.add_argument("--overlap-weight", choices=("uniform","hann"), default="uniform")
    p.add_argument("--overlap-weights", choices=("uniform","hann"), nargs="+")
    p.add_argument("--oracle-budgets", type=int, nargs="*", default=[]); p.add_argument("--dice-oracle-budgets", type=int, nargs="*", default=[])
    p.add_argument("--lesion-threshold", type=float); p.add_argument("--max-images", type=int); p.add_argument("--threads", type=int)
    p.add_argument("--resume", action="store_true"); p.add_argument("--force-recompute", action="store_true")
    p.add_argument("--progress-every", type=int, default=5); p.add_argument("--log-level", choices=("DEBUG","INFO","WARNING"), default="INFO")
    args = p.parse_args()
    if args.patch_size <= 0 or args.progress_every <= 0 or (args.max_images is not None and args.max_images <= 0): p.error("sizes and progress interval must be positive")
    if args.resume and args.force_recompute: p.error("--resume and --force-recompute are mutually exclusive")
    if any(not 0 <= x <= 1 for x in (args.fusion_alphas or []) + ([] if args.fusion_alpha is None else [args.fusion_alpha])): p.error("fusion alphas must be in [0,1]")
    if any(x < 0 for x in args.oracle_budgets + args.dice_oracle_budgets): p.error("oracle budgets must be non-negative")
    if args.threads:
        if args.threads < 1: p.error("threads must be positive")
        torch.set_num_threads(args.threads)
    output = Path(args.output_dir); output.mkdir(parents=True, exist_ok=True); log = logger_for(output, args.log_level)
    cache = PredictionCache(args.cache_dir)
    if not cache.manifest_path.is_file(): raise FileNotFoundError(f"cache manifest not found: {cache.manifest_path}")
    manifest = json.loads(cache.manifest_path.read_text(encoding="utf-8"))
    if manifest.get("cache_version") != 1 or not isinstance(manifest.get("metadata"), dict): raise ValueError("cache manifest is invalid or incompatible")
    cache.metadata = manifest["metadata"]
    if cache.metadata.get("patch_size") != args.patch_size: p.error(f"--patch-size must match cached provenance ({cache.metadata.get('patch_size')})")
    args.lesion_threshold = cache.metadata.get("patch_threshold", .5) if args.lesion_threshold is None else args.lesion_threshold
    ids = cache.image_ids(); ids = ids[:args.max_images] if args.max_images else ids
    if not ids: raise ValueError("no cache record files found")
    config = config_for(args, cache.metadata); state_path = output / "analysis_state.json"; digest = config_hash(config)
    if args.force_recompute: state_path.unlink(missing_ok=True)
    state = {"configuration": config, "configuration_sha256": digest, "completed_image_ids": []}
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("configuration_sha256") != digest: raise ValueError("resume state is incompatible with cache provenance or analysis configuration")
    elif state_path.exists(): raise FileExistsError(f"{state_path} exists; use --resume or --force-recompute")
    accs = accumulators_from(state, config); completed = set(state["completed_image_ids"])
    log.info("Found %d cached images; selected=%d | cache=%s | output=%s", len(cache.image_ids()), len(ids), cache.root, output)
    log.info("Provenance coarse=%s epoch=%s; patch=%s epoch=%s; precision=%s", cache.metadata.get("coarse_checkpoint_name"), cache.metadata.get("coarse_epoch"), cache.metadata.get("patch_checkpoint_name"), cache.metadata.get("patch_epoch"), cache.metadata.get("precision"))
    log.info("Config thresholds=%s fusion=%s threads=%d | RSS=%s GiB", args.thresholds, config["configs"], torch.get_num_threads(), f"{ram_gib():.2f}" if ram_gib() is not None else "unknown")
    log.info("Starting cache validation, coarse/patch/fusion evaluation, threshold sweep, PR/FROC, complementarity and coverage")
    started = time.perf_counter(); per_dir = output / "intermediate" / "images"; per_dir.mkdir(parents=True, exist_ok=True); invalid = []
    for index, image_id in enumerate(ids, 1):
        if image_id in completed: continue
        record = cache.load(image_id)
        if record is None: invalid.append(image_id); log.warning("Invalid cache entry: %s", image_id); continue
        values = {item["name"]: probabilities(record, item, args.patch_size) for item in config["configs"]}
        per = {"image_id": image_id, "candidate_coverage": candidate_coverage(record["target"], record["candidate_coordinates"], args.patch_size), "complementarity": {}}
        for item in config["configs"]:
            for accumulator in accs[item["name"]].values(): accumulator.update(values[item["name"]], record["target"])
            per["complementarity"][item["name"]] = lesion_complementarity(record["coarse_probs"], values[item["name"]], record["target"], args.lesion_threshold)
        atomic_json(per_dir / f"{image_id}.json", per); completed.add(image_id); state["completed_image_ids"] = sorted(completed); save_state(state_path, state, accs)
        report_progress(log, "Baseline", index, len(ids), image_id, started, args.progress_every)
    rows=[]
    for item in config["configs"]:
        for threshold, accumulator in accs[item["name"]].items():
            metric=accumulator.compute(); rows.append({"configuration":item["name"], "overlap_weight":item["overlap_weight"], "fusion_alpha":item["fusion_alpha"], "threshold":threshold, "recall":metric["sensitivity"], **metric})
    write_csv(output / "threshold_sweep.csv", rows); write_csv(output / "precision_recall.csv", [{"configuration":r["configuration"],"threshold":r["threshold"],"precision":r["precision"],"recall":r["recall"]} for r in rows]); write_csv(output / "froc.csv", [{"configuration":r["configuration"],"threshold":r["threshold"],"lesion_sensitivity":r["lesion_sensitivity"],"false_positives_per_image":r["false_positives_per_image"]} for r in rows])
    for x,y,name in (("threshold","dice","dice_vs_threshold.png"),("recall","precision","precision_recall.png"),("false_positives_per_image","lesion_sensitivity","froc.png")):
        plt.figure()
        for item in config["configs"]:
            group=[r for r in rows if r["configuration"]==item["name"]]; plt.plot([r[x] for r in group],[r[y] for r in group],marker="o",label=item["name"])
        plt.legend(); plt.tight_layout(); plt.savefig(output/name,dpi=160); plt.close()
    log.info("Finished baseline/PR/FROC/report stages: valid=%d/%d invalid=%d",len(completed),len(ids),len(invalid))
    run_oracle(cache, ids, args, config, output, log, "coverage", args.oracle_budgets); run_oracle(cache, ids, args, config, output, log, "dice_gain", args.dice_oracle_budgets)
    atomic_json(output / "summary.json", {"configuration":config,"images_completed":len(completed),"images_requested":len(ids),"invalid_records":invalid,"threshold_sweep":rows,"elapsed_seconds":time.perf_counter()-started})
    log.info("Completed analysis in %.1fs; summary=%s",time.perf_counter()-started,output/"summary.json")


if __name__ == "__main__": main()
