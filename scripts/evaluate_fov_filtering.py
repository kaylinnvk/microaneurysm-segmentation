"""Exploratory cached FOV-filtering ablation; separate from frozen evaluation.

No model is called: selections are reranked from frozen coarse caches and
cached Patch U-Net probabilities are reconstructed with the unchanged final
protocol (uniform merge, alpha=.5, threshold=.5).  The native-RGB FOV mask is
diagnostic/post-hoc only and no candidate or frozen result is modified.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
from analyze_selector_fov import METHODS, COLORS, candidates, fov_mask, full_ranking, image_seed, learned_scores, load_cache, rgb_paths, score_vector, write_csv
from src.diagnostics.cached_analysis import _as_2d, fuse_probabilities, weighted_reconstruct
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.models.selector import load_selector_checkpoint
from src.selection.strategies import LearnedBenefitSelector, RankNormalizedHybridSelector

VERSION = 1
VARIANTS = ("original", "fov_1", "fov_10", "fov_skip", "benefit_gate")
VARIANT_LABELS = {"original":"Original top-K", "fov_1":"FOV-1 (>0%)", "fov_10":"FOV-10 (>=10%)", "fov_skip":"FOV-Skip", "benefit_gate":"Benefit-Gate"}
LINESTYLES = {"original":"-", "fov_1":"--", "fov_10":":", "fov_skip":"-.", "benefit_gate":(0, (3, 1, 1, 1))}


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8"); os.replace(temporary, path)


def validate_record(record: dict, patch_size: int) -> None:
    coarse, target = _as_2d(record["coarse_probs"]), _as_2d(record["target"])
    if coarse.shape != target.shape: raise ValueError("coarse/target geometry mismatch")
    if tuple(torch.as_tensor(record["individual_patch_probs"]).shape) != (len(record["coordinates"]), 1, patch_size, patch_size):
        raise ValueError("individual patch cache geometry mismatch")
    if set(candidates(record)) != {tuple(map(int, p)) for p in record["coordinates"]}: raise ValueError("candidate and patch coordinate sets differ")


def choose(variant: str, ranking: list[tuple[int, int]], overlap: dict[tuple[int, int], float], method: str, scores: np.ndarray, index: dict[tuple[int, int], int], budget: int) -> list[tuple[int, int]]:
    if variant == "original": return ranking[:budget]
    if variant == "fov_1": return [p for p in ranking if overlap[p] > 0][:budget]
    if variant == "fov_10": return [p for p in ranking if overlap[p] >= .1][:budget]
    if variant == "fov_skip": return [p for p in ranking[:budget] if overlap[p] > 0]
    if variant == "benefit_gate":
        if method not in {"v0", "v4b"}: return []
        return [p for p in ranking if overlap[p] > 0 and scores[index[p]] > 0][:budget]
    raise ValueError(f"Unknown variant: {variant}")


def evaluate(record: dict, selected: list[tuple[int, int]], patch_size: int) -> tuple[dict, dict]:
    coarse, target = _as_2d(record["coarse_probs"]), _as_2d(record["target"])
    lookup = {tuple(map(int, p)): i for i, p in enumerate(record["coordinates"])}
    indices = [lookup[p] for p in selected]
    patches = torch.as_tensor(record["individual_patch_probs"])[indices]
    refined, _ = weighted_reconstruct(coarse, patches, selected, patch_size, "uniform")
    accumulator = SegmentationMetricsAccumulator(.5)
    metrics = accumulator.update(fuse_probabilities(coarse, refined, .5), target)
    return metrics, accumulator.state_dict()


def aggregate(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows: grouped.setdefault(tuple(row[x] for x in ("method", "random_seed", "variant", "budget")), []).append(row)
    summaries=[]; paired=[]
    for key, group in sorted(grouped.items()):
        method, seed, variant, budget = key; accumulator = SegmentationMetricsAccumulator(.5)
        for row in group:
            state=row["accumulator_state"]
            for name in ("tp","fp","fn","matched","lesions","false_positives","empty_image_false_positives","empty_images","image_count"):
                setattr(accumulator, name, getattr(accumulator, name) + int(state[name]))
        summaries.append({"method":method,"random_seed":seed,"variant":variant,"budget":budget,"images":len(group),"mean_actual_patches":float(np.mean([r["actual_patches"] for r in group])),"mean_fov_overlap":float(np.nanmean([r["mean_fov_overlap"] for r in group])),**accumulator.compute()})
        originals={r["image_id"]:r for r in rows if r["method"] == method and r["random_seed"] == seed and r["budget"] == budget and r["variant"] == "original"}
        if variant != "original":
            matched=[(r, originals[r["image_id"]]) for r in group if r["image_id"] in originals]
            paired.append({"method":method,"random_seed":seed,"variant":variant,"budget":budget,"paired_images":len(matched),**{f"mean_delta_{field}":float(np.mean([r[field]-base[field] for r,base in matched])) for field in ("dice","lesion_sensitivity","false_positives_per_image","actual_patches","mean_fov_overlap")}})
    return summaries, paired


def plots(output: Path, summary: list[dict]) -> None:
    budgets=sorted({r["budget"] for r in summary}); methods=list(METHODS)
    # Random seed replicates are visually averaged, while seed-level rows stay in CSV.
    def mean_rows(method, variant):
        result=[]
        for budget in budgets:
            rows=[r for r in summary if r["method"] == method and r["variant"] == variant and r["budget"] == budget]
            if rows: result.append((budget, {key:float(np.mean([r[key] for r in rows])) for key in ("dice","lesion_sensitivity","false_positives_per_image","mean_actual_patches","mean_fov_overlap")}))
        return result
    fig, axes=plt.subplots(1,3,figsize=(14,3.7),layout="constrained")
    for ax, field, label in zip(axes,("dice","lesion_sensitivity","false_positives_per_image"),("Pooled Dice","Pooled lesion sensitivity","FP / image")):
        for method in methods:
            for variant in VARIANTS:
                if variant == "benefit_gate" and method not in {"v0","v4b"}: continue
                rows=mean_rows(method,variant)
                if rows: ax.plot([x[0] for x in rows],[x[1][field] for x in rows],color=COLORS[method],linestyle=LINESTYLES[variant],marker="o",ms=3,label=f"{method}: {VARIANT_LABELS[variant]}")
        ax.set(xlabel="K",ylabel=label); ax.set_xticks(budgets); ax.grid(axis="y",alpha=.25)
    axes[-1].legend(fontsize=5.5,ncol=2,frameon=False,loc="best")
    fig.savefig(output / "fov_filtering_metrics.png",dpi=300); fig.savefig(output / "fov_filtering_metrics.pdf"); plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for ax, field, label in zip(axes,("mean_actual_patches","mean_fov_overlap"),("Actual cached patches processed","Mean selected-patch FOV overlap")):
        for method in methods:
            for variant in VARIANTS:
                if variant == "benefit_gate" and method not in {"v0","v4b"}: continue
                rows=mean_rows(method,variant)
                if rows: ax.plot([x[0] for x in rows],[x[1][field] for x in rows],color=COLORS[method],linestyle=LINESTYLES[variant],marker="o",ms=3)
        ax.set(xlabel="K",ylabel=label); ax.set_xticks(budgets); ax.grid(axis="y",alpha=.25)
    fig.savefig(output / "fov_filtering_selection.png",dpi=300); fig.savefig(output / "fov_filtering_selection.pdf"); plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=("ddr","idrid"),required=True); parser.add_argument("--split",choices=("train","valid","test"),default="test",help="Split represented by the cache (default: test)."); parser.add_argument("--cache-dir",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--v0-checkpoint",type=Path,required=True); parser.add_argument("--v4b-checkpoint",type=Path,required=True); parser.add_argument("--split-csv",type=Path)
    parser.add_argument("--budgets",type=int,nargs="+",default=[5,10,25]); parser.add_argument("--random-seeds",type=int,nargs="+",default=[42,123,456,789,2026]); parser.add_argument("--threads",type=int,default=4); parser.add_argument("--resume",action="store_true"); parser.add_argument("--max-images",type=int)
    args=parser.parse_args()
    if any(x <= 0 for x in args.budgets) or args.threads < 1: parser.error("budgets and threads must be positive")
    torch.set_num_threads(args.threads); cache=load_cache(args.cache_dir); patch_size=cache.metadata.get("patch_size")
    if patch_size != 256: raise ValueError(f"Expected 256-pixel cache geometry, found {patch_size}")
    if cache.metadata.get("dataset") != args.dataset or cache.metadata.get("split") != args.split:
        raise ValueError(f"Cache provenance is dataset={cache.metadata.get('dataset')!r}, split={cache.metadata.get('split')!r}; requested dataset={args.dataset!r}, split={args.split!r}")
    split=args.split_csv or ROOT/f"data/splits/{args.dataset}/{args.split}.csv"; paths=rgb_paths(split)
    model, scaler, metadata=load_selector_checkpoint(args.v0_checkpoint); v0=LearnedBenefitSelector(model,scaler,metadata["feature_names"])
    model, scaler, metadata=load_selector_checkpoint(args.v4b_checkpoint); v4b=LearnedBenefitSelector(model,scaler,metadata["feature_names"])
    if v0.feature_schema != "original" or v4b.feature_schema != "v4b": raise ValueError("Expected frozen V0/original and V4b/v4b checkpoints")
    hybrid=RankNormalizedHybridSelector(v4b.model,v4b.scaler,v4b.feature_names,mlp_weight=.75)
    ids=cache.image_ids(); missing=sorted(set(ids)-set(paths))
    if missing: raise KeyError(f"{len(missing)} cache IDs are absent from requested {args.dataset}/{args.split} manifest; first={missing[:5]}")
    ids=ids[:args.max_images] if args.max_images else ids
    manifest_bytes=(args.cache_dir/"run.json").read_bytes(); cache_identity={"path":str(args.cache_dir.resolve()),"run_json_sha256":hashlib.sha256(manifest_bytes).hexdigest()}
    config={"version":VERSION,"exploratory_post_hoc":True,"dataset":args.dataset,"split":args.split,"cache_identity":cache_identity,"cache_metadata":cache.metadata,"fov_definition":"native RGB max(R,G,B) > 13","fov_use":"filtering ablation only; frozen candidates/results unchanged","budgets":args.budgets,"random_seeds":args.random_seeds,"alpha":.5,"threshold":.5,"patch_size":patch_size,"v0_checkpoint":str(args.v0_checkpoint.resolve()),"v4b_checkpoint":str(args.v4b_checkpoint.resolve()),"image_ids":ids}
    state_path=args.output_dir/"resume_state.json"; args.output_dir.mkdir(parents=True,exist_ok=True)
    if state_path.exists():
        state=json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("configuration") != config: raise ValueError("Output has incompatible configuration; use a fresh directory")
        if not args.resume: raise FileExistsError("Output exists; use --resume")
        done=set(state["completed_image_ids"])
    else: done=set(); atomic_json(state_path,{"configuration":config,"completed_image_ids":[]})
    for number,image_id in enumerate(ids,1):
        if image_id in done: continue
        if image_id not in paths: raise KeyError(f"{image_id} absent from split: {split}")
        record=cache.load(image_id)
        if record is None: raise ValueError(f"Invalid cache record: {image_id}")
        validate_record(record,patch_size); fov=fov_mask(paths[image_id]); coarse=torch.as_tensor(record["coarse_probs"]).float(); coarse=coarse if coarse.ndim == 3 else coarse.unsqueeze(0)
        if fov.shape != tuple(coarse.shape[-2:]): raise ValueError(f"RGB/cache shape mismatch for {image_id}")
        points=candidates(record); index={p:i for i,p in enumerate(points)}; overlap={(x,y):float(fov[y:y+patch_size,x:x+patch_size].mean()) for x,y in points}
        score_cache={method:score_vector(method,coarse,points,v0,v4b,hybrid)[0] for method in METHODS}; rows=[]
        for method in METHODS:
            for seed in (args.random_seeds if method == "random" else [None]):
                ranking=full_ranking(method,coarse,points,image_id,42 if seed is None else seed,v0,v4b,hybrid)
                for budget in args.budgets:
                    for variant in VARIANTS:
                        if variant == "benefit_gate" and method not in {"v0","v4b"}: continue
                        selected=choose(variant,ranking,overlap,method,score_cache[method],index,budget); metrics,state=evaluate(record,selected,patch_size)
                        rows.append({"dataset":args.dataset,"image_id":image_id,"method":method,"random_seed":"" if seed is None else seed,"variant":variant,"budget":budget,"actual_patches":len(selected),"mean_fov_overlap":float(np.mean([overlap[p] for p in selected])) if selected else np.nan,"zero_fov_selected":sum(overlap[p] == 0 for p in selected),"accumulator_state":state,**metrics})
        atomic_json(args.output_dir/"intermediate"/"images"/f"{image_id}.json",{"configuration":config,"image_id":image_id,"rows":rows}); done.add(image_id); atomic_json(state_path,{"configuration":config,"completed_image_ids":sorted(done)})
        print(f"[{number}/{len(ids)}] {image_id}",flush=True)
    rows=[row for path in sorted((args.output_dir/"intermediate"/"images").glob("*.json")) for row in json.loads(path.read_text(encoding="utf-8"))["rows"]]
    summary,paired=aggregate(rows); write_csv(args.output_dir/"per_image_fov_filtering.csv",rows); write_csv(args.output_dir/"fov_filtering_summary.csv",summary); write_csv(args.output_dir/"fov_filtering_paired_changes.csv",paired); atomic_json(args.output_dir/"analysis_metadata.json",config); plots(args.output_dir,summary)
    print(f"Completed exploratory cached FOV filtering: images={len(done)} output={args.output_dir}",flush=True)


if __name__ == "__main__": main()
