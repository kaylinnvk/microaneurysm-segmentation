"""Reproducibly generate final figures and tables from saved experiment outputs.

Run from the repository root: ``python scripts/generate_final_figures.py``.
The script deliberately uses CSV/JSON artifacts as its numerical source; it does
not parse narrative documentation or run model inference.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "final_figures"
APP = OUT / "appendix"
TAB = ROOT / "outputs" / "final_tables"
PALETTE = {"random":"#999999", "probability":"#0072B2", "uncertainty":"#E69F00",
           "v0":"#009E73", "v4b":"#56B4E9", "hybrid":"#CC79A7", "coarse":"#333333", "exhaustive":"#D55E00"}
LABEL = {"random":"Random", "probability":"Probability", "uncertainty":"Uncertainty",
         "v0":"V0", "v4b":"V4b", "hybrid":"Hybrid (V4b+uncertainty)", "coarse":"Coarse-only",
         "exhaustive":"Exhaustive fusion"}

def csv(path): return pd.read_csv(ROOT / path)
def jload(path):
    with open(ROOT / path, encoding="utf-8") as f: return json.load(f)
def save(fig, name, appendix=False, apply_tight_layout=True):
    dest = APP if appendix else OUT
    dest.mkdir(parents=True, exist_ok=True)
    if apply_tight_layout:
        fig.tight_layout()
    fig.savefig(dest / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(dest / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
                         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})

def test_rows(dataset="ddr"):
    prefix = f"outputs/{dataset}_test_frozen"
    v0 = csv(f"{prefix}_v0/heuristic_selector_comparison.csv")
    v0.loc[v0.selector == "learned", "selector"] = "v0"
    v4 = csv(f"{prefix}_v4b_hybrid/heuristic_selector_comparison.csv")
    v4.loc[v4.selector == "learned", "selector"] = "v4b"
    frames = [v0, v4]
    d = pd.concat(frames, ignore_index=True)
    # The five random runs are independent seeds.  The other rows are single
    # frozen runs, so this also leaves their saved pooled metrics untouched.
    keys = ["selector", "requested_budget"]
    numeric = d.select_dtypes(include="number").columns.tolist()
    result = d.groupby(keys, as_index=False)[numeric].mean()
    expected = {m for m in ["random", "probability", "uncertainty", "v0", "v4b", "hybrid"]}
    found = set(result.selector)
    if found != expected:
        raise ValueError(f"Unexpected frozen selectors after aggregation: {found}")
    counts = result.groupby(keys).size()
    if not (counts == 1).all() or set(result.requested_budget) != {5, 10, 25}:
        raise ValueError("Each selector/budget quality result must occur exactly once after aggregation")
    return result

def baseline_rows(dataset="ddr"):
    path = "outputs/ddr_test_frozen_baselines_corrected/summary.json" if dataset == "ddr" else "outputs/idrid_test_frozen_baselines/summary.json"
    s = jload(path)["threshold_sweep"]
    d = pd.DataFrame(s)
    return d[(d.threshold == .5) & d.configuration.isin(["uniform_a0", "uniform_a0.5"])].copy()

def plot_external_quantitative(idrid, base):
    """External IDRiD results; never combine them with frozen DDR aggregates."""
    methods=["probability","uncertainty","v0","v4b","hybrid"]
    for metric, ylabel, stem in [("dice","Dice","main_idrid_dice_vs_budget"), ("false_positives_per_image","False positives / image","main_idrid_fp_vs_budget")]:
        fig,ax=plt.subplots(figsize=(6.5,3.8))
        for m in methods:
            z=idrid[idrid.selector==m].sort_values("requested_budget")
            ax.plot(z.requested_budget,z[metric],"o-",color=PALETTE[m],label=LABEL[m])
        for config,key,ls in [("uniform_a0","coarse","--"),("uniform_a0.5","exhaustive",":")]:
            z=base[base.configuration==config]
            if len(z): ax.axhline(z[metric].iloc[0],color=PALETTE[key],ls=ls,label=LABEL[key])
        ax.set(xlabel="Patch budget K (patches/image)",ylabel=ylabel,xticks=[5,10,25]); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False,ncol=2); save(fig,stem)
    fig,ax=plt.subplots(figsize=(6.2,4.0)); froc=csv("outputs/idrid_test_frozen_baselines/froc.csv")
    for config,key in [("uniform_a0","coarse"),("uniform_a0.5","exhaustive")]:
        z=froc[froc.configuration==config].sort_values("false_positives_per_image")
        ax.plot(z.false_positives_per_image,z.lesion_sensitivity,lw=2,color=PALETTE[key],label=LABEL[key])
    for m in methods:
        z=idrid[idrid.selector==m]
        ax.scatter(z.false_positives_per_image,z.lesion_sensitivity,s=34,color=PALETTE[m],label=f"{LABEL[m]} (fixed K)")
    ax.set(xlabel="False positives / image",ylabel="Lesion sensitivity"); ax.grid(alpha=.25); ax.legend(frameon=False,ncol=2); save(fig,"main_idrid_froc")

def plot_cross_dataset(ddr, ddr_base, idrid, idrid_base):
    methods=["uncertainty","v0","v4b","hybrid"]
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
    for ax, data, base, title in zip(axs,[ddr,idrid],[ddr_base,idrid_base],["DDR held-out test (n=225)","IDRiD external test (n=27)"]):
        for m in methods:
            z=data[data.selector==m].sort_values("requested_budget")
            ax.plot(z.requested_budget,z.dice,"o-",color=PALETTE[m],label=LABEL[m])
        for config,key,ls in [("uniform_a0","coarse","--"),("uniform_a0.5","exhaustive",":")]:
            z=base[base.configuration==config]
            ax.axhline(z.dice.iloc[0],color=PALETTE[key],ls=ls,label=LABEL[key])
        ax.set(title=title,xlabel="Patch budget K",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25)
    axs[0].set_ylabel("Pooled Dice"); axs[1].legend(frameon=False,fontsize=7); save(fig,"main_cross_dataset_dice")
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
    for ax, data, base, title in zip(axs,[ddr,idrid],[ddr_base,idrid_base],["DDR held-out test (n=225)","IDRiD external test (n=27)"]):
        for m in methods:
            z=data[data.selector==m].sort_values("requested_budget")
            ax.plot(z.requested_budget,z.lesion_sensitivity,"o-",color=PALETTE[m],label=LABEL[m])
        for config,key,ls in [("uniform_a0","coarse","--"),("uniform_a0.5","exhaustive",":")]:
            z=base[base.configuration==config]
            ax.axhline(z.lesion_sensitivity.iloc[0],color=PALETTE[key],ls=ls,label=LABEL[key])
        ax.set(title=title,xlabel="Patch budget K",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25)
    axs[0].set_ylabel("Lesion sensitivity"); axs[1].legend(frameon=False,fontsize=7); save(fig,"main_cross_dataset_lesion_sensitivity")

def plot_budget_metrics(d, base):
    methods = ["random", "probability", "uncertainty", "v0", "v4b", "hybrid"]
    specs = [("dice", "Dice", "main_heldout_dice_vs_budget"),
             ("lesion_sensitivity", "Lesion sensitivity", "main_heldout_lesion_sensitivity_vs_budget"),
             ("false_positives_per_image", "False positives / image", "main_heldout_fp_vs_budget")]
    for metric, ylabel, name in specs:
        fig, ax = plt.subplots(figsize=(6.7, 3.8))
        for m in methods:
            x = d[d.selector == m].sort_values("requested_budget")
            if len(x): ax.plot(x.requested_budget, x[metric], "o-", label=LABEL[m], color=PALETTE[m])
        if metric in base:
            coarse = base.loc[base.configuration == "uniform_a0", metric]
            exhaustive = base.loc[base.configuration == "uniform_a0.5", metric]
            if len(coarse): ax.axhline(coarse.iloc[0], color=PALETTE["coarse"], ls="--", label=LABEL["coarse"])
            if len(exhaustive): ax.axhline(exhaustive.iloc[0], color=PALETTE["exhaustive"], ls=":", label=LABEL["exhaustive"])
        ax.set(xlabel="Patch budget K (patches/image)", ylabel=ylabel, xticks=[5, 10, 25])
        ax.legend(ncol=2, frameon=False); ax.grid(axis="y", alpha=.25); save(fig, name)

def plot_froc(d, base):
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    froc = csv("outputs/ddr_test_frozen_baselines_corrected/froc.csv")
    # Raw FROC contains configuration/threshold rows; label only requested curves.
    for config, label, color in [("uniform_a0", "Coarse-only", PALETTE["coarse"]), ("uniform_a0.5", "Exhaustive fusion", PALETTE["exhaustive"])]:
        z = froc[froc.configuration == config].sort_values("false_positives_per_image")
        if len(z): ax.plot(z.false_positives_per_image, z.lesion_sensitivity, color=color, lw=2, label=label)
    for m in ["random", "probability", "uncertainty", "v0", "v4b", "hybrid"]:
        z = d[d.selector == m]
        ax.scatter(z.false_positives_per_image, z.lesion_sensitivity, s=35, color=PALETTE[m], marker="o", label=f"{LABEL[m]} (fixed K)")
    ax.set(xlabel="False positives / image", ylabel="Lesion sensitivity"); ax.grid(alpha=.25)
    ax.legend(frameon=False, ncol=2); save(fig, "main_heldout_froc")

def runtime_rows():
    """Aggregate timing seeds and map only benchmarked configuration IDs."""
    raw = csv("outputs/ddr_test_frozen_runtime_v2/runtime_summary.csv")
    metadata = {
        "coarse": ("coarse", 0), "exhaustive": ("exhaustive", 0),
        "probability": ("probability", None), "random": ("random", None),
        "uncertainty": ("uncertainty", None), "v0": ("v0", None),
        "v4b": ("v4b", None), "hybrid_w0.75": ("hybrid", None),
    }
    if set(raw.configuration) != set(metadata):
        raise ValueError(f"Unexpected runtime configuration metadata: {sorted(set(raw.configuration))}")
    r = raw.copy()
    r["selector"] = r.configuration.map(lambda x: metadata[x][0])
    r["requested_budget"] = [metadata[c][1] if metadata[c][1] is not None else int(b)
                             for c, b in zip(r.configuration, r.budget)]
    numeric = r.select_dtypes(include="number").columns.tolist()
    r = r.groupby(["selector", "requested_budget"], as_index=False)[numeric].mean()
    expected = {(m, k) for m in ["random", "probability", "uncertainty", "v0", "v4b", "hybrid"] for k in [5, 10, 25]}
    expected |= {("coarse", 0), ("exhaustive", 0)}
    actual = set(zip(r.selector, r.requested_budget))
    if actual != expected or r.duplicated(["selector", "requested_budget"]).any():
        raise ValueError("Each expected runtime configuration must occur exactly once after aggregation")
    return r

def plot_runtime(d, base):
    r = runtime_rows()
    fig, ax = plt.subplots(figsize=(6.7, 3.8))
    for m, z in r.groupby("selector", sort=False):
        ax.plot(z.requested_budget.astype(str), z.mean_seconds, "o", color=PALETTE[m], label=LABEL[m])
    ax.set(yscale="log", ylabel="End-to-end latency (s/image)", xlabel="Method and patch budget")
    ax.tick_params(axis="x", rotation=45); ax.grid(axis="y", alpha=.25); ax.legend(frameon=False, ncol=2); save(fig, "main_runtime_vs_budget")
    # Join only on the explicit frozen benchmark metadata, never on a prefix.
    quality = d[["selector", "requested_budget", "dice"]]
    points = r.merge(quality, on=["selector", "requested_budget"], how="inner", validate="one_to_one")
    if len(points) != 18:
        raise ValueError(f"Expected 18 selective quality/runtime points, got {len(points)}")
    fig, ax=plt.subplots(figsize=(6.4,4.7))
    markers={5:"o",10:"s",25:"^"}
    for m, z in points.groupby("selector", sort=False):
        for _, row in z.iterrows():
            ax.scatter(row.mean_seconds,row.dice,color=PALETTE[m],marker=markers[row.requested_budget],s=50,edgecolor="white",linewidth=.45)
    # Baseline quality is measured in the corrected saved reference summaries.
    references=[("uniform_a0", "coarse", "Coarse-only"), ("uniform_a0.5", "exhaustive", "Exhaustive fusion")]
    for config, key, label in references:
        timing=r[(r.selector==key)&(r.requested_budget==0)].iloc[0]
        q=base[base.configuration==config].iloc[0]
        ax.scatter(timing.mean_seconds,q.dice,color=PALETTE[key],marker="D",s=58,edgecolor="white",linewidth=.45,label=label,zorder=4)
        offset, valign = ((4, -14), "top") if key == "exhaustive" else ((4, 4), "bottom")
        ax.annotate(label,(timing.mean_seconds,q.dice),xytext=offset,textcoords="offset points",fontsize=7,va=valign)
    method_labels={**LABEL, "hybrid":"Hybrid"}
    method_handles=[plt.Line2D([],[],marker="o",linestyle="",color=PALETTE[m],label=method_labels[m]) for m in ["random","probability","uncertainty","v0","v4b","hybrid"]]
    budget_handles=[plt.Line2D([],[],marker=marker,linestyle="",color="#444444",label=f"K={k}") for k,marker in markers.items()]
    # Both legends live in a dedicated band below the axes so neither can
    # conceal an operating point at either end of the log-latency axis.
    fig.legend(handles=budget_handles,title="Budget",frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,.14),fontsize=7,title_fontsize=8)
    fig.legend(handles=method_handles,title="Method",frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,.015),fontsize=7,title_fontsize=8)
    fig.subplots_adjust(bottom=.31, top=.95)
    ax.set(xscale="log",xlabel="End-to-end latency (s/image; log scale)",ylabel="Pooled Dice"); ax.grid(alpha=.25); save(fig,"main_quality_runtime_tradeoff",apply_tight_layout=False)
    # Candidate scaling (only methods with retained timing rows).
    z=r[r.selector.isin(["uncertainty","v0","v4b","hybrid"])].copy()
    fig,ax=plt.subplots(figsize=(6.2,3.8))
    for m,g in z.groupby("selector"):
        ax.plot(g.mean_selected_patches,g.mean_seconds,"o-",label=LABEL[m],color=PALETTE[m])
    ax.set(xlabel="Selected candidate patches / image",ylabel="End-to-end latency (s/image)",yscale="log"); ax.grid(alpha=.25); ax.legend(frameon=False); save(fig,"appendix_candidate_count_latency",True)

def plot_ablations():
    seed=csv("outputs/selector/expanded_variant_analysis/variant_seed_aggregate.csv")
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    for k, z in seed[seed.metric=="mean_benefit"].groupby("k"):
        z=z.set_index("variant").reindex(["v4a","v4b","v4c"])
        ax.errorbar(z.index, z["mean"], yerr=z["std"], marker="o", capsize=3,label=f"K={k}")
    ax.set(xlabel="Feature variant",ylabel="OOF benefit@K (mean across images)"); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False); save(fig,"appendix_oof_topk_feature_ablation",True)
    rank=csv("outputs/selector/combined_shift_v0_v4/ranking_summary_corrected.csv")
    z=rank[rank.selector.isin(["v0","v4b","v4c","uncertainty","probability"])].copy()
    fig,ax=plt.subplots(figsize=(6.6,3.8))
    for scope,g in z.groupby("scope"):
        g=g.set_index("selector")
        ax.scatter(g.index, g.benefit_at_5, s=55,label=scope.replace("_"," "))
    ax.set(xlabel="Selector",ylabel="Benefit@5"); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False); save(fig,"appendix_oof_vs_ddr_ranking_gap",True)
    h=csv("outputs/ddr_valid_v4b_uncertainty_hybrid/hybrid_selector_comparison.csv")
    h["mlp_weight"] = h.selector.str.extract(r"hybrid_w([0-9.]+)")[0].astype(float)
    fig,axs=plt.subplots(1,3,figsize=(9,3.2),sharex=True)
    for ax,col,lab in zip(axs,["dice","lesion_sensitivity","false_positives_per_image"],["Dice","Lesion sensitivity","FP/image"]):
        for k,g in h.groupby("requested_budget"): ax.plot(g.mlp_weight,g[col],"o-",label=f"K={k}")
        ax.set(xlabel="MLP weight",ylabel=lab); ax.grid(alpha=.25)
    axs[0].legend(frameon=False); save(fig,"appendix_hybrid_weight_ablation",True)

def plot_mlp_development_summary():
    """OOF standalone-benefit ranking; not a downstream segmentation figure."""
    original=csv("outputs/selector/combined_shift_v0_v4/ranking_summary_corrected.csv")
    v0=original[(original.scope=="oof_selector_validation")&(original.selector=="v0")]
    early=csv("outputs/selector_variant_analysis_20261204/variant_seed_aggregate.csv")
    expanded=csv("outputs/selector/expanded_variant_analysis/variant_seed_aggregate.csv")
    all_rows=[]
    for k in [5,10,25]:
        if len(v0): all_rows.append({"variant":"v0","k":k,"mean":v0.iloc[0][f"benefit_at_{k}"],"std":0.0})
    for frame in [early,expanded]:
        z=frame[frame.metric=="mean_benefit"][["variant","k","mean","std"]]
        all_rows.extend(z.to_dict("records"))
    d=pd.DataFrame(all_rows); order=["v0","v1","v2","v3","v4a","v4b","v4c"]
    fig,ax=plt.subplots(figsize=(7.2,3.8))
    for k,g in d.groupby("k"):
        g=g.set_index("variant").reindex(order)
        ax.errorbar(order,g["mean"],yerr=g["std"],marker="o",capsize=3,label=f"K={k}")
    ax.axvspan(4.5,5.5,color="#56B4E9",alpha=.12); ax.annotate("V4b",(5,.50),ha="center",fontsize=8)
    ax.set(xlabel="Selector variant",ylabel="OOF standalone benefit@K (mean/image)")
    ax.grid(axis="y",alpha=.25); ax.legend(frameon=False,ncol=3); save(fig,"main_mlp_ablation_summary")

def plot_oracle_reference():
    """Saved validation-only, non-deployable oracle diagnostic."""
    path = ROOT / "outputs/oracle_alpha1_results/oracle_budget.csv"
    if not path.exists():
        print(f"Missing oracle source artifact: {path}")
        return
    z = pd.read_csv(path).sort_values("requested_budget")
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    ax.plot(z.requested_budget, z.dice, "o-", color="#7A3E9D", label="Standalone-benefit oracle")
    ax.set(xlabel="Patch budget K (patches/image)", ylabel="Pooled Dice", xticks=[0, 5, 10, 25])
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    save(fig, "appendix_oracle_dice_vs_budget", True)

def plot_pipeline_architecture():
    """Vector PDF counterpart of the tracked pipeline SVG for Overleaf."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    labels = [("Fundus RGB", "native resolution", "#dbeafe"), ("Coarse U-Net", "1024 × 1024", "#e0f2fe"),
              ("Candidate grid", "256 × 256; stride 128\ncoarse probability map", "#ecfdf5"),
              ("Patch selector", "random · probability · uncertainty\nV0 · V4b · hybrid → top K", "#fef3c7"),
              ("Patch U-Net", "selected patches", "#fce7f3"), ("Fuse", "α = 0.5", "#ede9fe")]
    fig, ax = plt.subplots(figsize=(10.0, 2.7)); ax.set(xlim=(0, 12), ylim=(0, 3)); ax.axis("off")
    xs = [0.25, 2.2, 4.15, 6.25, 8.55, 10.55]; widths = [1.35, 1.45, 1.65, 1.85, 1.35, 1.0]
    for x, width, (title, detail, color) in zip(xs, widths, labels):
        ax.add_patch(FancyBboxPatch((x, .95), width, 1.1, boxstyle="round,pad=.06,rounding_size=.12", facecolor=color, edgecolor="#506782", linewidth=1.2))
        ax.text(x+width/2, 1.62, title, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x+width/2, 1.28, detail, ha="center", va="center", fontsize=6.8)
    for x, width, next_x in zip(xs[:-1], widths[:-1], xs[1:]):
        ax.add_patch(FancyArrowPatch((x+width, 1.5), (next_x, 1.5), arrowstyle="-|>", mutation_scale=11, color="#506782", linewidth=1.3))
    ax.text(6, .33, "Uniformly average overlapping selected patch probabilities; retain coarse probability outside their union; threshold final probability at 0.5.", ha="center", fontsize=7)
    save(fig, "pipeline_architecture")

def overleaf_bundle():
    """Curate paper-ready PDFs without altering the saved numerical artifacts."""
    bundle = ROOT / "outputs" / "overleaf_figures"
    main, appendix = bundle / "main", bundle / "appendix"
    main.mkdir(parents=True, exist_ok=True); appendix.mkdir(parents=True, exist_ok=True)
    main_files = ["pipeline_architecture", "main_mlp_ablation_summary", "main_cross_dataset_dice", "main_heldout_froc",
                  "main_quality_runtime_tradeoff"]
    appendix_files = ["appendix_oracle_dice_vs_budget", "appendix_fov_background_selection_rates"]
    for stem in main_files:
        shutil.copy2(OUT / f"{stem}.pdf", main / f"{stem}.pdf")
    for stem in appendix_files:
        shutil.copy2(APP / f"{stem}.pdf", appendix / f"{stem}.pdf")
    for stem in ["main_qualitative_segmentation_comparison", "main_qualitative_patch_selection"]:
        source = OUT / "main" / f"{stem}.pdf"
        if source.exists(): shutil.copy2(source, main / f"{stem}.pdf")
        else: print(f"Missing qualitative source artifact: {source}")
    index = """# Overleaf figure index

All files are paper-ready vector PDFs. PNG companions (300 DPI) remain in `outputs/final_figures/` and tracked README copies in `docs/assets/`.

## Main

| Filename | Recommended section | LaTeX | Caption |
|---|---|---|---|
| `pipeline_architecture.pdf` | Methods | `\\includegraphics[width=\\linewidth]{pipeline_architecture}` | Coarse-to-selective-refinement pipeline; the selector ranks coarse-derived candidate patches before patch inference and fusion. |
| `main_mlp_ablation_summary.pdf` | Selector development | `\\includegraphics[width=\\linewidth]{main_mlp_ablation_summary}` | OOF standalone-benefit ranking by selector variant and K; this is development evidence, not downstream segmentation quality. |
| `main_cross_dataset_dice.pdf` | Results | `\\includegraphics[width=\\linewidth]{main_cross_dataset_dice}` | DDR held-out and external IDRiD pooled Dice shown separately, with coarse-only and exhaustive-fusion references. |
| `main_heldout_froc.pdf` | Results | `\\includegraphics[width=0.82\\linewidth]{main_heldout_froc}` | DDR FROC: reference traces are threshold sweeps; selective methods are fixed-threshold operating points. |
| `main_quality_runtime_tradeoff.pdf` | Efficiency | `\\includegraphics[width=0.82\\linewidth]{main_quality_runtime_tradeoff}` | DDR pooled Dice against measured end-to-end latency; colours encode methods and markers encode K. |
| `main_qualitative_segmentation_comparison.pdf` | Qualitative results | `\\includegraphics[width=\\linewidth]{main_qualitative_segmentation_comparison}` | Purposively selected frozen-cache crops. Green/red/blue are one-to-one lesion-matched TP/FP/FN components; display-only dilation does not change predictions or metrics. |
| `main_qualitative_patch_selection.pdf` | Qualitative results | `\\includegraphics[width=\\linewidth]{main_qualitative_patch_selection}` | Actual frozen K=5 patch selections. GT markers are display-dilated; genuine background selections and zero-FOV counts are retained. |

## Appendix

| Filename | Recommended section | LaTeX | Caption |
|---|---|---|---|
| `appendix_oracle_dice_vs_budget.pdf` | Oracle diagnostic | `\\includegraphics[width=0.72\\linewidth]{appendix_oracle_dice_vs_budget}` | Validation-only standalone-benefit oracle performance. It uses ground truth and is non-deployable. |
| `appendix_fov_background_selection_rates.pdf` | Exploratory FOV analysis | `\\includegraphics[width=\\linewidth]{appendix_fov_background_selection_rates}` | Fraction of selected patches with zero diagnostic FOV. This frozen-cache audit is descriptive, not a latency measurement. |
"""
    (bundle / "FIGURE_INDEX.md").write_text(index, encoding="utf-8")

def update_readme_assets():
    """Refresh the small tracked README copies from the regenerated exports."""
    assets = ROOT / "docs" / "assets"
    for source, destination in [(OUT / "pipeline_architecture", "pipeline_architecture"),
                                (OUT / "main_heldout_dice_vs_budget", "ddr_dice_vs_budget"),
                                (OUT / "main_cross_dataset_dice", "cross_dataset_dice"),
                                (OUT / "main_quality_runtime_tradeoff", "ddr_quality_runtime_tradeoff")]:
        for suffix in (".pdf", ".png"):
            shutil.copy2(source.with_suffix(suffix), assets / f"{destination}{suffix}")

def qualitative_inventory():
    """Record which requested qualitative assets can be made without inference."""
    lines=["# Qualitative figure source inventory","","The required frozen prediction-cache records are available for the curated composites. They are reconstructed display-only from saved coarse and per-patch probabilities; no inference, threshold tuning, or selection changes are performed.","","## Candidate examples from saved per-image metrics","", "| Dataset | Intended role | Selected image/method/budget | Available evidence |", "|---|---|---|---|"]
    for dataset, directory in [("DDR","outputs/ddr_test_frozen_v4b_hybrid/intermediate/images"),("IDRiD","outputs/idrid_test_frozen_v4b_hybrid/intermediate/images")]:
        records=[]
        for path in (ROOT/directory).glob("*.json"):
            payload=jload(path.relative_to(ROOT)); records += payload.get("rows",[])
        d=pd.DataFrame(records)
        if len(d):
            d=d[(d.selector.isin(["learned","hybrid"]))&(d.requested_budget==5)]
            for label,row in [("Good Dice",d.loc[d.dice.idxmax()]),("Low Dice / failure",d.loc[d.dice.idxmin()]),("High FP",d.loc[d.false_positives_per_image.idxmax()])]:
                lines.append(f"| {dataset} | {label} | {row.image_id}; {row.selector}; K=5 | Dice={row.dice:.3f}, sensitivity={row.sensitivity:.3f}, lesion sensitivity={row.lesion_sensitivity:.3f}, FP/image={row.false_positives_per_image:.1f} |")
    lines += ["", "The compact paper composites use the records for DDR `20170506085734414`, `007-4850-300`, `007-3873-200`, `20170517104426637`, and IDRiD `IDRiD_63`. Other cases require their corresponding frozen cache records; no missing source artifact blocks the requested exports."]
    (OUT/"qualitative_figure_inventory.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def plot_diagnosis(base):
    comp=csv("outputs/ddr_valid_analysis_uniform_a100/lesion_complementarity.csv")
    sums=comp[["both","coarse_only","refined_only","neither"]].sum()
    fig,ax=plt.subplots(figsize=(5.4,3.8)); ax.bar(sums.index,[*sums],color=["#0072B2","#009E73","#E69F00","#999999"]); ax.set(ylabel="Lesions",xlabel="Detection category"); ax.tick_params(axis="x",rotation=20); save(fig,"appendix_lesion_complementarity",True)

def plot_empty_image_fp(d, base):
    z=d.copy(); z["empty_fp_per_image"] = z.empty_image_false_positives / z.empty_images
    fig,ax=plt.subplots(figsize=(6.5,3.8))
    for m,g in z.groupby("selector"):
        ax.plot(g.requested_budget, g.empty_fp_per_image, "o-", color=PALETTE[m], label=LABEL[m])
    b=base[base.configuration=="uniform_a0"]
    if len(b): ax.axhline(b.empty_image_false_positives.iloc[0]/b.empty_images.iloc[0], color=PALETTE["coarse"],ls="--",label="Coarse-only")
    ax.set(xlabel="Patch budget K (patches/image)",ylabel="FP / lesion-free image",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False,ncol=2); save(fig,"appendix_false_positives_lesion_free_test",True)

def plot_fov_exploration():
    """Post-hoc audit/validation figures; deliberately appendix-only."""
    audit_paths=[ROOT/"outputs/fov_audit/ddr/fov_aggregate.csv",ROOT/"outputs/fov_audit/idrid/fov_aggregate.csv"]
    validation=ROOT/"outputs/exploratory_fov_filtering/ddr_valid/fov_filtering_summary.csv"
    if not all(x.exists() for x in audit_paths) or not validation.exists(): return
    audit=pd.concat([pd.read_csv(x) for x in audit_paths],ignore_index=True)
    methods=["uncertainty","v0","v4b","hybrid"]
    fig,axs=plt.subplots(1,2,figsize=(10,3.6),sharey=True)
    for ax,(dataset,title) in zip(axs,[("ddr","DDR held-out test (n=225)"),("idrid","IDRiD external test (n=27)")]):
        for method in methods:
            z=audit[(audit.dataset==dataset)&(audit.method==method)].sort_values("budget")
            ax.plot(z.budget,100*z.zero_fov_fraction,"o-",color=PALETTE[method],label=LABEL[method])
        ax.set(title=title,xlabel="K",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25)
    axs[0].set_ylabel("Selected patches with 0% FOV (%)"); axs[1].legend(frameon=False); save(fig,"appendix_fov_background_selection_rates",True)
    raw=pd.read_csv(validation); numeric=raw.select_dtypes(include="number").columns.tolist(); key=["method","variant","budget"]
    val=raw.groupby(key,as_index=False)[numeric].mean() # averages random seeds only; deterministic rows unchanged
    val=val[val.method.isin(["v0","v4b","hybrid"])]
    variants=["original","fov_1","fov_10","fov_skip","benefit_gate"]
    fig,axs=plt.subplots(1,2,figsize=(10,3.7))
    for method in ["v0","v4b","hybrid"]:
        for variant in variants:
            z=val[(val.method==method)&(val.variant==variant)].sort_values("budget")
            if len(z): axs[0].plot(z.budget,z.dice,marker="o",ms=3,color=PALETTE[method],ls={"original":"-","fov_1":"--","fov_10":":","fov_skip":"-.","benefit_gate":(0,(3,1,1,1))}[variant],label=f"{method}: {variant}")
            if len(z): axs[1].plot(z.budget,z.mean_actual_patches,marker="o",ms=3,color=PALETTE[method],ls={"original":"-","fov_1":"--","fov_10":":","fov_skip":"-.","benefit_gate":(0,(3,1,1,1))}[variant])
    axs[0].set(xlabel="K",ylabel="Pooled Dice",xticks=[5,10,25]); axs[1].set(xlabel="K",ylabel="Actual cached patches / image",xticks=[5,10,25])
    for ax in axs: ax.grid(axis="y",alpha=.25)
    axs[0].legend(fontsize=5.8,ncol=2,frameon=False); save(fig,"appendix_fov_filtering_vs_original_dice",True)
    original=val[val.variant=="original"].set_index(["method","budget"])["mean_actual_patches"]
    points=[]
    for _,row in val[val.variant.isin(["fov_skip","benefit_gate"])].iterrows():
        points.append({**row,"patch_savings":original.loc[row.method,row.budget]-row.mean_actual_patches})
    points=pd.DataFrame(points)
    fig,ax=plt.subplots(figsize=(6.5,3.7))
    for (method,variant),z in points.groupby(["method","variant"]):
        ax.plot(z.budget,z.patch_savings,marker="o",color=PALETTE[method],ls="-." if variant=="fov_skip" else "--",label=f"{method}: {variant}")
    ax.set(xlabel="K",ylabel="Cached patches avoided / image",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False,ncol=2); save(fig,"appendix_fov_filtering_patch_savings",True)
    fig,ax=plt.subplots(figsize=(6.0,4.0))
    for (method,variant),z in val.groupby(["method","variant"]):
        ax.scatter(z.mean_actual_patches,z.dice,s=38,color=PALETTE[method],marker={"original":"o","fov_1":"s","fov_10":"^","fov_skip":"D","benefit_gate":"P"}[variant],label=f"{method}: {variant}")
    ax.set(xlabel="Actual cached patches / image",ylabel="Pooled Dice"); ax.grid(alpha=.25); ax.legend(fontsize=5.8,ncol=2,frameon=False); save(fig,"appendix_fov_dice_vs_actual_patches",True)

def tables(d, base, idrid=None, idrid_base=None):
    TAB.mkdir(parents=True,exist_ok=True)
    main=d[d.selector.isin(["random","probability","uncertainty","v0","v4b","hybrid"])][["selector","requested_budget","dice","precision","sensitivity","lesion_sensitivity","false_positives_per_image"]].copy()
    main["selector"]=main.selector.map(LABEL); main=main.rename(columns={"selector":"Method","requested_budget":"K","dice":"Dice (pooled)","precision":"Precision (pooled)","sensitivity":"Recall (pooled)","lesion_sensitivity":"Lesion sensitivity","false_positives_per_image":"FP/image"})
    runtime=runtime_rows()
    ablation=csv("outputs/selector/expanded_variant_analysis/variant_seed_aggregate.csv")
    ranking=csv("outputs/selector/combined_shift_v0_v4/ranking_summary_corrected.csv")
    settings=pd.DataFrame([["Dataset split","DDR: 383 train / 149 validation / 225 held-out test"],["Patches","256×256 native; stride 128"],["Budgets","K=5, 10, 25"],["Fusion / threshold","uniform, α=0.5 / 0.5"],["Primary hybrid","V4b seed 43 + uncertainty, weight 0.75"]],columns=["Setting","Frozen value"])
    pairs=pd.DataFrame({"Comparison":["No saved paired-bootstrap intervals were found in raw output artifacts"],"Status":["Not generated; do not infer confidence intervals from pooled summaries"]})
    all_tables={"frozen_settings":settings,"main_heldout_results":main,"runtime_speedups":runtime,"mlp_feature_ablations":ablation,"ranking_generalization":ranking,"paired_statistical_comparisons":pairs,"quality_runtime_tradeoffs":runtime}
    if idrid is not None:
        external=idrid[idrid.selector.isin(["probability","uncertainty","v0","v4b","hybrid"])][["selector","requested_budget","dice","precision","sensitivity","lesion_sensitivity","false_positives_per_image"]].copy()
        external["selector"]=external.selector.map(LABEL); external=external.rename(columns={"selector":"Method","requested_budget":"K","dice":"Dice (pooled)","precision":"Precision (pooled)","sensitivity":"Recall (pooled)","lesion_sensitivity":"Lesion sensitivity","false_positives_per_image":"FP/image"})
        bases=[]
        for name, b in [("DDR",base),("IDRiD external",idrid_base)]:
            for config, method in [("uniform_a0","Coarse-only"),("uniform_a0.5","Exhaustive fusion")]:
                z=b[b.configuration==config].iloc[0]
                bases.append({"Dataset":name,"Method":method,"Dice":z.dice,"Lesion sensitivity":z.lesion_sensitivity,"FP/image":z.false_positives_per_image})
        all_tables["idrid_external_results"]=external
        all_tables["cross_dataset_baselines"]=pd.DataFrame(bases)
    audit_paths=[ROOT/"outputs/fov_audit/ddr/fov_aggregate.csv",ROOT/"outputs/fov_audit/idrid/fov_aggregate.csv"]
    if all(x.exists() for x in audit_paths):
        all_tables["exploratory_fov_selection_audit"]=pd.concat([pd.read_csv(x) for x in audit_paths],ignore_index=True)
    validation=ROOT/"outputs/exploratory_fov_filtering/ddr_valid"
    if (validation/"fov_filtering_summary.csv").exists():
        all_tables["exploratory_fov_filtering_ddr_valid"]=pd.read_csv(validation/"fov_filtering_summary.csv")
        all_tables["exploratory_fov_filtering_paired_changes"]=pd.read_csv(validation/"fov_filtering_paired_changes.csv")
    for name, frame in all_tables.items():
        frame = frame.round(4)
        cols = list(frame.columns)
        def cell(v): return "" if pd.isna(v) else str(v)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]
        (TAB/f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (TAB/f"{name}.tex").write_text(frame.to_latex(index=False,escape=True),encoding="utf-8")

def manifest():
    text="""# Figure manifest

Quantitative figures are regenerated by `python scripts/generate_final_figures.py` from saved CSV/JSON artifacts. The compact qualitative composites in `main/` are regenerated separately by `python scripts/generate_paper_qualitative_composites.py` from frozen caches. PDF files are vector; PNG files are 300 DPI.

## Main report (recommended)

| File stem | Source data | Suggested caption and limitation |
|---|---|---|
| `main_heldout_dice_vs_budget` | frozen selector CSVs and corrected baseline JSON | Held-out pooled Dice by budget. Random is seed-averaged; pooled metrics have no image-level error bars. |
| `main_idrid_dice_vs_budget` | frozen IDRiD selector CSVs and baseline JSON | External pooled Dice, separately displayed from DDR. |
| `main_idrid_fp_vs_budget` / `main_idrid_froc` | frozen IDRiD selector CSVs and baseline FROC CSV | External FP burden and FROC; curves are baselines and selector markers are fixed-threshold points. |
| `main_cross_dataset_dice` / `main_cross_dataset_lesion_sensitivity` | DDR and IDRiD frozen summaries | Side-by-side, never pooled across datasets. |
| `main_mlp_ablation_summary` | OOF variant seed aggregates and corrected ranking CSV | V4b has the strongest expanded-feature OOF standalone-benefit ranking at small budgets; this is not downstream quality. |
| `main_heldout_lesion_sensitivity_vs_budget` | same | Held-out lesion sensitivity by budget. Fixed threshold 0.5 only. |
| `main_heldout_fp_vs_budget` | same | False-positive burden per image. This is an image average, unlike pooled Dice. |
| `main_heldout_froc` | corrected baseline FROC CSV and frozen selector CSVs | Baselines are curves; selective methods are fixed-threshold operating points, not curves. |
| `main_runtime_vs_budget` | uncached frozen runtime CSV | End-to-end measured runtime; hardware/run conditions are those stored in the benchmark output. |
| `main_quality_runtime_tradeoff` | runtime CSV plus frozen selector CSVs | Quality--runtime relationship; V4b/hybrid overhead is included where timing is available. |
| `main/main_qualitative_segmentation_comparison` | five frozen cached prediction records; no new inference | Purposefully selected DDR and external-IDRiD crops illustrating TP preservation, a high-FP failure, and refinement degradation. Colours show lesion-matched TP (green), FP (red), and FN (blue); 7x7 dilation is display-only. These cases are illustrative, not aggregate estimates. |
| `main/main_qualitative_patch_selection` | four frozen selector rankings reconstructed at K=5 | Actual frozen K=5 rectangles for two purposively selected DDR images. Zero-FOV counts use a diagnostic RGB FOV mask; genuine background selections are retained and not relocated. |

## Appendix/supporting figures

The appendix contains the candidate-count latency, OOF feature ablation, OOF-to-DDR ranking gap, hybrid-weight ablation, lesion complementarity, lesion-free test-image FP figures, and the explicitly exploratory FOV figures: `appendix_fov_background_selection_rates`, `appendix_fov_filtering_vs_original_dice`, `appendix_fov_filtering_patch_savings`, and `appendix_fov_dice_vs_actual_patches`. The FOV audit uses frozen DDR test and external IDRiD caches; the filtering ablation uses DDR validation only. Neither is part of the frozen final test evaluation, and cached patch counts are not latency measurements. `main_mlp_ablation_summary` is ranking evidence, not downstream quality. Qualitative panels are generated separately by `scripts/generate_qualitative_figures.py` after downloading only the listed frozen cache records; it verifies reconstruction against saved per-image metrics. Paired-bootstrap figures are omitted because saved paired bootstrap arrays are unavailable.

## Qualitative panels

`main/` contains the compact paper composites: `main_qualitative_segmentation_comparison` and `main_qualitative_patch_selection`. `qualitative/` contains the full-method detection comparisons, matched zooms, and additional K=5 selection-boundary maps for the appendix. Green/red/blue denote one-to-one lesion-matched TP, unmatched predicted FP, and unmatched ground-truth FN components. The displayed 7x7 lesion dilation is visualization-only. All qualitative cases are purposively selected to illustrate observed behaviours; they are not aggregate evidence or representative performance estimates.
"""
    (OUT/"figure_manifest.md").write_text(text,encoding="utf-8")

def main():
    style(); d=test_rows(); base=baseline_rows(); idrid=test_rows("idrid"); idrid_base=baseline_rows("idrid")
    plot_budget_metrics(d,base); plot_froc(d,base); plot_external_quantitative(idrid,idrid_base); plot_cross_dataset(d,base,idrid,idrid_base)
    plot_runtime(d,base); plot_ablations(); plot_mlp_development_summary(); plot_oracle_reference(); plot_pipeline_architecture(); plot_diagnosis(base); plot_empty_image_fp(d,base); plot_fov_exploration(); qualitative_inventory(); tables(d,base,idrid,idrid_base); manifest(); update_readme_assets(); overleaf_bundle()
    print(f"Wrote figures to {OUT} and tables to {TAB}")
if __name__ == "__main__": main()
