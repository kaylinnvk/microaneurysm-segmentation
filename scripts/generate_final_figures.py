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
def save(fig, name, appendix=False, apply_tight_layout=True, svg=False):
    dest = APP if appendix else OUT
    dest.mkdir(parents=True, exist_ok=True)
    if apply_tight_layout:
        fig.tight_layout()
    fig.savefig(dest / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(dest / f"{name}.png", dpi=300, bbox_inches="tight")
    if svg:
        fig.savefig(dest / f"{name}.svg", bbox_inches="tight")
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
    fig,ax=plt.subplots(figsize=(6.5,3.55)); froc=csv("outputs/idrid_test_frozen_baselines/froc.csv")
    for config,key in [("uniform_a0","coarse"),("uniform_a0.5","exhaustive")]:
        z=froc[froc.configuration==config].sort_values("false_positives_per_image")
        ax.plot(z.false_positives_per_image,100*z.lesion_sensitivity,lw=1.8,color=PALETTE[key],label=LABEL[key])
    markers={5:"o",10:"s",25:"^"}
    for m in ["random",*methods]:
        z=idrid[idrid.selector==m]
        for _,row in z.iterrows(): ax.scatter(row.false_positives_per_image,100*row.lesion_sensitivity,s=34,color=PALETTE[m],marker=markers[row.requested_budget],edgecolor="white",linewidth=.35)
    method_handles=[plt.Line2D([],[],marker="o",linestyle="",color=PALETTE[m],label=LABEL[m]) for m in ["random",*methods]]
    budget_handles=[plt.Line2D([],[],marker=v,linestyle="",color="#444",label=f"K={k}") for k,v in markers.items()]
    baseline_handles=[plt.Line2D([],[],color=PALETTE["coarse"],lw=1.8,label="Coarse-only sweep"),plt.Line2D([],[],color=PALETTE["exhaustive"],lw=1.8,label="Exhaustive-fusion sweep")]
    ax.set(xlabel="False positives / image",ylabel="Lesion sensitivity (%)"); ax.grid(alpha=.22)
    fig.legend(handles=method_handles+budget_handles+baseline_handles,frameon=False,ncol=4,fontsize=6.5,loc="lower center",bbox_to_anchor=(.5,.01))
    fig.subplots_adjust(bottom=.28,left=.12,right=.98,top=.98); save(fig,"main_idrid_froc",apply_tight_layout=False)

def plot_cross_dataset(ddr, ddr_base, idrid, idrid_base):
    # Both panels use the complete frozen selector set.  Do not substitute a
    # validation result here: these are the independent DDR test and IDRiD
    # external-test summaries, respectively.
    methods=["random","probability","uncertainty","v0","v4b","hybrid"]
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
    for ax, data, base, title in zip(axs,[ddr,idrid],[ddr_base,idrid_base],["DDR held-out test (n=225)","IDRiD external test (n=27)"]):
        for m in methods:
            z=data[data.selector==m].sort_values("requested_budget")
            ax.plot(z.requested_budget,z.dice,"o-",color=PALETTE[m],label=LABEL[m])
        for config,key,ls in [("uniform_a0","coarse","--"),("uniform_a0.5","exhaustive",":")]:
            z=base[base.configuration==config]
            ax.axhline(z.dice.iloc[0],color=PALETTE[key],ls=ls,label=LABEL[key])
        ax.set(title=title,xlabel="Patch budget K",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25)
    axs[0].set_ylabel("Pooled Dice")
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=4,
               loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.subplots_adjust(bottom=.28, wspace=.12)
    save(fig,"main_cross_dataset_dice",apply_tight_layout=False)
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),sharey=True)
    for ax, data, base, title in zip(axs,[ddr,idrid],[ddr_base,idrid_base],["DDR held-out test (n=225)","IDRiD external test (n=27)"]):
        for m in methods:
            z=data[data.selector==m].sort_values("requested_budget")
            ax.plot(z.requested_budget,z.lesion_sensitivity,"o-",color=PALETTE[m],label=LABEL[m])
        for config,key,ls in [("uniform_a0","coarse","--"),("uniform_a0.5","exhaustive",":")]:
            z=base[base.configuration==config]
            ax.axhline(z.lesion_sensitivity.iloc[0],color=PALETTE[key],ls=ls,label=LABEL[key])
        ax.set(title=title,xlabel="Patch budget K",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25)
    axs[0].set_ylabel("Lesion sensitivity")
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=4,
               loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.subplots_adjust(bottom=.28, wspace=.12)
    save(fig,"main_cross_dataset_lesion_sensitivity",apply_tight_layout=False)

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
        ax.grid(axis="y", alpha=.25)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, ncol=4, frameon=False, fontsize=7,
                   loc="lower center", bbox_to_anchor=(.5, .01))
        fig.subplots_adjust(bottom=.25, left=.12, right=.98, top=.98)
        save(fig, name, apply_tight_layout=False)

def plot_froc(d, base):
    """Threshold-sweep FROC curves plus fixed-threshold selector points."""
    fig, ax = plt.subplots(figsize=(6.2, 3.1))
    froc = csv("outputs/ddr_test_frozen_baselines_corrected/froc.csv")
    # Raw FROC contains configuration/threshold rows; label only requested curves.
    for config, label, color in [("uniform_a0", "Coarse-only", PALETTE["coarse"]), ("uniform_a0.5", "Exhaustive fusion", PALETTE["exhaustive"])]:
        z = froc[froc.configuration == config].sort_values("false_positives_per_image")
        if len(z): ax.plot(z.false_positives_per_image, 100*z.lesion_sensitivity, color=color, lw=1.8, label=label)
    markers={5:"o",10:"s",25:"^"}
    for m in ["random", "probability", "uncertainty", "v0", "v4b", "hybrid"]:
        z = d[d.selector == m]
        for _, row in z.iterrows():
            ax.scatter(row.false_positives_per_image, 100*row.lesion_sensitivity, s=38,
                       color=PALETTE[m], marker=markers[row.requested_budget],
                       edgecolor="white", linewidth=.4, zorder=3)
    # Limits are derived from the saved selector cluster: FP/image spans
    # 9.64--11.57 and sensitivity spans 45.66--48.97%; padding keeps the
    # nearest baseline-sweep portions visible without expanding to the full FROC.
    ax.set(xlabel="False positives / image", ylabel="Lesion sensitivity (%)",
           xlim=(9.4,12.0), ylim=(44.5,50.5), xticks=[9.5,10,11,12], yticks=[45,47,49])
    ax.grid(alpha=.22)
    method_handles=[plt.Line2D([],[],marker="o",linestyle="",color=PALETTE[m],label=LABEL[m])
                    for m in ["random","probability","uncertainty","v0","v4b","hybrid"]]
    budget_handles=[plt.Line2D([],[],marker=marker,linestyle="",color="#444444",label=f"K={k}")
                    for k,marker in markers.items()]
    baseline_handles=[plt.Line2D([],[],color=PALETTE["coarse"],lw=1.8,label="Coarse-only sweep"),
                      plt.Line2D([],[],color=PALETTE["exhaustive"],lw=1.8,label="Exhaustive-fusion sweep")]
    fig.legend(handles=method_handles+budget_handles+baseline_handles,ncol=4,frameon=False,fontsize=6.4,
               loc="lower center",bbox_to_anchor=(.5,.01))
    fig.subplots_adjust(bottom=.34,left=.12,right=.98,top=.98)
    save(fig,"main_heldout_froc",apply_tight_layout=False)
    # Full companion: same raw observations, no zoom, for the appendix.
    fig, full = plt.subplots(figsize=(6.4,3.6))
    for config,label,color in [("uniform_a0","Coarse-only sweep",PALETTE["coarse"]),("uniform_a0.5","Exhaustive-fusion sweep",PALETTE["exhaustive"])]:
        z=froc[froc.configuration==config].sort_values("false_positives_per_image")
        full.plot(z.false_positives_per_image,100*z.lesion_sensitivity,color=color,lw=1.8,label=label)
    for m in ["random","probability","uncertainty","v0","v4b","hybrid"]:
        z=d[d.selector==m]
        for _,row in z.iterrows(): full.scatter(row.false_positives_per_image,100*row.lesion_sensitivity,s=34,color=PALETTE[m],marker=markers[row.requested_budget],edgecolor="white",linewidth=.4)
    full.set(xlabel="False positives / image",ylabel="Lesion sensitivity (%)",ylim=(20,72)); full.grid(alpha=.22)
    fig.legend(handles=method_handles+budget_handles+baseline_handles,ncol=3,frameon=False,fontsize=7,loc="lower center",bbox_to_anchor=(.5,-.05))
    fig.subplots_adjust(bottom=.27,left=.12,right=.98,top=.98)
    save(fig,"appendix_heldout_froc_full",True,apply_tight_layout=False)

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
        z = z.sort_values("requested_budget")
        ax.plot(z.requested_budget, z.mean_seconds, "o-", color=PALETTE[m], label=LABEL[m])
    ax.set(yscale="log", ylabel="End-to-end latency (s/image)",
           xlabel="Patch budget K (patches/image)", xticks=[0, 5, 10, 25])
    ax.grid(axis="y", alpha=.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, fontsize=7,
               loc="lower center", bbox_to_anchor=(.5, .01))
    fig.subplots_adjust(bottom=.31, left=.12, right=.98, top=.98)
    save(fig, "main_runtime_vs_budget", apply_tight_layout=False)
    # Join only on the explicit frozen benchmark metadata, never on a prefix.
    quality = d[["selector", "requested_budget", "dice"]]
    points = r.merge(quality, on=["selector", "requested_budget"], how="inner", validate="one_to_one")
    if len(points) != 18:
        raise ValueError(f"Expected 18 selective quality/runtime points, got {len(points)}")
    fig, ax=plt.subplots(figsize=(6.65,3.75))
    markers={5:"o",10:"s",25:"^"}
    for m, z in points.groupby("selector", sort=False):
        for _, row in z.iterrows():
            ax.scatter(row.mean_seconds,row.dice,color=PALETTE[m],marker=markers[row.requested_budget],s=42,edgecolor="white",linewidth=.4,zorder=3)
    # Baseline quality is measured in the corrected saved reference summaries.
    references=[("uniform_a0", "coarse", "Coarse-only"), ("uniform_a0.5", "exhaustive", "Exhaustive fusion")]
    for config, key, label in references:
        timing=r[(r.selector==key)&(r.requested_budget==0)].iloc[0]
        q=base[base.configuration==config].iloc[0]
        ax.scatter(timing.mean_seconds,q.dice,color=PALETTE[key],marker="D",s=52,edgecolor="white",linewidth=.4,label=label,zorder=4)
    references_frame=pd.DataFrame([{"selector":key,"requested_budget":0,"mean_seconds":r[(r.selector==key)&(r.requested_budget==0)].iloc[0].mean_seconds,"dice":base[base.configuration==config].iloc[0].dice}
                                   for config,key,_ in references])
    all_points=pd.concat([points[["selector","requested_budget","mean_seconds","dice"]],references_frame],ignore_index=True)
    # Pareto efficient: no saved point is at least as accurate and no slower,
    # with one strict improvement.  The ring changes only presentation.
    efficient=[]
    for i,row in all_points.iterrows():
        dominates=((all_points.mean_seconds<=row.mean_seconds)&(all_points.dice>=row.dice)&((all_points.mean_seconds<row.mean_seconds)|(all_points.dice>row.dice))).any()
        efficient.append(not dominates)
    pareto=all_points[np.asarray(efficient)]
    ax.scatter(pareto.mean_seconds,pareto.dice,s=82,facecolors="none",edgecolors="#111111",linewidths=.8,zorder=5,label="Pareto-efficient")
    method_labels={**LABEL, "hybrid":"Hybrid"}
    method_handles=[plt.Line2D([],[],marker="o",linestyle="",color=PALETTE[m],label=method_labels[m]) for m in ["random","probability","uncertainty","v0","v4b","hybrid"]]
    budget_handles=[plt.Line2D([],[],marker=marker,linestyle="",color="#444444",label=f"K={k}") for k,marker in markers.items()]
    pareto_handle=plt.Line2D([],[],marker="o",markerfacecolor="none",markeredgecolor="#111111",linestyle="",label="Pareto-efficient")
    fig.legend(handles=method_handles,ncol=3,frameon=False,fontsize=6.8,loc="lower center",bbox_to_anchor=(.31,-.02))
    fig.legend(handles=budget_handles+[plt.Line2D([],[],marker="D",color=PALETTE["coarse"],linestyle="",label="Coarse-only"),plt.Line2D([],[],marker="D",color=PALETTE["exhaustive"],linestyle="",label="Exhaustive fusion"),pareto_handle],ncol=3,frameon=False,fontsize=6.8,loc="lower center",bbox_to_anchor=(.77,-.02))
    ax.set(xscale="log",xlabel="End-to-end latency (s / image; log scale)",ylabel="Pooled Dice"); ax.grid(alpha=.22)
    fig.subplots_adjust(bottom=.24,top=.97,left=.12,right=.98)
    save(fig,"main_quality_runtime_tradeoff",apply_tight_layout=False)
    # Separate appendix zoom: same measured points, no alteration or jitter.
    fig, zoom=plt.subplots(figsize=(5.3,3.0))
    fast=all_points[all_points.mean_seconds<=.16]
    for _,row in fast.iterrows():
        marker="D" if row.requested_budget==0 else markers[row.requested_budget]
        zoom.scatter(row.mean_seconds,row.dice,s=34,color=PALETTE[row.selector],marker=marker,edgecolor="white",linewidth=.35)
    zoom.set(xscale="log",xlim=(.055,.16),ylim=(.26,.292),xlabel="Latency (s / image; log scale)",ylabel="Pooled Dice")
    zoom.grid(alpha=.2); zoom.tick_params(labelsize=7)
    fig.legend(handles=method_handles+budget_handles,ncol=3,frameon=False,fontsize=6.8,loc="lower center",bbox_to_anchor=(.5,-.05))
    fig.subplots_adjust(bottom=.31,left=.14,right=.98,top=.98)
    save(fig,"appendix_quality_runtime_fast_zoom",True,apply_tight_layout=False)
    # Candidate scaling (only methods with retained timing rows).
    z=r[r.selector.isin(["uncertainty","v0","v4b","hybrid"])].copy()
    fig,ax=plt.subplots(figsize=(6.2,3.8))
    for m,g in z.groupby("selector"):
        ax.plot(g.mean_selected_patches,g.mean_seconds,"o-",label=LABEL[m],color=PALETTE[m])
    ax.set(xlabel="Selected candidate patches / image",ylabel="End-to-end latency (s/image)",yscale="log")
    ax.grid(alpha=.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=4, fontsize=7,
               loc="lower center", bbox_to_anchor=(.5, .01))
    fig.subplots_adjust(bottom=.27, left=.13, right=.98, top=.98)
    save(fig,"appendix_candidate_count_latency",True,apply_tight_layout=False)

def plot_ablations():
    seed=csv("outputs/selector/expanded_variant_analysis/variant_seed_aggregate.csv")
    fig,ax=plt.subplots(figsize=(6.4,3.8))
    for k, z in seed[seed.metric=="mean_benefit"].groupby("k"):
        z=z.set_index("variant").reindex(["v4a","v4b","v4c"])
        ax.errorbar(z.index, z["mean"], yerr=z["std"], marker="o", capsize=3,label=f"K={k}")
    ax.set(xlabel="Feature variant",ylabel="OOF benefit@K (mean across images)"); ax.grid(axis="y",alpha=.25); ax.legend(frameon=False); save(fig,"appendix_oof_topk_feature_ablation",True)
    rank=csv("outputs/selector/combined_shift_v0_v4/ranking_summary_corrected.csv")
    z=rank[rank.selector.isin(["v0","v4b","v4c","uncertainty","probability"])].copy()
    fig,axs=plt.subplots(1,3,figsize=(8.2,2.65),sharey=True)
    order=["probability","uncertainty","v0","v4b","v4c"]; display=["Prob.","Uncert.","V0","V4b","V4c"]; x=np.arange(len(order)); width=.34
    for ax,k in zip(axs,[5,10,25]):
        for offset,(scope,label,color) in zip([-.18,.18],[("oof_selector_validation","OOF (n=76)","#0072B2"),("frozen_ddr_validation","DDR validation (n=149)","#D55E00")]):
            g=z[z.scope==scope].set_index("selector").reindex(order)
            ax.bar(x+offset,g[f"benefit_at_{k}"],width,color=color,label=label)
        ax.set(title=f"K={k}",xticks=x,xticklabels=display); ax.tick_params(axis="x",labelsize=6.8); ax.grid(axis="y",alpha=.2)
    axs[0].set_ylabel("Standalone benefit / image")
    fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,ncol=2,fontsize=7,loc="lower center",bbox_to_anchor=(.5,-.04))
    fig.subplots_adjust(bottom=.28,wspace=.12,left=.08,right=.99,top=.88); save(fig,"appendix_oof_vs_ddr_ranking_gap",True,apply_tight_layout=False)
    h=csv("outputs/ddr_valid_v4b_uncertainty_hybrid/hybrid_selector_comparison.csv")
    h["mlp_weight"] = h.selector.str.extract(r"hybrid_w([0-9.]+)")[0].astype(float)
    fig,axs=plt.subplots(1,3,figsize=(8.4,2.8),sharex=True)
    for ax,col,lab in zip(axs,["dice","lesion_sensitivity","false_positives_per_image"],["Dice","Lesion sensitivity","FP/image"]):
        for k,g in h.groupby("requested_budget"): ax.plot(g.mlp_weight,g[col],"o-",label=f"K={k}")
        ax.axvline(.75,color="#333333",ls="--",lw=.9)
        ax.set(xlabel="MLP weight",ylabel=lab); ax.grid(alpha=.25)
    fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,ncol=3,fontsize=7,loc="lower center",bbox_to_anchor=(.5,-.05))
    fig.text(.5,.02,"Dashed line: frozen selected MLP weight 0.75",ha="center",fontsize=6.7)
    fig.subplots_adjust(bottom=.29,wspace=.32,left=.08,right=.99,top=.96); save(fig,"appendix_hybrid_weight_ablation",True,apply_tight_layout=False)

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
    # V0 is a single recovered OOF aggregate; V1--V4c are means across three
    # saved training seeds.  Thus only the latter have seed-SD error bars.
    fig,ax=plt.subplots(figsize=(7.2,3.85))
    width=.24; offsets={5:-width,10:0,25:width}
    colours={5:"#0072B2",10:"#E69F00",25:"#009E73"}
    x=np.arange(len(order))
    for k in [5,10,25]:
        g=d[d.k==k].set_index("variant").reindex(order)
        values=g["mean"].to_numpy(float)
        bars=ax.bar(x+offsets[k],values,width=width,color=colours[k],alpha=.9,
                    label=f"K={k}",zorder=2)
        # No fabricated uncertainty for V0: draw its recovered aggregate as a
        # hollow dot, while retaining SD error bars for the three-seed variants.
        finite=np.isfinite(g["std"].to_numpy(float)) & (g["std"].to_numpy(float)>0)
        ax.errorbar((x+offsets[k])[finite],values[finite],
                    yerr=g["std"].to_numpy(float)[finite],fmt="none",ecolor="#222222",
                    elinewidth=.8,capsize=2,zorder=3)
        ax.scatter(x[0]+offsets[k],values[0],s=20,facecolors="white",
                   edgecolors="#222222",zorder=4)
    ax.axvspan(4.5,5.5,color="#56B4E9",alpha=.12,zorder=0)
    ax.set(xlabel="Selector variant",ylabel="OOF standalone benefit@K (mean / image)",
           xticks=x,xticklabels=[v.upper() for v in order])
    ax.grid(axis="y",alpha=.25,zorder=0); ax.legend(frameon=False,ncol=3,loc="upper right")
    save(fig,"main_mlp_ablation_summary")

def plot_oracle_reference():
    """Compatible DDR-validation oracle diagnostic (uniform overlap, alpha=.5)."""
    target = jload("outputs/mlp_target_results/summary.json")
    standalone = pd.DataFrame(target["rows"])
    standalone = standalone[(standalone.selector == "original-benefit-oracle") &
                            (standalone.configuration == "uniform_a0.5")].copy()
    dice_gain = csv("outputs/oracle_results/dice_gain_oracle_budget.csv")
    coverage = csv("outputs/oracle_results/oracle_budget.csv")
    uncertainty = csv("outputs/ddr_valid_v4b_uncertainty_hybrid/hybrid_selector_comparison.csv")
    uncertainty = uncertainty[uncertainty.selector == "hybrid_w0"].copy()
    baseline = csv("outputs/ddr_valid_analysis_fusion_cpu_20261204/threshold_sweep.csv")
    baseline = baseline[baseline.threshold == .5]
    required = [standalone, dice_gain, coverage, uncertainty]
    if any(x.empty for x in required):
        raise ValueError("Missing saved DDR-validation oracle or uncertainty rows")
    # The two old-format oracle CSVs are documented by their paired summary as
    # uniform-overlap alpha=.5.  Reject a schema change rather than silently
    # mixing it with the alpha=1 recovery artifact.
    if "fusion_alpha" in dice_gain and not np.allclose(dice_gain.fusion_alpha, .5):
        raise ValueError("Greedy Dice oracle is not alpha=.5")
    if not np.allclose(standalone.fusion_alpha, .5) or not np.allclose(uncertainty.fusion_alpha, .5):
        raise ValueError("Oracle comparison requires alpha=.5 throughout")
    fig, ax = plt.subplots(figsize=(7.0, 4.15))
    curves=[(standalone,"Standalone-benefit oracle","#7A3E9D","-"),
            (dice_gain,"Greedy fused-Dice oracle","#D55E00","-"),
            (coverage,"Greedy positive-coverage oracle","#009E73","--"),
            (uncertainty,"Uncertainty","#E69F00","-")]
    for frame,label,color,ls in curves:
        budget_col="requested_budget" if "requested_budget" in frame else "budget"
        z=frame.sort_values(budget_col)
        ax.plot(z[budget_col],z.dice,marker="o",lw=1.8,ms=4,color=color,ls=ls,label=label)
    for config,key,ls in [("uniform_a0","coarse","--"),("uniform_a0.5","exhaustive",":")]:
        z=baseline[baseline.configuration==config]
        if len(z): ax.axhline(z.dice.iloc[0],color=PALETTE[key],ls=ls,lw=1.5,label=LABEL[key])
    ax.set(xlabel="Patch budget K (patches / image)",ylabel="Pooled Dice",xticks=[0,5,10,25],xlim=(-.8,26))
    ax.grid(axis="y",alpha=.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, fontsize=7,
               loc="lower center", bbox_to_anchor=(.5,.01))
    ax.text(.01,.97,"DDR validation (n=149), uniform overlap, fusion α=0.5, threshold=0.5\nAll oracle curves use ground truth and are non-deployable.",
            transform=ax.transAxes,fontsize=7,va="top",bbox={"facecolor":"white","edgecolor":"none","alpha":.9})
    fig.subplots_adjust(bottom=.28, top=.96)
    save(fig,"main_oracle_refinement",apply_tight_layout=False)
    # Preserve the existing appendix filename as an alias for paper sources
    # that already reference it.
    APP.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        shutil.copy2(OUT / f"main_oracle_refinement{suffix}", APP / f"appendix_oracle_dice_vs_budget{suffix}")

def plot_mlp_selector_architecture_legacy():
    """Compact, code-checked selector diagram; supervision is training-only."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set(xlim=(0, 12), ylim=(0, 5.2)); ax.axis("off")
    def box(x, y, w, h, title, detail, color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.05,rounding_size=.09",
                                    facecolor=color,edgecolor="#4b6178",linewidth=1))
        ax.text(x+w/2,y+h*.64,title,ha="center",va="center",fontsize=6.6,fontweight="bold")
        ax.text(x+w/2,y+h*.30,detail,ha="center",va="center",fontsize=5.7)
    def arrow(a,b,style="-|>",ls="-"):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=10,color="#4b6178",linewidth=1.05,linestyle=ls))
    box(.25,3.35,1.65,1.05,"Coarse\nprobability map","coarse U-Net output", "#dbeafe")
    box(2.45,3.35,1.95,1.05,"Candidate-patch\nfeatures","coarse-map statistics\nper 256×256 candidate", "#ecfdf5")
    box(5.0,3.2,2.35,1.35,"Benefit MLP","V0: 7 → 32 → 16 → 1\nV4b: 22 → 32 → 16 → 1", "#fef3c7")
    box(7.95,3.35,1.65,1.05,"Predicted\nbenefit","one score / candidate", "#fce7f3")
    box(10.15,3.35,1.55,1.05,"Top-K\nranking","select K patches", "#ede9fe")
    for a,b in [((1.9,3.88),(2.45,3.88)),((4.4,3.88),(5.0,3.88)),((7.35,3.88),(7.95,3.88)),((9.6,3.88),(10.15,3.88))]: arrow(a,b)
    ax.text(6,4.95,"Inference (coarse-derived features only)",ha="center",fontsize=8,fontweight="bold",color="#26384b")
    box(2.45,.6,2.1,1.05,"Saved training target","standalone lesion-level\nbenefit from GT + patch output", "#fde2e2")
    ax.text(6.15,1.13,"supervise benefit regression",ha="center",va="center",fontsize=6.5,color="#8b3030")
    arrow((4.55,1.13),(5.95,2.95),ls="--")
    ax.text(6,.13,"Training only: ground truth and individual Patch U-Net predictions construct targets; they are not MLP inputs at inference.",ha="center",fontsize=6.8)
    save(fig,"mlp_selector_architecture")

def plot_mlp_selector_architecture():
    """Code-checked fully connected BenefitMLP, not a pipeline schematic."""
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(7.0, 3.35))
    ax.set(xlim=(0,12), ylim=(0,6.0)); ax.axis("off")
    xs=[1.0,3.35,6.05,10.8]
    ys=[1.55,2.55,3.55,4.55]
    colors={"input":"#dbeafe", "hidden":"#fef3c7", "output":"#fce7f3"}
    def nodes(x, kind, scalar=False):
        shown=[3.05] if scalar else [ys[0],ys[1],ys[3]]
        for y in shown:
            ax.add_patch(Circle((x,y),.17,facecolor=colors[kind],edgecolor="#4b6178",lw=.9,zorder=3))
        if not scalar: ax.text(x,3.05,"...",ha="center",va="center",fontsize=9,color="#4b6178")
        return shown
    input_y=nodes(xs[0],"input"); h1_y=nodes(xs[1],"hidden"); h2_y=nodes(xs[2],"hidden"); out_y=nodes(xs[3],"output",True)
    # Representative dense connections; ellipses denote omitted neurons.
    for xa,ya,xb,yb in [(xs[0],input_y,xs[1],h1_y),(xs[1],h1_y,xs[2],h2_y),(xs[2],h2_y,xs[3],out_y)]:
        for a in ya:
            for b in yb:
                ax.plot([xa+.18,xb-.18],[a,b],color="#7690a8",lw=.55,alpha=.65,zorder=1)
    ax.text(4.7,3.33,"ReLU",ha="center",fontsize=7.5,fontweight="bold")
    ax.text(8.42,3.33,"ReLU",ha="center",fontsize=7.5,fontweight="bold")
    ax.text(xs[0],5.22,"Standardized\ninput features",ha="center",fontsize=7.5,fontweight="bold")
    ax.text(xs[0],.65,"V0: 7 features\nV4b: 22 features",ha="center",fontsize=6.7)
    ax.text(xs[1],5.22,"Linear(32)",ha="center",fontsize=7.5,fontweight="bold")
    ax.text(xs[1],.82,"32 units",ha="center",fontsize=6.7)
    ax.text(xs[2],5.22,"Linear(16)",ha="center",fontsize=7.5,fontweight="bold")
    ax.text(xs[2],.82,"16 units",ha="center",fontsize=6.7)
    ax.text(xs[3],5.22,"Linear(1)",ha="center",fontsize=7.5,fontweight="bold")
    ax.text(xs[3],.65,"scalar predicted\nstandalone benefit",ha="center",fontsize=6.7)
    ax.text(1.75,4.48,"feature groups:\nprobability, uncertainty,\nmorphology / spatial (V4b)",ha="left",va="top",fontsize=6.2,color="#334e68")
    ax.text(6.0,5.82,"BenefitMLP regression head: no sigmoid or softmax",ha="center",fontsize=8.5,fontweight="bold",color="#26384b")
    ax.text(6.0,.15,"Shared architecture  |  V0: 7 -> 32 -> 16 -> 1 = 801 parameters  |  V4b: 22 -> 32 -> 16 -> 1 = 1,281 parameters",ha="center",fontsize=6.6)
    ax.annotate("OOF standalone-benefit target\ntraining only: GT + patch predictions",xy=(xs[3],2.88),xytext=(9.15,1.45),fontsize=6.3,color="#8b3030",ha="center",
                arrowprops={"arrowstyle":"-|>","linestyle":"--","color":"#8b3030","lw":.8},
                bbox={"facecolor":"#fff5f5","edgecolor":"#e8b4b8","boxstyle":"round,pad=.25"})
    save(fig,"mlp_selector_architecture")

def plot_pipeline_architecture_legacy():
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

def plot_pipeline_architecture():
    """Compact inference-only overview using frozen DDR visual/cache artifacts."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
    gold, orange, red, blue, ink = "#D9A441", "#E38A2E", "#A94132", "#287BB6", "#253746"
    qualitative = ROOT / "outputs/final_figures/qualitative/ddr_007-3873-200_patch_selection.png"
    artifact = plt.imread(qualitative); h, w = artifact.shape[:2]
    native = artifact[int(.28*h):int(.98*h), :int(.245*w), :3]
    selected = artifact[int(.28*h):int(.98*h), int(.75*w):, :3]
    try:
        import torch
        saved = torch.load(ROOT / "predictions/ddr_test_final_frozen/images/007-3873-200.pt", map_location="cpu", weights_only=False)
        coarse, patch = (np.asarray(saved[k].detach().cpu()) for k in ("coarse_probs", "patch_probs"))
        while coarse.ndim > 2: coarse = coarse[0]
        while patch.ndim > 2: patch = patch[0]
        final_mask = (.5 * coarse + .5 * patch >= .5).astype(float)
    except Exception as error:
        raise RuntimeError("Missing frozen cache required for pipeline illustration") from error
    fig, ax = plt.subplots(figsize=(12.0, 3.8)); ax.set(xlim=(0,12), ylim=(0,3.8)); ax.axis("off")
    def stage(x, title, color):
        ax.add_patch(FancyBboxPatch((x,.12),3.75,3.55,boxstyle="round,pad=.025,rounding_size=.10",facecolor="white",edgecolor=color,lw=1.05,zorder=0))
        ax.add_patch(FancyBboxPatch((x,3.22),3.75,.45,boxstyle="round,pad=.025,rounding_size=.10",facecolor=color,edgecolor=color,lw=0,zorder=1))
        ax.text(x+.16,3.445,title,ha="left",va="center",fontsize=9.2,fontweight="bold",color="white",zorder=2)
    def arrow(a,b,color="#62727d"):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=9,lw=.9,color=color,zorder=6))
    def panel(arr, extent, label, cmap=None):
        ax.imshow(arr,extent=extent,origin="upper",cmap=cmap,zorder=2,aspect="auto")
        ax.add_patch(Rectangle((extent[0],extent[2]),extent[1]-extent[0],extent[3]-extent[2],fill=False,edgecolor="#596873",lw=.7,zorder=3))
        ax.text((extent[0]+extent[1])/2,extent[2]-.08,label,ha="center",va="top",fontsize=6.4,color=ink)
    def unet(x,y,label,edge):
        ax.add_patch(FancyBboxPatch((x,y),1.12,.57,boxstyle="round,pad=.035,rounding_size=.06",facecolor="#f8fbfd",edgecolor=edge,lw=1,zorder=3))
        for dx,hh,c in [(.12,.25,gold),(.35,.18,"#efb861"),(.55,.12,"#f3ca87"),(.76,.18,"#5e9dca"),(.94,.27,blue)]: ax.add_patch(Rectangle((x+dx,y+.16),.12,hh,facecolor=c,edgecolor="none",zorder=4))
        ax.text(x+.56,y+.08,label,ha="center",va="bottom",fontsize=6.8,fontweight="bold",color=ink,zorder=5)
    stage(.06,"1. Global segmentation",gold); stage(4.12,"2. Benefit-aware selection",red); stage(8.18,"3. High-resolution refinement",blue)
    panel(native,(.30,1.38,1.67,2.78),"native RGB")
    ax.text(1.76,2.55,"resize + pad\n1024 × 1024",ha="center",va="center",fontsize=5.7,color=ink); arrow((1.40,2.23),(2.05,2.23)); unet(2.12,1.94,"Coarse U-Net",orange)
    panel(coarse,(2.35,3.47,.64,1.50),"restored probability  p₍c₎",cmap="magma"); arrow((2.68,1.93),(2.68,1.53))
    panel(native,(4.34,5.38,1.70,2.74),"")
    for xx in np.linspace(4.54,5.16,3):
        for yy in np.linspace(1.88,2.47,3): ax.add_patch(Rectangle((xx,yy),.38,.38,fill=False,edgecolor=gold,lw=.75,zorder=4))
    ax.text(4.86,1.60,"candidate grid\n256 × 256 · stride 128",ha="center",va="top",fontsize=6.4,color=ink)
    ax.add_patch(FancyBboxPatch((5.70,1.93),.78,.54,boxstyle="round,pad=.035,rounding_size=.05",facecolor="#fff8ed",edgecolor=orange,lw=.9)); ax.text(6.09,2.20,"coarse-derived\nfeatures",ha="center",va="center",fontsize=6.1,color=ink); arrow((5.39,2.23),(5.68,2.23))
    for x,ys,c in [(6.73,[2.00,2.22,2.44],gold),(7.06,[2.10,2.34],red),(7.34,[2.22],blue)]:
        for y in ys: ax.plot(x,y,"o",ms=4.5,color=c,zorder=4)
    ax.text(6.96,1.55,"MLP score",ha="center",fontsize=5.8,color=ink,fontweight="bold"); arrow((6.50,2.23),(6.65,2.23)); arrow((7.42,2.23),(7.70,2.23))
    ax.add_patch(FancyBboxPatch((7.56,1.95),.22,.55,boxstyle="round,pad=.03",facecolor="#f5e8e5",edgecolor=red,lw=.8))
    for yy in [2.05,2.18,2.31,2.42]: ax.plot([7.61,7.72],[yy,yy],color=red,lw=1)
    ax.text(7.67,1.55,"top-K",ha="center",fontsize=5.8,color=ink,fontweight="bold")
    for dx,dy in [(0,.14),(.12,.07),(.24,0)]: panel(selected,(8.43+dx,9.22+dx,1.72+dy,2.51+dy),"")
    ax.text(8.83,1.54,"selected native RGB patches",ha="center",fontsize=6.4,color=ink); unet(9.52,1.94,"Patch U-Net",blue); arrow((9.26,2.23),(9.50,2.23)); arrow((10.66,2.23),(10.91,2.23))
    ax.add_patch(FancyBboxPatch((10.92,1.95),.72,.54,boxstyle="round,pad=.035,rounding_size=.05",facecolor="#edf6fc",edgecolor=blue,lw=.9)); ax.text(11.28,2.20,"overlap\naveraging",ha="center",va="center",fontsize=6.1,color=ink)
    panel(final_mask,(10.42,11.28,.63,1.45),"binary mask  (τ = 0.5)",cmap="Blues")
    ax.add_patch(FancyBboxPatch((8.48,.66),1.56,.49,boxstyle="round,pad=.035,rounding_size=.05",facecolor="#f3f8fc",edgecolor=blue,lw=.9)); ax.text(9.26,.91,"probability fusion\n0.5 p₍c₎ + 0.5 p₍patch₎",ha="center",va="center",fontsize=5.5,color=ink,fontweight="bold")
    arrow((11.28,1.93),(11.28,1.17)); arrow((10.04,.91),(10.40,.91)); arrow((11.28,1.46),(11.28,1.17))
    arrow((1.10,1.64),(1.10,.38),orange); arrow((1.10,.38),(8.42,.38),orange); arrow((8.42,.38),(8.42,1.71),orange); ax.text(4.65,.27,"reuse native RGB for patch extraction",ha="center",fontsize=5.9,color=orange)
    arrow((3.47,1.06),(7.98,1.06),blue); arrow((7.98,1.06),(8.46,.91),blue); ax.text(5.80,1.15,"reuse coarse probability for features and fusion",ha="center",fontsize=5.7,color=blue)
    ax.text(6.0,3.88,"Inference only · probability maps are continuous; the final mask is thresholded",ha="center",fontsize=7,color=ink)
    ax.set_aspect("auto"); save(fig,"pipeline_architecture",apply_tight_layout=False,svg=True)

def overleaf_bundle():
    """Curate paper-ready PDFs without altering the saved numerical artifacts."""
    bundle = ROOT / "outputs" / "overleaf_figures"
    main, appendix = bundle / "main", bundle / "appendix"
    main.mkdir(parents=True, exist_ok=True); appendix.mkdir(parents=True, exist_ok=True)
    main_files = ["pipeline_architecture", "mlp_selector_architecture", "main_mlp_ablation_summary",
                  "main_oracle_refinement", "main_cross_dataset_dice", "main_heldout_froc",
                  "main_quality_runtime_tradeoff"]
    appendix_files = ["appendix_oracle_dice_vs_budget", "appendix_heldout_froc_full", "appendix_quality_runtime_fast_zoom", "appendix_fov_background_selection_rates"]
    for stem in main_files:
        shutil.copy2(OUT / f"{stem}.pdf", main / f"{stem}.pdf")
    # Keep the editable vector companion beside the Overleaf PDF as well.
    pipeline_svg = OUT / "pipeline_architecture.svg"
    if pipeline_svg.exists():
        shutil.copy2(pipeline_svg, main / pipeline_svg.name)
    for stem in appendix_files:
        shutil.copy2(APP / f"{stem}.pdf", appendix / f"{stem}.pdf")
    # Requested supplementary bundle: main-result figures are duplicated here
    # under their established filenames; their saved numerical sources remain
    # distinct from validation and exploratory appendix analyses.
    supplementary_main = ["main_heldout_lesion_sensitivity_vs_budget", "main_heldout_fp_vs_budget", "main_idrid_froc", "main_runtime_vs_budget"]
    supplementary_appendix = ["appendix_oof_vs_ddr_ranking_gap", "appendix_hybrid_weight_ablation", "appendix_candidate_count_latency", "appendix_fov_filtering_vs_original_dice", "appendix_fov_filtering_patch_savings", "appendix_fov_dice_vs_actual_patches"]
    for stem in supplementary_main:
        shutil.copy2(OUT / f"{stem}.pdf", appendix / f"{stem}.pdf")
    for stem in supplementary_appendix:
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
| `pipeline_architecture.pdf` | Methods | `\\includegraphics[width=\\linewidth]{pipeline_architecture}` | Inference-only coarse-to-selective-refinement pipeline. Frozen DDR RGB, selected-patch, and saved probability artifacts illustrate native-RGB reuse for patch extraction and coarse-probability reuse for selection/fusion; the final binary mask is thresholded at 0.5. |
| `mlp_selector_architecture.pdf` | Methods | `\\includegraphics[width=\\linewidth]{mlp_selector_architecture}` | Shared fully connected benefit regressor: standardized V0 (7-feature; 801-parameter) or V4b (22-feature; 1,281-parameter) inputs, 32 and 16 ReLU hidden units, and an unbounded scalar output. OOF supervision is training-only. |
| `main_mlp_ablation_summary.pdf` | Selector development | `\\includegraphics[width=0.92\\linewidth]{main_mlp_ablation_summary}` | OOF standalone-benefit ranking by selector variant and K. Bars are three-seed means and whiskers are ±1 seed SD; V0 is a single recovered aggregate. |
| `main_oracle_refinement.pdf` | Oracle diagnostic | `\\includegraphics[width=\\linewidth]{main_oracle_refinement}` | Compatible DDR-validation α=0.5 oracle diagnostic. Oracles use ground truth and are non-deployable. |
| `main_cross_dataset_dice.pdf` | Results | `\\includegraphics[width=\\linewidth]{main_cross_dataset_dice}` | DDR held-out and external IDRiD pooled Dice shown separately; random, probability, uncertainty, V0, V4b and hybrid use the same legend. |
| `main_heldout_froc.pdf` | Results | `\\includegraphics[width=0.85\\linewidth]{main_heldout_froc}` | Focused DDR FROC view: 9.4--12.0 FP/image and 44.5--50.5% lesion sensitivity. Baseline traces are their threshold-sweep portions; selector points are unconnected fixed-threshold operating points. |
| `main_quality_runtime_tradeoff.pdf` | Efficiency | `\\includegraphics[width=0.85\\linewidth]{main_quality_runtime_tradeoff}` | DDR pooled Dice against measured end-to-end latency (log scale). Colours encode methods, markers encode K, and rings mark measured Pareto-efficient points. |
| `main_qualitative_segmentation_comparison.pdf` | Qualitative results | `\\includegraphics[width=\\linewidth]{main_qualitative_segmentation_comparison}` | Purposively selected frozen-cache crops. Green/red/blue are one-to-one lesion-matched TP/FP/FN components; display-only dilation does not change predictions or metrics. |
| `main_qualitative_patch_selection.pdf` | Qualitative results | `\\includegraphics[width=\\linewidth]{main_qualitative_patch_selection}` | Actual frozen K=5 patch selections. GT markers are display-dilated; genuine background selections and zero-FOV counts are retained. |

## Appendix

| Filename | Recommended section | LaTeX | Caption |
|---|---|---|---|
| `appendix_oracle_dice_vs_budget.pdf` | Oracle diagnostic (legacy filename) | `\\includegraphics[width=0.72\\linewidth]{appendix_oracle_dice_vs_budget}` | Alias of `main_oracle_refinement.pdf`, retained for existing LaTex references. |
| `appendix_heldout_froc_full.pdf` | Full FROC | `\\includegraphics[width=0.92\\linewidth]{appendix_heldout_froc_full}` | Full DDR FROC view with the same threshold sweeps and unconnected fixed-threshold selector points. |
| `appendix_quality_runtime_fast_zoom.pdf` | Fast-method runtime zoom | `\\includegraphics[width=0.78\\linewidth]{appendix_quality_runtime_fast_zoom}` | Measured fast-method subset (≤0.16 s/image) from the DDR quality--runtime plot; no points are moved or separated. |
| `appendix_oof_vs_ddr_ranking_gap.pdf` | Selector development | `\\includegraphics[width=\\linewidth]{appendix_oof_vs_ddr_ranking_gap}` | Standalone benefit at K=5/10/25 for OOF selector validation (n=76) versus frozen DDR validation (n=149); a generalization diagnostic, not test performance. Source: `outputs/selector/combined_shift_v0_v4/ranking_summary_corrected.csv`. |
| `appendix_hybrid_weight_ablation.pdf` | Selector development | `\\includegraphics[width=\\linewidth]{appendix_hybrid_weight_ablation}` | DDR-validation hybrid weight sweep at α=0.5; dashed line marks the frozen selected weight 0.75. Source: `outputs/ddr_valid_v4b_uncertainty_hybrid/hybrid_selector_comparison.csv`. |
| `main_heldout_lesion_sensitivity_vs_budget.pdf` | Final DDR evaluation | `\\includegraphics[width=0.85\\linewidth]{main_heldout_lesion_sensitivity_vs_budget}` | Held-out DDR lesion sensitivity at the fixed threshold across K. Source: frozen DDR selector CSVs plus corrected baselines. |
| `main_heldout_fp_vs_budget.pdf` | Final DDR evaluation | `\\includegraphics[width=0.85\\linewidth]{main_heldout_fp_vs_budget}` | Held-out DDR false positives per image across K. Source: frozen DDR selector CSVs plus corrected baselines. |
| `main_idrid_froc.pdf` | External evaluation | `\\includegraphics[width=0.85\\linewidth]{main_idrid_froc}` | IDRiD FROC: baseline threshold sweeps and unconnected fixed-threshold selective operating points. Source: frozen IDRiD selector CSVs and baseline FROC CSV. |
| `main_runtime_vs_budget.pdf` | Runtime | `\\includegraphics[width=0.85\\linewidth]{main_runtime_vs_budget}` | Measured DDR end-to-end latency by configuration and K (log scale). Source: `outputs/ddr_test_frozen_runtime_v2/runtime_summary.csv`. |
| `appendix_candidate_count_latency.pdf` | Runtime diagnostic | `\\includegraphics[width=0.8\\linewidth]{appendix_candidate_count_latency}` | Candidate count versus measured latency; V4b/hybrid overhead is descriptive and not a causal timing decomposition. Source: frozen runtime CSV. |
| `appendix_fov_filtering_vs_original_dice.pdf` | Exploratory DDR validation | `\\includegraphics[width=\\linewidth]{appendix_fov_filtering_vs_original_dice}` | Paired Dice changes relative to original selection for exploratory FOV interventions on DDR validation only. Source: `outputs/exploratory_fov_filtering/ddr_valid/fov_filtering_paired_changes.csv`. |
| `appendix_fov_filtering_patch_savings.pdf` | Exploratory DDR validation | `\\includegraphics[width=0.8\\linewidth]{appendix_fov_filtering_patch_savings}` | Actual patch evaluations avoided by exploratory FOV interventions; this is not a latency measurement. Source: validation FOV-filtering summary. |
| `appendix_fov_dice_vs_actual_patches.pdf` | Exploratory DDR validation | `\\includegraphics[width=0.8\\linewidth]{appendix_fov_dice_vs_actual_patches}` | Pooled Dice versus actual patch evaluations for exploratory DDR-validation interventions. Source: validation FOV-filtering summary. |
| `appendix_fov_background_selection_rates.pdf` | Exploratory FOV analysis | `\\includegraphics[width=\\linewidth]{appendix_fov_background_selection_rates}` | Fraction of selected patches with zero diagnostic FOV. This frozen-cache audit is descriptive, not a latency measurement. |
"""
    (bundle / "FIGURE_INDEX.md").write_text(index, encoding="utf-8")

def update_readme_assets():
    """Refresh the small tracked README copies from the regenerated exports."""
    assets = ROOT / "docs" / "assets"
    for source, destination in [(OUT / "pipeline_architecture", "pipeline_architecture"),
                                (OUT / "mlp_selector_architecture", "mlp_selector_architecture"),
                                (OUT / "main_mlp_ablation_summary", "mlp_ablation_summary"),
                                (OUT / "main_oracle_refinement", "oracle_refinement"),
                                (OUT / "main_heldout_dice_vs_budget", "ddr_dice_vs_budget"),
                                (OUT / "main_cross_dataset_dice", "cross_dataset_dice"),
                                (OUT / "main_heldout_froc", "ddr_froc"),
                                (APP / "appendix_heldout_froc_full", "ddr_froc_full"),
                                (OUT / "main_quality_runtime_tradeoff", "ddr_quality_runtime_tradeoff"),
                                (APP / "appendix_quality_runtime_fast_zoom", "ddr_quality_runtime_fast_zoom")]:
        suffixes = (".pdf", ".png", ".svg") if destination == "pipeline_architecture" else (".pdf", ".png")
        for suffix in suffixes:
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
    paired=pd.read_csv(validation.parent / "fov_filtering_paired_changes.csv")
    paired=paired[paired.method.isin(["v0","v4b","hybrid"]) & paired.variant.isin(["fov_1","fov_10","fov_skip","benefit_gate"])]
    paired=paired.groupby(["method","variant","budget"],as_index=False)["mean_delta_dice"].mean()
    fig,axs=plt.subplots(1,3,figsize=(8.1,2.7),sharey=True)
    styles={"fov_1":"--","fov_10":":","fov_skip":"-.","benefit_gate":(0,(3,1,1,1))}
    for ax,method in zip(axs,["v0","v4b","hybrid"]):
        for variant in styles:
            z=paired[(paired.method==method)&(paired.variant==variant)].sort_values("budget")
            if len(z): ax.plot(z.budget,100*z.mean_delta_dice,marker="o",ms=3.5,color=PALETTE[method],ls=styles[variant],label=variant)
        ax.axhline(0,color="#555",lw=.8); ax.set(title=LABEL[method],xlabel="K",xticks=[5,10,25]); ax.grid(axis="y",alpha=.2)
    axs[0].set_ylabel("Paired Δ Dice (pp)")
    fig.legend(*axs[0].get_legend_handles_labels(),title="Exploratory FOV intervention (DDR validation)",frameon=False,ncol=4,fontsize=6.7,title_fontsize=7,loc="lower center",bbox_to_anchor=(.5,-.06))
    fig.subplots_adjust(bottom=.31,wspace=.15,left=.1,right=.99,top=.87); save(fig,"appendix_fov_filtering_vs_original_dice",True,apply_tight_layout=False)
    original=val[val.variant=="original"].set_index(["method","budget"])["mean_actual_patches"]
    points=[]
    for _,row in val[val.variant.isin(["fov_skip","benefit_gate"])].iterrows():
        points.append({**row,"patch_savings":original.loc[row.method,row.budget]-row.mean_actual_patches})
    points=pd.DataFrame(points)
    fig,ax=plt.subplots(figsize=(6.5,3.7))
    for (method,variant),z in points.groupby(["method","variant"]):
        ax.plot(z.budget,z.patch_savings,marker="o",color=PALETTE[method],ls="-." if variant=="fov_skip" else "--",label=f"{method}: {variant}")
    ax.set(xlabel="K",ylabel="Actual patch evaluations avoided / image",xticks=[5,10,25]); ax.grid(axis="y",alpha=.25)
    fig.legend(*ax.get_legend_handles_labels(),frameon=False,ncol=2,fontsize=7,loc="lower center",bbox_to_anchor=(.5,-.06)); fig.subplots_adjust(bottom=.25); save(fig,"appendix_fov_filtering_patch_savings",True,apply_tight_layout=False)
    fig,ax=plt.subplots(figsize=(6.0,4.0))
    for (method,variant),z in val.groupby(["method","variant"]):
        ax.scatter(z.mean_actual_patches,z.dice,s=38,color=PALETTE[method],marker={"original":"o","fov_1":"s","fov_10":"^","fov_skip":"D","benefit_gate":"P"}[variant],label=f"{method}: {variant}")
    ax.set(xlabel="Actual patch evaluations / image",ylabel="Pooled Dice"); ax.grid(alpha=.25)
    fig.legend(*ax.get_legend_handles_labels(),fontsize=6.2,ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.5,-.08)); fig.subplots_adjust(bottom=.31); save(fig,"appendix_fov_dice_vs_actual_patches",True,apply_tight_layout=False)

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
| `main_mlp_ablation_summary` | OOF variant seed aggregates and corrected ranking CSV | Grouped OOF standalone-benefit ranking by selector variant and K. V1--V4c whiskers are ±1 SD across three saved seeds; V0 is a single recovered aggregate. This is not downstream quality. |
| `main_oracle_refinement` | compatible DDR-validation CSV/JSON artifacts | Standalone-benefit, greedy fused-Dice, positive-coverage, and uncertainty selections with coarse-only/exhaustive references; uniform overlap, alpha=0.5, threshold=0.5. Oracles use ground truth and are non-deployable. |
| `mlp_selector_architecture` | `src/models/selector.py` and saved feature schemas | Coarse-derived candidate features feed a 32--16 hidden-layer MLP. Training target construction is explicitly separate from inference. |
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
    plot_runtime(d,base); plot_ablations(); plot_mlp_development_summary(); plot_oracle_reference(); plot_pipeline_architecture(); plot_mlp_selector_architecture(); plot_diagnosis(base); plot_empty_image_fp(d,base); plot_fov_exploration(); qualitative_inventory(); tables(d,base,idrid,idrid_base); manifest(); update_readme_assets(); overleaf_bundle()
    print(f"Wrote figures to {OUT} and tables to {TAB}")
if __name__ == "__main__": main()
