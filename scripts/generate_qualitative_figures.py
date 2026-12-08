"""Render qualitative panels from downloaded frozen prediction-cache records.

This performs no model inference.  It reconstructs fusion from saved coarse and
per-patch probabilities, applies the production frozen selectors, and checks
per-image metrics against saved selector-analysis records.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2, matplotlib.pyplot as plt, numpy as np, torch
from matplotlib.patches import Patch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from src.diagnostics.cached_analysis import PredictionCache, fuse_probabilities, weighted_reconstruct
from src.evaluation.metrics import segmentation_metrics
from src.models.selector import load_selector_checkpoint
from src.selection.strategies import LearnedBenefitSelector, RankNormalizedHybridSelector, select_uncertainty
from src.selection.features import binary_entropy, extract_patch_features, feature_matrix
from src.selection.expanded_features import extract_expanded_patch_features

CASES={"ddr_success":"20170517104426637","ddr_v4b_advantage":"20170506085734414","ddr_median":"007-3873-200","ddr_high_fp":"007-4850-300","idrid_degradation":"IDRiD_63"}
COLORS={"tp":(0,180,0),"fp":(220,30,30),"fn":(30,100,230)}

def open_cache(root: Path) -> PredictionCache:
    """Open a complete or deliberately partial cache with its saved provenance."""
    manifest = root / "run.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Cache manifest is required: {manifest}")
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if payload.get("cache_version") != 1 or not isinstance(payload.get("metadata"), dict):
        raise ValueError(f"Invalid cache manifest: {manifest}")
    return PredictionCache(root, metadata=payload["metadata"])
def record(cache:Path,image_id:str):
    store=open_cache(cache); path=cache/"images"/f"{image_id}.pt"
    if not path.is_file(): raise FileNotFoundError(f"Cache record does not exist: {path}")
    # PredictionCache.load intentionally turns corrupt/invalid records into
    # None for resumable evaluation. Diagnose that condition here instead.
    value=store.load(image_id)
    if value is None:
        try: raw=torch.load(path,map_location="cpu",weights_only=False)
        except Exception as error: raise RuntimeError(f"torch.load failed for {path}: {error}") from error
        required={"coarse_probs","patch_probs","target","coordinates","candidate_coordinates","individual_patch_probs","metadata"}
        missing=sorted(required-set(raw)) if isinstance(raw,dict) else required
        raise ValueError(f"Cache validation rejected {path}; missing={missing}; metadata_matches_manifest={isinstance(raw,dict) and raw.get('metadata')==store.metadata}; valid={store._valid(raw)}")
    return value
def coords(r): return [tuple(map(int,x)) for x in r["candidate_coordinates"]]
def image_path(dataset,image_id):
    import csv
    with open(ROOT/f"data/splits/{dataset}/test.csv",newline="",encoding="utf-8") as f:
        row=next(x for x in csv.DictReader(f) if x["image_id"]==image_id)
    return ROOT/row["image_path"]
def load_rgb(dataset,image_id): return np.asarray(Image.open(image_path(dataset,image_id)).convert("RGB"))
def two_d(value):
    value=torch.as_tensor(value).detach().cpu()
    return value[0] if value.ndim==3 and value.shape[0]==1 else value
def prediction(r, selected=None, alpha=.5):
    coarse=torch.as_tensor(r["coarse_probs"]).float()
    if selected is None: patch=torch.as_tensor(r["patch_probs"]).float(); return fuse_probabilities(coarse,patch,alpha)
    index={c:i for i,c in enumerate(coords(r))}; chosen=[index[c] for c in selected]
    patch,_=weighted_reconstruct(coarse,torch.as_tensor(r["individual_patch_probs"])[chosen],selected,256,"uniform")
    return fuse_probabilities(coarse,patch,alpha)
def selectors(r,v0,v4,budget=5):
    c=coords(r); p=torch.as_tensor(r["coarse_probs"]).float()
    hybrid=RankNormalizedHybridSelector(v4.model,v4.scaler,v4.feature_names,mlp_weight=.75)
    return {"Uncertainty":select_uncertainty(p,c,256,budget),"V0":v0(p,c,256,budget),
            "V4b":v4(p,c,256,budget),"Hybrid":hybrid(p,c,256,budget)}
def selector_scores(selector, probabilities, coordinates):
    """Return the exact pre-ranking score used by a frozen selector."""
    if selector == "Uncertainty":
        entropy=binary_entropy(probabilities)
        return torch.stack([entropy[:,y:y+256,x:x+256].mean() for x,y in coordinates]).cpu().numpy()
    model = selector.model if hasattr(selector,"model") else None
    schema = selector.feature_schema
    features=(feature_matrix(extract_patch_features(probabilities,coordinates,256,.5,90.0)) if schema=="original"
              else extract_expanded_patch_features(probabilities,coordinates,256,schema))
    if selector.scaler.mean is not None: features=features.to(selector.scaler.mean.device)
    scores=model(selector.scaler.transform(features).to(next(model.parameters()).device)).detach().cpu().ravel()
    # Hybrid selection uses the tie-aware percentile-normalized combination,
    # rather than raw MLP scores; report that exact ranking score.
    if isinstance(selector,RankNormalizedHybridSelector):
        entropy=binary_entropy(probabilities)
        uncertainty=torch.stack([entropy[:,y:y+256,x:x+256].mean() for x,y in coordinates]).cpu()
        scores=selector.mlp_weight*selector._percentile(scores)+(1-selector.mlp_weight)*selector._percentile(uncertainty)
    return scores.numpy()
def fov_mask(rgb): return np.any(rgb>13,axis=2)
def patch_fov_fraction(fov,x,y): return float(fov[y:y+256,x:x+256].mean())
def component_pairs(pred,truth):
    """One-to-one maximum-cardinality component matching for display labels."""
    pc,pl=cv2.connectedComponents(pred,8); tc,tl=cv2.connectedComponents(truth,8)
    edges=[[] for _ in range(pc-1)]
    overlap=(pl>0)&(tl>0)
    for pair in np.unique(pl[overlap].astype(np.int64)*tc+tl[overlap]):
        p,t=divmod(int(pair),tc); edges[p-1].append(t-1)
    owner=[-1]*(tc-1)
    def visit(p,seen):
        for t in edges[p]:
            if seen[t]: continue
            seen[t]=True
            if owner[t]<0 or visit(owner[t],seen): owner[t]=p; return True
        return False
    for p in range(pc-1): visit(p,[False]*(tc-1))
    return pl,tl,{p+1 for p in owner if p>=0},{t+1 for t,p in enumerate(owner) if p>=0}
def component_overlay(rgb,prob,target,dilate=False):
    pred=np.asarray(two_d(prob)>=.5,dtype=np.uint8); truth=np.asarray(two_d(target)>0,dtype=np.uint8)
    pl,tl,matched_pred,matched_truth=component_pairs(pred,truth)
    out=(rgb.astype(np.float32)*.62).astype(np.uint8); layer=np.zeros_like(rgb); alpha=np.zeros(pred.shape,dtype=bool)
    for k in range(1,pl.max()+1):
        mask=pl==k; layer[mask]=COLORS["tp"] if k in matched_pred else COLORS["fp"]; alpha|=mask
    for k in range(1,tl.max()+1):
        mask=tl==k
        if k not in matched_truth: layer[mask]=COLORS["fn"]; alpha|=mask
    if dilate:
        alpha=cv2.dilate(alpha.astype(np.uint8),np.ones((7,7),np.uint8),iterations=1).astype(bool)
        layer=cv2.dilate(layer,np.ones((5,5),np.uint8),iterations=1)
    out[alpha]=(.12*out[alpha]+.88*layer[alpha]).astype(np.uint8); return out
def crop_box(rgb,target,prob):
    target,prob=two_d(target),two_d(prob); fov=fov_mask(rgb)
    y,x=np.where(((np.asarray(target>0))|(np.asarray(prob>=.5))) & fov)
    if len(x)==0: y,x=np.where(fov)
    cx,cy=int(np.median(x)),int(np.median(y)); h,w=fov.shape; size=min(768,w,h)
    return max(0,cx-size//2),max(0,cy-size//2),min(w,cx+size//2),min(h,cy+size//2)
def metric_text(prob,target):
    m=segmentation_metrics(prob[None],torch.as_tensor(target)[None],.5)
    return f"Dice {m['dice']:.3f}\nSens {m['sensitivity']:.3f}\nLesion {m['lesion_sensitivity']:.3f}\nFP {m['false_positives_per_image']:.0f}"
def verify_saved(dataset,image_id,method,budget,prob,target,selected):
    folder="v0" if method in {"Uncertainty","V0"} else "v4b_hybrid"
    file=ROOT/f"outputs/{dataset}_test_frozen_{folder}/intermediate/images/{image_id}.json"
    if not file.exists(): return
    selector={"Uncertainty":"uncertainty","V0":"learned","V4b":"learned","Hybrid":"hybrid"}.get(method)
    if selector is None:return
    rows=json.loads(file.read_text(encoding="utf-8"))["rows"]
    row=next(x for x in rows if x["selector"]==selector and x["requested_budget"]==budget and x.get("random_seed") in (None,"") )
    actual=segmentation_metrics(prob[None],torch.as_tensor(target)[None],.5)
    for key in ("dice","sensitivity","lesion_sensitivity","false_positives_per_image"):
        if abs(float(actual[key])-float(row[key]))>1e-6: raise ValueError(f"{image_id} {method}: reconstructed {key} differs from saved result")
    # Saved indices are the frozen selection provenance; compare them rather
    # than merely checking K and geometry.
    cached=record(ROOT/f"predictions/{dataset}_test_frozen_cache" if dataset=="idrid" else ROOT/"predictions/ddr_test_final_frozen",image_id)
    candidate=coords(cached); expected=[candidate[i] for i in row["selected_indices"]]
    if expected != selected: raise ValueError(f"{image_id} {method}: selected coordinates do not match frozen indices")
    return actual
def panel(dataset,image_id,cache,v0,v4,out):
    r=record(cache,image_id); rgb=load_rgb(dataset,image_id); target=r["target"]
    selected=selectors(r,v0,v4,5); values={"Coarse":torch.as_tensor(r["coarse_probs"]),"Patch U-Net":torch.as_tensor(r["patch_probs"]),"Exhaustive":prediction(r,None,.5)}
    summary=[]
    h,w=rgb.shape[:2]
    fov=fov_mask(rgb); candidates=coords(r)
    rankers={"Uncertainty":"Uncertainty","V0":v0,"V4b":v4,
             "Hybrid":RankNormalizedHybridSelector(v4.model,v4.scaler,v4.feature_names,mlp_weight=.75)}
    for name,s in selected.items():
        if len(s)!=5 or len(set(s))!=5: raise ValueError(f"{image_id} {name}: expected five unique selected patches")
        in_bounds=all(0<=x and 0<=y and x+256<=w and y+256<=h for x,y in s)
        if not in_bounds: raise ValueError(f"{image_id} {name}: selected patch is outside image bounds")
        values[name]=prediction(r,s,.5); metrics=verify_saved(dataset,image_id,name,5,values[name],target,s)
        scores=selector_scores(rankers[name],torch.as_tensor(r["coarse_probs"]).float(),candidates)
        index={c:i for i,c in enumerate(candidates)}
        summary.append((name,len(s),in_bounds,metrics["dice"],[(c,patch_fov_fraction(fov,*c),float(scores[index[c]])) for c in s]))
    # The header has its own band so legends and captions never cover data.
    fig=plt.figure(figsize=(13.5,13.5)); grid=fig.add_gridspec(3,3,left=.025,right=.995,bottom=.02,top=.87,wspace=.035,hspace=.16)
    axes=[fig.add_subplot(grid[i,j]) for i in range(3) for j in range(3)]; box=crop_box(rgb,target,values["Hybrid"])
    entries=[("Original",None,rgb),("Ground truth",None,np.asarray(two_d(target)>0)),*[(k if k in {"Coarse","Patch U-Net","Exhaustive"} else f"{k} (K=5)",k,component_overlay(rgb,v,target,True)) for k,v in values.items()]]
    for ax,(name,key,data) in zip(axes,entries):
        ax.imshow(data,cmap="gray" if data.ndim==2 else None); ax.set_title(name,fontsize=9); ax.axis("off")
        if key is not None: ax.text(.015,.018,metric_text(values[key],target),transform=ax.transAxes,fontsize=7,color="white",va="bottom",bbox={"facecolor":"black","alpha":.72,"pad":2})
    fig.suptitle(f"{dataset.upper()} {image_id}",fontsize=16,y=.988)
    fig.legend(handles=[Patch(color=np.array(COLORS[x])/255,label=x.upper()) for x in ("tp","fp","fn")],loc="upper center",bbox_to_anchor=(.5,.965),ncol=3,frameon=False,fontsize=9)
    fig.text(.5,.925,"TP/FP/FN are one-to-one lesion matches. Display-only 7x7 dilation; metrics use undilated frozen masks.",ha="center",fontsize=8)
    out.mkdir(parents=True,exist_ok=True); fig.savefig(out/f"{dataset}_{image_id}_comparison.png",dpi=300); fig.savefig(out/f"{dataset}_{image_id}_comparison.pdf"); plt.close(fig)
    # Zoom of identical region across primary methods.
    x0,y0,x1,y1=box; fig,axs=plt.subplots(2,3,figsize=(9,6),layout="constrained")
    zoom_entries=[("Original",rgb), ("Ground truth",np.dstack([two_d(target).numpy()*255]*3).astype(np.uint8)), ("Coarse",component_overlay(rgb,values["Coarse"],target,True)), ("Uncertainty (K=5)",component_overlay(rgb,values["Uncertainty"],target,True)), ("V4b (K=5)",component_overlay(rgb,values["V4b"],target,True)), ("Hybrid (K=5)",component_overlay(rgb,values["Hybrid"],target,True))]
    for ax,(name,data) in zip(axs.ravel(),zoom_entries): ax.imshow(data[y0:y1,x0:x1]); ax.set_title(name,fontsize=9); ax.axis("off")
    fig.suptitle(f"Lesion-region zoom: {dataset.upper()} {image_id}"); fig.savefig(out/f"{dataset}_{image_id}_zoom.png",dpi=300,bbox_inches="tight"); fig.savefig(out/f"{dataset}_{image_id}_zoom.pdf",bbox_inches="tight"); plt.close(fig)
    fig,axs=plt.subplots(1,4,figsize=(12,3.4),layout="constrained")
    for ax,name in zip(axs,["Uncertainty","V0","V4b","Hybrid"]):
        canvas=rgb.copy(); mask=np.asarray(two_d(target)>0); canvas[mask]=(.55*canvas[mask]+.45*np.array(COLORS["fn"])).astype(np.uint8)
        for x,y in selected[name]: cv2.rectangle(canvas,(max(0,x),max(0,y)),(min(w-1,x+255),min(h-1,y+255)),(255,220,0),3)
        ax.imshow(canvas); ax.set_title(name); ax.axis("off")
    fig.suptitle(f"Frozen patch selections: {dataset.upper()} {image_id} (K=5)"); fig.legend(handles=[Patch(color=np.array(COLORS['fn'])/255,label="GT lesion"),Patch(color=(1,.86,0),label="selected patch")],loc="upper center",bbox_to_anchor=(.5,.94),ncol=2,frameon=False); fig.savefig(out/f"{dataset}_{image_id}_patch_selection.png",dpi=300,bbox_inches="tight"); fig.savefig(out/f"{dataset}_{image_id}_patch_selection.pdf",bbox_inches="tight"); plt.close(fig)
    for name,count,in_bounds,dice,details in summary:
        diagnostic="; ".join(f"xy={c}, fov={f:.3f}, score={s:.5g}" for c,f,s in details)
        print(f"validated image={image_id} method={name} K=5 selected={count} rectangles_in_bounds={in_bounds} metrics_match=True dice={dice:.6f} | {diagnostic}")
def main():
    p=argparse.ArgumentParser(); p.add_argument("--ddr-cache",type=Path,default=ROOT/"predictions/ddr_test_final_frozen"); p.add_argument("--idrid-cache",type=Path,default=ROOT/"predictions/idrid_test_frozen_cache"); p.add_argument("--output-dir",type=Path,default=ROOT/"outputs/final_figures/qualitative"); p.add_argument("--cases",nargs="*",default=list(CASES)); a=p.parse_args()
    m,s,meta=load_selector_checkpoint(ROOT/"outputs/selector/selector_best.pt"); v0=LearnedBenefitSelector(m,s,meta["feature_names"])
    m,s,meta=load_selector_checkpoint(ROOT/"outputs/selector/expanded_variants/v4b/seed_43/best.pt"); v4=LearnedBenefitSelector(m,s,meta["feature_names"])
    for key in a.cases:
        image_id=CASES[key]; dataset="idrid" if key.startswith("idrid") else "ddr"; panel(dataset,image_id,a.idrid_cache if dataset=="idrid" else a.ddr_cache,v0,v4,a.output_dir)
if __name__=="__main__":main()
