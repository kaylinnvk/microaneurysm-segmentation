"""Controlled V1/V2/V3 selector ablation on an existing OOF NPZ.

V1 is unweighted MSE; V2 is class-weighted MSE; V3 is within-image pairwise
logistic ranking.  All checkpoints use the unchanged production format.
"""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
import torch
from src.models.selector import BenefitMLP, FeatureStandardizer, save_selector_checkpoint
from src.selection.features import FEATURE_NAMES
from src.selection.expanded_features import SCHEMAS, feature_names as schema_feature_names

KS=(5,10,25)
def seed_all(seed): random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
VARIANT_SCHEMAS={"v1":"original","v2":"original","v3":"original","v4a":"v4a","v4b":"v4b","v4c":"v4c"}

def load(path):
    with np.load(path, allow_pickle=False) as d:
        required={"features","benefits","train","valid","image_ids","feature_names"}
        if required-set(d.files): raise ValueError("NPZ lacks required selector arrays")
        names=tuple(d["feature_names"].tolist())
        if names not in SCHEMAS.values(): raise ValueError("unsupported feature ordering")
        return {k:d[k] for k in required}
def subset(data, variant):
    schema=VARIANT_SCHEMAS[variant]; names=tuple(schema_feature_names(schema)); available=tuple(data["feature_names"].tolist())
    if available[:len(names)] != names: raise ValueError(f"{variant} requires ordered {schema} feature schema")
    copy=dict(data); copy["features"]=data["features"][:,:len(names)]; copy["feature_names"]=np.asarray(names,dtype=str); return copy, schema
def score(scores, targets, ids):
    values=[]
    for image in np.unique(ids):
        i=np.flatnonzero(ids==image); order=np.argsort(-scores[i],kind="mergesort")
        values += [float(targets[i][order[:min(k,len(i))]].mean()) for k in KS]
    return float(np.mean(values))
def weights(y, positive, zero, negative):
    return torch.where(y>0, positive, torch.where(y<0, negative, zero))
def pairs(ids, y, cap, rng):
    left=[]; right=[]
    for image in np.unique(ids):
        i=np.flatnonzero(ids==image); groups=[i[y[i]>0],i[y[i]==0],i[y[i]<0]]
        candidates=[(a,b) for a in groups for b in groups if len(a) and len(b) and not np.array_equal(a,b)]
        if not candidates: continue
        for _ in range(cap):
            a,b=candidates[rng.integers(len(candidates))]; x=int(a[rng.integers(len(a))]); z=int(b[rng.integers(len(b))])
            if y[x]!=y[z]: left.append(x); right.append(z)
    return np.asarray(left),np.asarray(right)
def train(data, variant, seed, out, epochs=100, patience=10, lr=1e-3, batch=256, pair_cap=32, weights_cfg=(4.,1.,2.), dataset_hash=None):
    seed_all(seed); tr=np.flatnonzero(data["train"]); va=np.flatnonzero(data["valid"]); x=data["features"].astype("float32"); y=data["benefits"].astype("float32")
    scaler=FeatureStandardizer().fit(torch.from_numpy(x[tr])); tx=scaler.transform(torch.from_numpy(x[tr])); vx=scaler.transform(torch.from_numpy(x[va])); ty=torch.from_numpy(y[tr]); vy=torch.from_numpy(y[va])
    names=tuple(data["feature_names"].tolist()); model=BenefitMLP(len(names)); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4); rng=np.random.default_rng(seed); best=-float("inf"); stale=0; history={"epoch":[],"train_loss":[],"valid_loss":[],"ranking_score":[]}; best_state=None
    for epoch in range(1,epochs+1):
        model.train(); order=torch.randperm(len(tr)); losses=[]
        if variant=="v3":
            a,b=pairs(data["image_ids"][tr],y[tr],pair_cap,rng); a=torch.from_numpy(a); b=torch.from_numpy(b)
            order=torch.randperm(len(a))
            for start in range(0,len(a),batch):
                q=order[start:start+batch]; delta=ty[a[q]]-ty[b[q]]; loss=torch.nn.functional.softplus(-torch.sign(delta)*(model(tx[a[q]])-model(tx[b[q]]))).mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        else:
            for start in range(0,len(tr),batch):
                q=order[start:start+batch]; pred=model(tx[q]); err=(pred-ty[q]).square(); loss=(err*weights(ty[q],*weights_cfg)).sum()/weights(ty[q],*weights_cfg).sum() if variant=="v2" else err.mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        model.eval();
        with torch.no_grad(): pred=model(vx).numpy(); mse=float(torch.mean((model(vx)-vy).square()))
        rank=score(pred,y[va],data["image_ids"][va]); history["epoch"].append(epoch); history["train_loss"].append(float(np.mean(losses))); history["valid_loss"].append(mse); history["ranking_score"].append(rank)
        if rank>best:
            best=rank; stale=0; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; out.mkdir(parents=True,exist_ok=True); schema=VARIANT_SCHEMAS[variant]; save_selector_checkpoint(out/"best.pt",model,scaler,names,{"variant":variant,"feature_schema":schema,"feature_schema_version":schema,"feature_names":list(names),"feature_thresholds":{"probability":.5,"entropy":.6,"morphology":[.3,.5,.7]},"seed":seed,"selection":"mean_per_image_benefit_at_5_10_25","loss":"mse" if variant in ("v1","v4a","v4b","v4c") else variant,"weights":weights_cfg,"dataset_sha256":dataset_hash,"adamw":{"learning_rate":lr,"weight_decay":1e-4},"max_epochs":epochs,"patience":patience},history)
        else: stale+=1
        print(f"[{variant} seed={seed}] epoch={epoch:03d} train_loss={history['train_loss'][-1]:.6g} valid_mse={mse:.6g} rank@5,10,25={rank:.6g} best={best:.6g} stale={stale}", flush=True)
        if stale>=patience: break
    model.load_state_dict(best_state); (out/"history.json").write_text(json.dumps(history,indent=2)); print(f"[{variant} seed={seed}] complete: best_rank@5,10,25={best:.6g}; checkpoint={out / 'best.pt'}", flush=True); return best
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--data",type=Path,required=True); p.add_argument("--output-dir",type=Path,required=True); p.add_argument("--variants",nargs="+",choices=tuple(VARIANT_SCHEMAS),default=("v1","v2","v3")); p.add_argument("--seeds",type=int,nargs="+",default=(42,43,44)); p.add_argument("--epochs",type=int,default=100); p.add_argument("--patience",type=int,default=10); p.add_argument("--smoke",action="store_true"); a=p.parse_args(); data=load(a.data); dataset_hash=hashlib.sha256(a.data.read_bytes()).hexdigest()
    if a.smoke:
        keep=np.r_[np.flatnonzero(data["train"])[:2048],np.flatnonzero(data["valid"])[:1024]]; mask=np.zeros(len(data["benefits"]),bool); mask[keep]=1
        for k in ("features","benefits","image_ids"): data[k]=data[k][mask]
        data["train"]=np.r_[np.ones(2048,bool),np.zeros(len(keep)-2048,bool)]; data["valid"]=~data["train"]
    for v in a.variants:
        selected, _ = subset(data,v)
        for s in a.seeds: train(selected,v,s,a.output_dir/v/f"seed_{s}",epochs=3 if a.smoke else a.epochs,patience=a.patience,dataset_hash=dataset_hash)
if __name__=="__main__": main()
