"""Evaluate all V4 selector checkpoints on frozen OOF selector-validation rows."""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np,torch
from src.models.selector import load_selector_checkpoint
from src.selection.expanded_features import SCHEMAS
KS=(5,10,25)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def spear(x,y):
 if len(x)<2 or not np.isfinite(x).all() or np.ptp(x)==0 or np.ptp(y)==0:return None
 def r(a):
  o=np.argsort(a,kind='mergesort');z=np.empty(len(a));i=0
  while i<len(a):
   j=i+1
   while j<len(a) and a[o[j]]==a[o[i]]:j+=1
   z[o[i:j]]=(i+j-1)/2+1;i=j
  return z
 return float(np.corrcoef(r(x),r(y))[0,1])
def write(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def evaluate(name,scores,y,ids,seed=None):
 rows=[];pers=[]
 for image in np.unique(ids):
  i=np.flatnonzero(ids==image);q=scores[i];z=y[i];pers.append(spear(q,z));o=np.argsort(-q,kind='mergesort')
  for k in KS:
   a=z[o[:min(k,len(o))]];rows.append({'model':name,'seed':seed,'scope':'aggregate_source','image_id':image,'k':k,'mean_benefit':float(a.mean()),'positive_rate':float((a>0).mean()),'negative_rate':float((a<0).mean())})
 out=[]
 for k in KS:
  r=[x for x in rows if x['k']==k];out.append({'model':name,'seed':seed,'scope':'aggregate','k':k,'mean_benefit':float(np.mean([x['mean_benefit'] for x in r])),'positive_rate':float(np.mean([x['positive_rate'] for x in r])),'negative_rate':float(np.mean([x['negative_rate'] for x in r]))})
 out.append({'model':name,'seed':seed,'scope':'overall','mse':float(np.mean((scores-y)**2)),'mae':float(np.mean(abs(scores-y))),'pooled_spearman':spear(scores,y),'mean_image_spearman':float(np.mean([x for x in pers if x is not None]))})
 return out+rows
def main():
 p=argparse.ArgumentParser();p.add_argument('--npz',type=Path,required=True);p.add_argument('--variants',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 with np.load(a.npz,allow_pickle=False) as d:x=d['features'][d['valid']];y=d['benefits'][d['valid']];ids=d['image_ids'][d['valid']];names=tuple(d['feature_names'].tolist())
 paths=sorted(a.variants.glob('v4[abc]/seed_*/best.pt'));rows=[];manifest=[];hist=[]
 for path in paths:
  m,s,meta=load_selector_checkpoint(path);fn=tuple(meta['feature_names']);schema=next((k for k,v in SCHEMAS.items() if tuple(v)==fn),None)
  if schema is None or names[:len(fn)]!=fn:raise ValueError(f'{path}: schema mismatch')
  with torch.no_grad():z=m(s.transform(torch.from_numpy(x[:,:len(fn)]).float())).numpy()
  if not np.isfinite(z).all():raise ValueError(f'{path}: non-finite predictions')
  name=f'{schema}_seed_{meta["config"].get("seed")}';rows+=evaluate(name,z,y,ids,meta['config'].get('seed'));h=json.loads((path.parent/'history.json').read_text());manifest.append({'model':name,'path':str(path.resolve()),'sha256':sha(path),'schema':schema,'input_dimension':len(fn),'best_epoch':h['epoch'][int(np.argmax(h['ranking_score']))],'stopping_epoch':h['epoch'][-1],'epochs':len(h['epoch']),'nonfinite_loss':not bool(np.isfinite(h['train_loss']).all() and np.isfinite(h['valid_loss']).all())});hist.append((name,h))
 # frozen heuristic/oracle references
 rows+=evaluate('probability',x[:,0],y,ids);rows+=evaluate('uncertainty',x[:,5],y,ids);rows+=evaluate('original_benefit_oracle',y,y,ids)
 write(a.output_dir/'variant_results.csv',rows);ag=[]
 for v in ('v4a','v4b','v4c'):
  for k in KS:
   r=[z for z in rows if z['scope']=='aggregate' and z['model'].startswith(v+'_') and z['k']==k]
   for metric in ('mean_benefit','positive_rate','negative_rate'):ag.append({'variant':v,'k':k,'metric':metric,'mean':float(np.mean([z[metric] for z in r])),'std':float(np.std([z[metric] for z in r])),'runs':len(r)})
 write(a.output_dir/'variant_seed_aggregate.csv',ag);json.dump(manifest,(a.output_dir/'checkpoint_manifest.json').open('w'),indent=2)
 fig,ax=plt.subplots();
 for v in ('v4a','v4b','v4c'):
  r=[z for z in ag if z['variant']==v and z['metric']=='mean_benefit'];ax.errorbar([z['k'] for z in r],[z['mean'] for z in r],yerr=[z['std'] for z in r],marker='o',label=v)
 ax.legend();ax.set(xlabel='K',ylabel='mean standalone benefit');fig.savefig(a.output_dir/'variant_comparison.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots();
 for n,h in hist:ax.plot(h['epoch'],h['ranking_score'],label=n)
 ax.legend(fontsize=6,ncol=3);ax.set(xlabel='epoch',ylabel='ranking score');fig.savefig(a.output_dir/'training_curves.png',dpi=160);plt.close(fig)
 best={v:max([z for z in rows if z['scope']=='aggregate' and z['model'].startswith(v+'_') and z['k']==5],key=lambda z:z['mean_benefit'])['model'] for v in ('v4a','v4b','v4c')};(a.output_dir/'analysis_summary.md').write_text('# Expanded variant analysis\n\nSelection: maximum OOF validation mean benefit@5.\n\n'+json.dumps({'representatives':best,'note':'V0-V3 checkpoints were not present locally; heuristic and oracle references are included.'},indent=2))
if __name__=='__main__':main()
