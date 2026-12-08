"""Compare V0/V1/V2/V3 production checkpoints on OOF validation rows only."""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np, torch
from src.models.selector import load_selector_checkpoint
from src.selection.features import FEATURE_NAMES
KS=(5,10,25)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def rank(x):
 o=np.argsort(x,kind='mergesort');r=np.empty(len(x));i=0
 while i<len(x):
  j=i+1
  while j<len(x) and x[o[j]]==x[o[i]]:j+=1
  r[o[i]]=(i+j-1)/2+1;i=j
 return r
def spear(x,y): return None if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0 else float(np.corrcoef(rank(x),rank(y))[0,1])
def write(p,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r));
 with p.open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def evaluate(name,path,x,y,ids,train_y):
 m,s,meta=load_selector_checkpoint(path)
 if tuple(meta['feature_names'])!=FEATURE_NAMES:raise ValueError(f'{name}: feature mismatch')
 with torch.no_grad():pred=m(s.transform(torch.from_numpy(x).float())).numpy()
 rows=[]; per=[]
 for image in np.unique(ids):
  i=np.flatnonzero(ids==image); z=y[i]; q=pred[i]; per.append(spear(q,z));o=np.argsort(-q,kind='mergesort')
  for k in KS:
   a=z[o[:min(k,len(i))]];rows.append({'model':name,'seed':meta['config'].get('seed'),'scope':'image','image_id':image,'k':k,'positive_precision':float((a>0).mean()),'negative_rate':float((a<0).mean()),'mean_benefit':float(a.mean()),'captured_benefit':float(a.sum())})
 out=[]
 for k in KS:
  r=[v for v in rows if v['k']==k];out.append({'model':name,'seed':meta['config'].get('seed'),'scope':'aggregate','k':k,'positive_precision':np.mean([v['positive_precision'] for v in r]),'negative_rate':np.mean([v['negative_rate'] for v in r]),'mean_benefit':np.mean([v['mean_benefit'] for v in r]),'captured_benefit':np.mean([v['captured_benefit'] for v in r])})
 out.append({'model':name,'seed':meta['config'].get('seed'),'scope':'overall','mse':float(np.mean((pred-y)**2)),'mae':float(np.mean(abs(pred-y))),'pooled_spearman':spear(pred,y),'mean_image_spearman':np.nanmean([v for v in per if v is not None])})
 return out+rows
def main():
 p=argparse.ArgumentParser();p.add_argument('--npz',type=Path,required=True);p.add_argument('--v0',type=Path,required=True);p.add_argument('--variants',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 with np.load(a.npz,allow_pickle=False) as d:x=d['features'][d['valid']];y=d['benefits'][d['valid']];ids=d['image_ids'][d['valid']];train=d['benefits'][d['train']]
 paths={'v0':a.v0};paths|={f'{v.name}_{s.name}':s/'best.pt' for v in a.variants.glob('v[123]') for s in v.glob('seed_*') if (s/'best.pt').is_file()}
 rows=[];manifest=[]
 for n,q in paths.items(): rows+=evaluate(n,q,x,y,ids,train);manifest.append({'model':n,'path':str(q.resolve()),'sha256':sha(q)})
 write(a.output_dir/'variant_results.csv',rows)
 ag=[]
 for v in ('v1','v2','v3'):
  source=[r for r in rows if r['scope']=='aggregate' and r['model'].startswith(v+'_')]
  for k in KS:
   r=[z for z in source if z['k']==k]
   for metric in ('positive_precision','negative_rate','mean_benefit','captured_benefit'):ag.append({'variant':v,'k':k,'metric':metric,'mean':float(np.mean([z[metric] for z in r])),'std':float(np.std([z[metric] for z in r])),'runs':len(r)})
 write(a.output_dir/'variant_seed_aggregate.csv',ag)
 fig,ax=plt.subplots(figsize=(8,4));
 for v in ('v1','v2','v3'):
  r=[z for z in ag if z['variant']==v and z['metric']=='mean_benefit'];ax.errorbar([z['k'] for z in r],[z['mean'] for z in r],yerr=[z['std'] for z in r],marker='o',label=v)
 ax.set(xlabel='K',ylabel='mean standalone benefit per image',title='OOF validation ranking');ax.legend();fig.tight_layout();fig.savefig(a.output_dir/'variant_comparison.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4))
 for v in a.variants.glob('v[123]'):
  for h in v.glob('seed_*/history.json'):
   d=json.loads(h.read_text());ax.plot(d['epoch'],d['ranking_score'],alpha=.65,label=f'{v.name}/{h.parent.name}')
 ax.set(xlabel='epoch',ylabel='selection ranking score',title='Training curves');ax.legend(ncol=3,fontsize=7);fig.tight_layout();fig.savefig(a.output_dir/'training_curves.png',dpi=160);plt.close(fig)
 best={v:max([r for r in rows if r['scope']=='aggregate' and r['model'].startswith(v+'_') and r['k']==5],key=lambda z:z['mean_benefit'])['model'] for v in ('v1','v2','v3')}
 (a.output_dir/'analysis_summary.md').write_text('# Selector variant analysis\n\nStandalone OOF ranking only; not downstream Dice.\n\n'+json.dumps({'recommended_by_benefit_at_5':best,'checkpoints':manifest},indent=2)+'\n');(a.output_dir/'checkpoint_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
