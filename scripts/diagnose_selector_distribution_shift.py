"""Resumable OOF-vs-frozen-cache selector shift diagnostics (cache read-only)."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,time
from pathlib import Path
import numpy as np,torch
from src.diagnostics.cached_analysis import PredictionCache,_as_2d,CACHE_VERSION
from src.models.selector import load_selector_checkpoint
from src.selection.benefits import calculate_patch_benefits_for_patches
from src.selection.expanded_features import SCHEMAS,extract_expanded_patch_features
from src.selection.features import extract_patch_features,feature_matrix
KS=(5,10,25)
def sha(p):
 h=hashlib.sha256();f=Path(p).open('rb')
 for b in iter(lambda:f.read(1048576),b''):h.update(b)
 f.close();return h.hexdigest()
def aj(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,default=float));os.replace(t,p)
def an(p,**x):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**x)
 os.replace(t,p)
def rank(x):
 x=np.asarray(x,float)
 if x.ndim!=1 or not np.isfinite(x).all():return None
 o=np.argsort(x,kind='mergesort');r=np.empty(len(x));i=0
 while i<len(x):
  j=i+1
  while j<len(x) and x[o[j]]==x[o[i]]:j+=1
  r[o[i:j]]=(i+j-1)/2+1;i=j
 return r
def spear(x,y):
 a,b=rank(x),rank(y)
 return None if a is None or b is None or len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0 else float(np.corrcoef(a,b)[0,1])
def summary(x):
 x=np.asarray(x,float);f=x[np.isfinite(x)]
 if not len(f):return {'count':len(x),'nonfinite':len(x),'mean':None,'std':None,'p01':None,'p50':None,'p99':None,'outlier_rate_iqr':None}
 q1,q3=np.quantile(f,[.25,.75]);return {'count':len(x),'nonfinite':len(x)-len(f),'mean':float(f.mean()),'std':float(f.std()),'min':float(f.min()),'p01':float(np.quantile(f,.01)),'p50':float(np.median(f)),'p99':float(np.quantile(f,.99)),'max':float(f.max()),'outlier_rate_iqr':float(np.mean((f<q1-1.5*(q3-q1))|(f>q3+1.5*(q3-q1)))) if q3>q1 else 0.}
def schema(names):return next((k for k,v in SCHEMAS.items() if tuple(v)==tuple(names)),None)
def feats(p,c,size,s):return feature_matrix(extract_patch_features(p,c,size)).numpy() if s=='original' else extract_expanded_patch_features(p,c,size,s).numpy()
def score(m,x):
 with torch.no_grad():z=m['model'](m['scaler'].transform(torch.from_numpy(x).float())).cpu().numpy()
 if not np.isfinite(z).all():raise ValueError('non-finite checkpoint score (including V3 overflow)')
 return z.astype('float32')
def metrics(s,b):
 if not np.isfinite(s).all() or not np.isfinite(b).all():raise ValueError('non-finite ranking input')
 o=np.argsort(-s,kind='mergesort');r={'pooled_spearman':spear(s,b)}
 for k in KS:
  z=b[o[:min(k,len(o))]];r|={f'benefit_at_{k}':float(z.mean()),f'positive_rate_at_{k}':float((z>0).mean()),f'negative_rate_at_{k}':float((z<0).mean())}
 return r
def aggregate_ranking(s,b,image_ids):
 """Average within-image ranking metrics, matching selector-training selection."""
 s=np.asarray(s,float);b=np.asarray(b,float);image_ids=np.asarray(image_ids)
 if s.ndim!=1 or b.ndim!=1 or image_ids.ndim!=1 or not(len(s)==len(b)==len(image_ids)):
  raise ValueError('ranking arrays must be one-dimensional and have equal length')
 if not np.isfinite(s).all() or not np.isfinite(b).all():raise ValueError('non-finite ranking input')
 images=np.unique(image_ids)
 if not len(images):raise ValueError('cannot aggregate an empty ranking dataset')
 per_image=[metrics(s[image_ids==image],b[image_ids==image]) for image in images]
 correlations=[row['pooled_spearman'] for row in per_image]
 finite=[q for q in correlations if q is not None]
 out={'images':int(len(images)),'candidates':int(len(b)),'pooled_spearman':spear(s,b),
      'mean_image_spearman':float(np.mean(finite)) if finite else None,
      'undefined_image_spearman':int(len(correlations)-len(finite))}
 for k in KS:
  for name in ('benefit','positive_rate','negative_rate'):
   field=f'{name}_at_{k}';out[field]=float(np.mean([row[field] for row in per_image]))
 return out
def csvout(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r));t=p.with_suffix('.tmp')
 with t.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 os.replace(t,p)
def load_record(cache,image_id):
 path=cache._path(image_id);record=cache.load(image_id)
 if record is not None:return record
 if not path.is_file():reason='record file does not exist'
 else:
  try: raw=torch.load(path,map_location='cpu',weights_only=False)
  except Exception as exc: reason=f'torch.load failed: {type(exc).__name__}: {exc}'
  else:
   if raw.get('metadata')!=cache.metadata:reason='record metadata differs from run.json metadata'
   elif raw.get('image_id')!=image_id:reason=f"record image_id={raw.get('image_id')!r} differs from filename stem"
   else:reason='record failed PredictionCache validation (required keys, geometry, dtype, coordinates, or finiteness)'
 raise ValueError(f'Cannot load cache record image_id={image_id!r}; expected_path={path}; reason={reason}')
def main():
 p=argparse.ArgumentParser();p.add_argument('--oof-npz',type=Path,required=True);p.add_argument('--cache-dir',type=Path,required=True);p.add_argument('--checkpoints',nargs='+',required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--patch-size',type=int,default=256);p.add_argument('--threads',type=int,default=4);p.add_argument('--max-images',type=int);p.add_argument('--resume',action='store_true');p.add_argument('--progress-every',type=int,default=5);a=p.parse_args();torch.set_num_threads(a.threads)
 models={}
 for z in a.checkpoints:
  n,sep,path=z.partition('=')
  if not sep or n in models:raise ValueError('checkpoints must be unique NAME=PATH')
  mo,sc,meta=load_selector_checkpoint(path);s=schema(meta['feature_names'])
  if s is None:raise ValueError(f'{n}: unsupported schema')
  models[n]={'model':mo.eval(),'scaler':sc,'schema':s,'hash':sha(path)}
 with np.load(a.oof_npz,allow_pickle=False) as d:o={k:d[k] for k in ('features','benefits','valid','image_ids','feature_names')}
 valid=o['valid'];available=tuple(o['feature_names'].tolist());schemas=set(v['schema'] for v in models.values());of={}
 for s in schemas:
  if available[:len(SCHEMAS[s])]!=SCHEMAS[s]:raise ValueError(f'OOF missing ordered {s}')
  of[s]=o['features'][valid,:len(SCHEMAS[s])].astype('float32')
 ob=o['benefits'][valid].astype('float32');oi=o['image_ids'][valid];oscores={n:score(m,of[m['schema']]) for n,m in models.items()}
 out=a.output_dir;cache=PredictionCache(a.cache_dir)
 if not cache.manifest_path.is_file():raise FileNotFoundError(f'cache manifest not found: {cache.manifest_path}')
 manifest=json.loads(cache.manifest_path.read_text())
 if manifest.get('cache_version')!=CACHE_VERSION or not isinstance(manifest.get('metadata'),dict):raise ValueError(f'invalid cache manifest: {cache.manifest_path}')
 cache.metadata=manifest['metadata']
 if cache.metadata.get('patch_size')!=a.patch_size:raise ValueError(f"patch size {a.patch_size} differs from cache provenance {cache.metadata.get('patch_size')}")
 ids=cache.image_ids();ids=ids[:a.max_images] if a.max_images else ids;cfg={'version':4,'oof':sha(a.oof_npz),'manifest':sha(cache.manifest_path),'models':{n:m['hash'] for n,m in models.items()},'schemas':{n:m['schema'] for n,m in models.items()},'ids':ids,'patch_size':a.patch_size};state=out/'state.json';shards=out/'candidate_shards'
 if state.exists():
  if not a.resume or json.loads(state.read_text())['config']!=cfg:raise ValueError('resume configuration mismatch; use matching --resume')
 else:
  if a.resume:raise FileNotFoundError(state)
  aj(state,{'config':cfg,'done':[]})
 done=set(json.loads(state.read_text())['done']);start=time.time()
 for i,image in enumerate(ids,1):
  if image not in done:
   r=load_record(cache,image);c=[tuple(x) for x in r['candidate_coordinates']];prob=_as_2d(r['coarse_probs']).unsqueeze(0);cf={}
   # V4 schemas are ordered prefixes: compute V4c once, then slice after the
   # schema tests guarantee the shared feature definitions/order.
   expanded=[s for s in schemas if s!='original']
   if expanded:
    full=feats(prob,c,a.patch_size,'v4c');cf.update({s:full[:,:len(SCHEMAS[s])] for s in expanded})
   if 'original' in schemas:cf['original']=feats(prob,c,a.patch_size,'original')
   b=np.asarray([x.benefit for x in calculate_patch_benefits_for_patches(prob,r['individual_patch_probs'],r['target'],c,a.patch_size)],'float32');cs={n:score(m,cf[m['schema']]) for n,m in models.items()};an(shards/f'{image}.npz',benefits=b,coordinates=np.asarray(c,'int32'),**{f'features_{k}':v for k,v in cf.items()},**{f'scores_{k}':v for k,v in cs.items()});done.add(image);aj(state,{'config':cfg,'done':sorted(done)})
  if i%a.progress_every==0 or i==len(ids):print(f'[{i}/{len(ids)}] completed={len(done)} elapsed={time.time()-start:.1f}s',flush=True)
 cb=[];ci=[];cf={s:[] for s in schemas};cs={n:[] for n in models}
 for image in ids:
  with np.load(shards/f'{image}.npz',allow_pickle=False) as z:
   cb.append(z['benefits']);ci.extend([image]*len(z['benefits']))
   for s in cf:cf[s].append(z[f'features_{s}'])
   for n in cs:cs[n].append(z[f'scores_{n}'])
 cb=np.concatenate(cb);ci=np.asarray(ci);cf={k:np.concatenate(v) for k,v in cf.items()};cs={k:np.concatenate(v) for k,v in cs.items()};an(out/'oof_candidate_arrays.npz',benefits=ob,image_ids=oi,**{f'features_{k}':v for k,v in of.items()},**{f'scores_{k}':v for k,v in oscores.items()})
 rows=[];ranking=[]
 for scope,ids_,b,f,scores_ in [('oof_selector_validation',oi,ob,of,oscores),('frozen_ddr_validation',ci,cb,cf,cs)]:
  for sch,x in f.items():
   for j,n in enumerate(SCHEMAS[sch]):rows.append({'scope':scope,'kind':'raw_feature','schema':sch,'name':n,**summary(x[:,j])})
  rows.append({'scope':scope,'kind':'standalone_benefit','schema':'none','name':'benefit',**summary(b)})
  baselines={'probability':f['original'][:,0],'uncertainty':f['original'][:,5],**scores_}
  for n,v in baselines.items():
   sch=models[n]['schema'] if n in models else 'original';rows.append({'scope':scope,'kind':'predicted_score','schema':sch,'name':n,**summary(v)});ranking.append({'scope':scope,'selector':n,**aggregate_ranking(v,b,ids_)})
  for n,m in models.items():
   x=m['scaler'].transform(torch.from_numpy(f[m['schema']]).float()).numpy()
   for j,name in enumerate(SCHEMAS[m['schema']]):rows.append({'scope':scope,'kind':'standardized_feature','schema':m['schema'],'name':f'{n}:{name}',**summary(x[:,j])})
 csvout(out/'distribution_summary.csv',rows);csvout(out/'ranking_summary.csv',ranking);aj(out/'summary.json',{'config':cfg,'images':len(ids),'cached_candidates':len(cb),'oof_candidates':len(ob),'elapsed_seconds':time.time()-start})
if __name__=='__main__':main()
