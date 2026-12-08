"""Uncached, synchronized deployment-latency benchmark for frozen DDR selectors."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time,uuid
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from run_pipeline import load_coarse_model,load_patch_model,resolve_pipeline_settings
from src.data_processing.coordinates import restore_probability_map
from src.data_processing.datasets import RetinalDataset
from src.data_processing.patches import extract_patch,generate_patch_coordinates
from src.diagnostics.cached_analysis import weighted_reconstruct,fuse_probabilities,checkpoint_sha256
from src.models.selector import load_selector_checkpoint
from src.selection.strategies import LearnedBenefitSelector,RankNormalizedHybridSelector,select_random,select_probability,select_uncertainty

def atomic(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,path)
def seed(seed,image):return int.from_bytes(hashlib.sha256(f'{seed}\0{image}'.encode()).digest()[:8],'big')
def sync(device):
 if device.type=='cuda':torch.cuda.synchronize(device)
def configs(v0,v4b,budgets,seeds):
 out=[('coarse',0,None,lambda p,c,s,b:[]) ,('exhaustive',None,None,lambda p,c,s,b:list(c))]
 for budget in budgets:
  for x in seeds:out.append(('random',budget,x,lambda p,c,s,b,x=x:select_random(p,c,s,b,x)))
  out += [('probability',budget,None,select_probability),('uncertainty',budget,None,select_uncertainty),('v0',budget,None,v0),('v4b',budget,None,v4b),('hybrid_w0.75',budget,None,RankNormalizedHybridSelector(v4b.model,v4b.scaler,v4b.feature_names,mlp_weight=.75))]
 return out
@torch.inference_mode()
def infer(coarse,patch,cs,osample,selector,budget,patch_size,stride,batch,alpha,coarse_only=False):
 dev=next(coarse.parameters()).device;cp=restore_probability_map(torch.sigmoid(coarse(cs['image'].unsqueeze(0).to(dev)))[0],cs['metadata'])
 if coarse_only:return cp.cpu(),0,0
 coords=generate_patch_coordinates(tuple(osample['image'].shape[-2:]),patch_size,stride)
 selected=selector(cp,coords,patch_size,len(coords) if budget is None else budget);pred=[]
 for start in range(0,len(selected),batch):pred.append(torch.sigmoid(patch(torch.stack([extract_patch(osample['image'],c,patch_size) for c in selected[start:start+batch]]).to(dev))).cpu())
 pp=torch.cat(pred) if pred else torch.empty((0,1,patch_size,patch_size));ref,_=weighted_reconstruct(cp.cpu(),pp,selected,patch_size,'uniform');return fuse_probabilities(cp.cpu(),ref,alpha),len(coords),len(selected)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--patch',type=Path,required=True);p.add_argument('--v0',type=Path,required=True);p.add_argument('--v4b',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--patch-batch-size',type=int,default=8);p.add_argument('--cpu-threads',type=int,default=4);p.add_argument('--budgets',type=int,nargs='+',default=[5,10,25]);p.add_argument('--random-seeds',type=int,nargs='+',default=[42,123,456,789,2026]);p.add_argument('--warmup-images',type=int,default=3);p.add_argument('--progress-every',type=int,default=5);p.add_argument('--log-configurations',action='store_true');p.add_argument('--max-images',type=int);p.add_argument('--resume',action='store_true');p.add_argument('--preflight',action='store_true',help='Load and validate frozen models/selectors without dataset inference');a=p.parse_args();torch.set_num_threads(a.cpu_threads)
 dev=torch.device(a.device);coarse,cc,cp=load_coarse_model(a.coarse,dev);patch,pc,settings,pp=load_patch_model(a.patch,dev);size,stride,_=resolve_pipeline_settings(settings,256,128,None)
 if size!=256 or stride!=128:raise ValueError('frozen patch geometry must be 256/128')
 m0,s0,meta0=load_selector_checkpoint(a.v0);mb,sb,meta4b=load_selector_checkpoint(a.v4b)
 v0=LearnedBenefitSelector(m0,s0,meta0['feature_names']);v4b=LearnedBenefitSelector(mb,sb,meta4b['feature_names'])
 if len(v0.feature_names)!=7 or v0.feature_schema!='original':raise ValueError('V0 checkpoint must use the original 7-feature schema')
 if len(v4b.feature_names)!=22 or v4b.feature_schema!='v4b':raise ValueError('V4b checkpoint must use the 22-feature v4b schema')
 if a.preflight:
  print(f'Preflight passed: V0={v0.feature_schema}/{len(v0.feature_names)} V4b={v4b.feature_schema}/{len(v4b.feature_names)} hybrid_weight=0.75 device={dev}',flush=True);return
 original=RetinalDataset('ddr','test',mode='original',root=a.root);resized=RetinalDataset('ddr','test',mode='coarse',image_size=tuple(cc['settings']['image_size']),root=a.root)
 if len(original)!=225 or len(resized)!=225:raise ValueError('expected official 225-image DDR test split')
 cfg={'version':2,'images':[x['image_id'] for x in original.samples],'coarse_sha256':checkpoint_sha256(cp),'patch_sha256':checkpoint_sha256(pp),'v0_sha256':checkpoint_sha256(a.v0),'v4b_sha256':checkpoint_sha256(a.v4b),'budgets':a.budgets,'random_seeds':a.random_seeds,'alpha':.5,'threshold':.5,'patch_size':256,'stride':128,'overlap_weight':'uniform','patch_batch_size':a.patch_batch_size,'cpu_threads':a.cpu_threads,'warmup_images':a.warmup_images,'hybrid_weight':.75,'device':str(dev),'max_images':a.max_images}
 state=a.output_dir/'progress.json'
 if state.exists():
  old=json.loads(state.read_text());
  if not a.resume or old['config']!=cfg:raise ValueError('resume configuration mismatch')
  done=set(old['done']);session_id=old['session_id']
 else:
  if a.resume:raise FileNotFoundError(state)
  a.output_dir.mkdir(parents=True,exist_ok=True);session_id=uuid.uuid4().hex;atomic(state,{'config':cfg,'done':[],'session_id':session_id});done=set()
 allcfg=configs(v0,v4b,a.budgets,a.random_seeds);limit=a.max_images or len(original);print(f'Starting uncached benchmark: images={limit} configs={len(allcfg)} device={dev} cpu_threads={a.cpu_threads} output={a.output_dir} warmup_images={a.warmup_images}',flush=True)
 for i in range(min(a.warmup_images,len(original))):
  cs,osample=resized[i],original[i];image=osample['image_id'];print(f'Warm-up [{i+1}/{min(a.warmup_images,len(original))}] image={image}',flush=True)
  for name,b,sd,sel in allcfg:
   selector=sel if sd is None else (lambda p,c,s,b,sd=sd:select_random(p,c,s,b,seed(sd,image)))
   infer(coarse,patch,cs,osample,selector,b,256,128,a.patch_batch_size,.5,name=='coarse')
 sync(dev);started=time.perf_counter()
 session_done=0
 for i in range(limit):
  cs,osample=resized[i],original[i];image=osample['image_id']
  if image not in done:
   rows=[]
   for name,b,sd,sel in allcfg:
    selector=sel if sd is None else (lambda p,c,s,b,sd=sd:select_random(p,c,s,b,seed(sd,image)))
    sync(dev);t=time.perf_counter();_out,candidates,selected=infer(coarse,patch,cs,osample,selector,b,256,128,a.patch_batch_size,.5,name=='coarse');sync(dev);latency=time.perf_counter()-t;rows.append({'image_id':image,'configuration':name,'budget':'all' if b is None else b,'random_seed':'' if sd is None else sd,'latency_seconds':latency,'candidate_count':candidates,'selected_patches':selected});del _out
    if a.log_configurations:print(f'  config={name} K={b} latency={latency:.3f}s',flush=True)
   atomic(a.output_dir/'images'/f'{image}.json',{'config':cfg,'rows':rows});done.add(image);atomic(state,{'config':cfg,'done':sorted(done),'session_id':session_id})
   session_done+=1
  if (i+1)%a.progress_every==0 or i+1==limit:
   e=time.perf_counter()-started;avg=e/session_done if session_done else 0;remain=sum(x['image_id'] not in done for x in original.samples[:limit]);print(f'[{len(done)}/{limit}] {100*len(done)/limit:.1f}% image={image} elapsed={e:.1f}s avg_new={avg:.2f}s/image ETA={avg*remain:.0f}s GPU_peak={(torch.cuda.max_memory_allocated(dev)/2**30 if dev.type=="cuda" else 0):.2f}GiB',flush=True)
 rows=[r for f in sorted((a.output_dir/'images').glob('*.json')) for r in json.loads(f.read_text())['rows']];fields=list(rows[0]);
 with (a.output_dir/'per_image_runtime.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 summary=[]
 for key in sorted({(r['configuration'],r['budget'],r['random_seed']) for r in rows}):
  group=[r for r in rows if (r['configuration'],r['budget'],r['random_seed'])==key];x=np.array([r['latency_seconds'] for r in group]);summary.append({'configuration':key[0],'budget':key[1],'random_seed':key[2],'images':len(group),'mean_seconds':float(x.mean()),'median_seconds':float(np.median(x)),'std_seconds':float(x.std()),'p95_seconds':float(np.quantile(x,.95)),'mean_selected_patches':float(np.mean([r['selected_patches'] for r in group]))})
 exhaustive=next(r['mean_seconds'] for r in summary if r['configuration']=='exhaustive')
 for row in summary:row['speedup_vs_exhaustive']=exhaustive/row['mean_seconds']
 with (a.output_dir/'runtime_summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 atomic(a.output_dir/'run.json',{'config':cfg,'timing_session_id':session_id,'hardware':{'gpu':torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'cpu','torch':torch.__version__,'cpu_threads':a.cpu_threads},'completed_images':len(done),'outputs':['per_image_runtime.csv','runtime_summary.csv']});print(f'Completed benchmark: images={len(done)} output={a.output_dir}',flush=True)
if __name__=='__main__':main()
