"""Cache-only DDR-validation evaluation of rank-normalized V4b/uncertainty hybrids."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from scripts import compare_cached_selectors as cached
from src.diagnostics.cached_analysis import PredictionCache, _as_2d, checkpoint_sha256, weighted_reconstruct, fuse_probabilities
from src.evaluation.metrics import SegmentationMetricsAccumulator
from src.data_processing.patches import extract_patch
from src.models.selector import load_selector_checkpoint
from src.selection.features import binary_entropy

VERSION=1

def percentile_rank(values):
 """Ascending average percentile rank; larger input means higher priority."""
 values=np.asarray(values,float)
 if values.ndim!=1 or not np.isfinite(values).all():raise ValueError('hybrid scores must be finite one-dimensional arrays')
 if len(values)<=1:return np.ones(len(values),float)
 order=np.argsort(values,kind='mergesort');ranks=np.empty(len(values),float);start=0
 while start<len(values):
  end=start+1
  while end<len(values) and values[order[end]]==values[order[start]]:end+=1
  ranks[order[start:end]]=(start+end-1)/2;start=end
 return ranks/(len(values)-1)

def hybrid_order(mlp,uncertainty,weight):
 if not 0<=weight<=1:raise ValueError('hybrid weight must be in [0, 1]')
 score=weight*percentile_rank(mlp)+(1-weight)*percentile_rank(uncertainty)
 # mergesort retains candidate input order for exact composite-score ties.
 return np.argsort(-score,kind='mergesort'),score

def production_order(scores):
 """The exact descending-score/input-index semantics of both production endpoints."""
 return np.asarray(sorted(range(len(scores)),key=lambda i:(-float(scores[i]),i)),dtype=int)

def production_uncertainty_scores(probabilities,coordinates,patch_size):
 entropy=binary_entropy(probabilities)
 return np.asarray([float(extract_patch(entropy,coord,patch_size).mean().item()) for coord in coordinates])

def checkpoint_scores(model,scaler,features):
 with torch.no_grad():return model(scaler.transform(torch.from_numpy(features).float())).detach().cpu().numpy().astype(float)

def first_difference(expected,actual,candidates,expected_scores,actual_scores,weight=None):
 for position,(left,right) in enumerate(zip(expected,actual)):
  if left!=right:
   expected_percentiles=percentile_rank(expected_scores);actual_percentiles=percentile_rank(actual_scores)
   return {'position':position,'expected_index':int(left),'actual_index':int(right),'expected_coordinate':list(candidates[left]),'actual_coordinate':list(candidates[right]),'expected_candidate_expected_score':float(expected_scores[left]),'expected_candidate_actual_score':float(actual_scores[left]),'actual_candidate_expected_score':float(expected_scores[right]),'actual_candidate_actual_score':float(actual_scores[right]),'expected_rank':int(np.flatnonzero(expected==left)[0]),'actual_rank':int(np.flatnonzero(actual==left)[0]),'expected_candidate_expected_percentile':float(expected_percentiles[left]),'expected_candidate_actual_percentile':float(actual_percentiles[left]),'actual_candidate_expected_percentile':float(expected_percentiles[right]),'actual_candidate_actual_percentile':float(actual_percentiles[right])}
 return None

def endpoint_difference(expected,actual,candidates,expected_scores,actual_scores):
 return {'first_difference':first_difference(expected,actual,candidates,expected_scores,actual_scores),
         'top_k_identical':{str(k):bool(np.array_equal(expected[:k],actual[:k])) for k in (5,10,25)}}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def load_scores(score_dir, cache, checkpoint, patch_size):
 state=json.loads((score_dir/'state.json').read_text());config=state.get('config',{});ids=config.get('ids',[])
 if set(state.get('done',[]))!=set(ids) or len(ids)!=len(set(ids)):raise ValueError('score state is incomplete or has inconsistent image IDs')
 if config.get('manifest')!=sha(cache.manifest_path):raise ValueError('score shards were made from a different cache manifest')
 if config.get('patch_size')!=patch_size:raise ValueError('score shard patch size differs')
 expected=config.get('models',{}).get('v4b')
 if not expected or expected!=checkpoint_sha256(checkpoint):raise ValueError('V4b checkpoint SHA-256 does not match saved score provenance')
 out={}
 for image in ids:
  path=score_dir/'candidate_shards'/f'{image}.npz'
  if not path.is_file():raise FileNotFoundError(path)
  with np.load(path,allow_pickle=False) as z:
   required={'coordinates','scores_v4b','features_original','features_v4b'}
   if required-set(z.files):raise ValueError(f'{path}: missing {sorted(required-set(z.files))}')
   coords=np.asarray(z['coordinates'],dtype=np.int32);mlp=np.asarray(z['scores_v4b'],float);features=np.asarray(z['features_original'],float);v4b_features=np.asarray(z['features_v4b'],np.float32)
  record=cache.load(image)
  if record is None:raise ValueError(f'invalid cache record {image}')
  expected_coords=np.asarray(record['candidate_coordinates'],dtype=np.int32)
  if coords.shape!=expected_coords.shape or not np.array_equal(coords,expected_coords):raise ValueError(f'{image}: saved-score coordinates differ from frozen cache candidates')
  if features.ndim!=2 or features.shape[0]!=len(coords) or features.shape[1]<=5 or v4b_features.shape[0]!=len(coords) or mlp.shape!=(len(coords),):raise ValueError(f'{image}: invalid saved score/feature shape')
  if not np.isfinite(mlp).all() or not np.isfinite(features[:,5]).all():raise ValueError(f'{image}: non-finite saved scores')
  out[image]=(mlp,features[:,5],v4b_features)
 return ids,out

def evaluate_image(record,image,scores,args,diagnostics):
 candidates=[tuple(c) for c in record['candidate_coordinates']];saved_mlp,saved_uncertainty,v4b_features=scores[image]
 coarse=torch.as_tensor(record['coarse_probs']);coarse3=coarse.unsqueeze(0) if coarse.ndim==2 else coarse
 production_uncertainty=production_uncertainty_scores(coarse3,candidates,args.patch_size)
 production_mlp=checkpoint_scores(args.v4b_model,args.v4b_scaler,v4b_features)
 uncertainty_endpoint=production_order(production_uncertainty);mlp_endpoint=production_order(production_mlp)
 saved_uncertainty_order=production_order(saved_uncertainty);saved_mlp_order=production_order(saved_mlp)
 diagnostics[image]={'uncertainty_saved_vs_production':endpoint_difference(uncertainty_endpoint,saved_uncertainty_order,candidates,production_uncertainty,saved_uncertainty),'v4b_saved_vs_production':endpoint_difference(mlp_endpoint,saved_mlp_order,candidates,production_mlp,saved_mlp)}
 lookup={tuple(c):i for i,c in enumerate(record['coordinates'])}
 if set(candidates)!=set(lookup):raise ValueError(f'cache coordinates differ for {image}')
 target=_as_2d(record['target']);coarse2=_as_2d(record['coarse_probs']);patches=torch.as_tensor(record['individual_patch_probs'])
 rows=[]
 for weight in args.weights:
  if weight==0:order=uncertainty_endpoint
  elif weight==1:order=mlp_endpoint
  else:order,_=hybrid_order(production_mlp,production_uncertainty,weight)
  ranking=[candidates[i] for i in order]
  if weight==0 and not np.array_equal(order,uncertainty_endpoint):raise AssertionError(f'{image}: w=0 does not reproduce uncertainty ordering')
  if weight==1 and not np.array_equal(order,mlp_endpoint):raise AssertionError(f'{image}: w=1 does not reproduce V4b ordering')
  for budget in args.budgets:
   selected=ranking[:min(budget,len(ranking))];indices=[lookup[c] for c in selected]
   patch,_=weighted_reconstruct(coarse2,patches[indices],selected,args.patch_size,args.overlap_weight)
   diagnostics=cached.coverage_metrics(target,coarse2,selected,args.patch_size,args.threshold)
   accumulator=SegmentationMetricsAccumulator(args.threshold);per=accumulator.update(fuse_probabilities(coarse2,patch,args.alpha),target)
   rows.append({'selector':f'hybrid_w{weight:g}','random_seed':None,'configuration':f'{args.overlap_weight}_a{args.alpha:g}','fusion_alpha':args.alpha,'overlap_weight':args.overlap_weight,'threshold':args.threshold,'requested_budget':budget,'image_id':image,'candidate_count':len(candidates),'actual_selected_patch_count':len(selected),'selected_indices':indices,'accumulator_state':accumulator.state_dict(),**diagnostics,**per})
 return rows

def verify_endpoint(rows,summary,selector,weight,args):
 reference=json.loads(Path(summary).read_text());config=reference.get('configuration',{})
 if config.get('cache_metadata')!=args.cache_metadata or config.get('image_ids')!=args.full_ids:raise ValueError(f'{summary}: cache provenance or image IDs differ')
 if weight==1 and config.get('selector_checkpoint',{}).get('sha256')!=args.checkpoint_sha:raise ValueError(f'{summary}: V4b checkpoint provenance differs')
 wanted=[r for r in reference.get('rows',[]) if r.get('selector')==selector and r.get('fusion_alpha')==args.alpha and r.get('requested_budget') in args.budgets]
 actual=[r for r in rows if r['selector']==f'hybrid_w{weight:g}']
 if len(wanted)!=len(actual):raise AssertionError(f'{summary}: endpoint row count differs')
 fields=('dice','precision','sensitivity','lesion_sensitivity','false_positives_per_image','lesion_coverage','mean_overlap_pixels','overlap_fraction')
 for left,right in zip(sorted(actual,key=lambda x:x['requested_budget']),sorted(wanted,key=lambda x:x['requested_budget'])):
  for field in fields:
   if field not in right:continue  # Older uncertainty reports predate overlap diagnostics.
   if not np.isclose(left[field],right[field],rtol=0,atol=1e-12):raise AssertionError(f'w={weight} does not reproduce {selector} {field} at K={left["requested_budget"]}')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache-dir',type=Path,required=True);p.add_argument('--score-dir',type=Path,required=True);p.add_argument('--v4b-checkpoint',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--uncertainty-summary',type=Path);p.add_argument('--v4b-summary',type=Path);p.add_argument('--patch-size',type=int,default=256);p.add_argument('--weights',type=float,nargs='+',default=[0,.25,.5,.75,1]);p.add_argument('--budgets',type=int,nargs='+',default=[5,10,25]);p.add_argument('--alpha',type=float,default=.5);p.add_argument('--threshold',type=float,default=.5);p.add_argument('--overlap-weight',choices=('uniform','hann'),default='uniform');p.add_argument('--max-images',type=int);p.add_argument('--threads',type=int,default=4);a=p.parse_args()
 if a.output_dir.exists() and any(a.output_dir.iterdir()):raise FileExistsError('output directory must be new');
 if sorted(a.weights)!=[0,.25,.5,.75,1]:raise ValueError('focused experiment requires weights 0, .25, .5, .75, 1')
 if a.budgets!=[5,10,25] or a.alpha!=.5:raise ValueError('focused experiment requires K=5,10,25 and alpha=.5')
 torch.set_num_threads(a.threads);a.output_dir.mkdir(parents=True,exist_ok=True);cache=PredictionCache(a.cache_dir);manifest=json.loads(cache.manifest_path.read_text());cache.metadata=manifest.get('metadata')
 if cache.metadata is None or cache.metadata.get('patch_size')!=a.patch_size:raise ValueError('cache patch-size provenance mismatch')
 full_ids,scores=load_scores(a.score_dir,cache,a.v4b_checkpoint,a.patch_size);cache_ids=cache.image_ids()
 if cache_ids!=full_ids:raise ValueError('frozen cache image IDs differ from saved score provenance')
 a.full_ids=full_ids;a.cache_metadata=cache.metadata;a.checkpoint_sha=checkpoint_sha256(a.v4b_checkpoint);a.v4b_model,a.v4b_scaler,_=load_selector_checkpoint(a.v4b_checkpoint);a.v4b_model.eval();ids=full_ids[:a.max_images] if a.max_images else full_ids
 started=time.perf_counter();all_rows=[];endpoint_diagnostics={}
 for image in ids:
  record=cache.load(image)
  if record is None:raise ValueError(f'invalid cache record {image}')
  all_rows+=evaluate_image(record,image,scores,a,endpoint_diagnostics)
 # Reuse the established aggregation implementation by storing its normal
 # per-image JSON envelope; no cache or source artifact is modified.
 config={'version':VERSION,'cache_metadata':a.cache_metadata,'image_ids':ids,'weights':a.weights,'budgets':a.budgets,'alpha':a.alpha,'v4b_checkpoint_sha256':a.checkpoint_sha}
 for image in ids:
  cached.atomic_json(a.output_dir/'intermediate'/'images'/f'{image}.json',{'configuration':config,'image_id':image,'rows':[r for r in all_rows if r['image_id']==image]})
 rows=cached.aggregate(a.output_dir,config,time.perf_counter()-started);cached.write_csv(a.output_dir/'hybrid_selector_comparison.csv',rows)
 if not a.max_images:
  if not a.uncertainty_summary or not a.v4b_summary:raise ValueError('full run requires --uncertainty-summary and --v4b-summary to verify endpoints')
  verify_endpoint(rows,a.uncertainty_summary,'uncertainty',0,a);verify_endpoint(rows,a.v4b_summary,'learned',1,a)
 cached.atomic_json(a.output_dir/'endpoint_score_diagnostics.json',endpoint_diagnostics)
 cached.atomic_json(a.output_dir/'summary.json',{'configuration':config,'images_completed':len(ids),'cached_analysis_seconds':time.perf_counter()-started,'endpoint_verification':'skipped for smoke run' if a.max_images else 'passed','rows':rows})
if __name__=='__main__':main()
