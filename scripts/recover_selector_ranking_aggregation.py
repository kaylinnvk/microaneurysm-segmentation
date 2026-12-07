"""Rebuild selector rankings only from completed diagnostic artifacts.

This script does not load models or caches and cannot run feature extraction,
segmentation inference, benefit calculation, or training.
"""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
try:  # Supports both ``python scripts/...py`` and module/test imports.
 from diagnose_selector_distribution_shift import SCHEMAS,aggregate_ranking,csvout,spear
except ModuleNotFoundError:
 from scripts.diagnose_selector_distribution_shift import SCHEMAS,aggregate_ranking,csvout,spear

def load_npz(path):
 with np.load(path,allow_pickle=False) as data:return {key:data[key] for key in data.files}
def finite(name,value):
 if not np.isfinite(value).all():raise ValueError(f'{name} contains non-finite values')

def validate_artifacts(output_dir,expected_images=None,expected_ddr_candidates=None):
 state_path=output_dir/'state.json';summary_path=output_dir/'summary.json';shards=output_dir/'candidate_shards'
 if not state_path.is_file() or not summary_path.is_file() or not shards.is_dir():raise FileNotFoundError('state.json, summary.json, and candidate_shards are required')
 state=json.loads(state_path.read_text());summary=json.loads(summary_path.read_text());ids=state.get('done',[]);configured=state.get('config',{}).get('ids',[])
 if not ids or set(ids)!=set(configured) or len(ids)!=len(set(ids)):raise ValueError('state.json done IDs do not exactly match config.ids')
 if expected_images is not None and len(ids)!=expected_images:raise ValueError(f'expected {expected_images} DDR shards, found {len(ids)}')
 if summary.get('images')!=len(ids):raise ValueError('summary.json image count disagrees with state.json')
 paths={p.stem:p for p in shards.glob('*.npz')}
 if set(paths)!=set(ids):raise ValueError('candidate shard filenames do not exactly match completed state IDs')
 pieces=[];score_names=feature_names=None
 for image in ids:
  shard=load_npz(paths[image]);n=len(shard.get('benefits',[]))
  if 'benefits' not in shard or shard.get('coordinates',np.empty((0,))).shape!=(n,2):raise ValueError(f'{image}: invalid benefits or coordinates')
  finite(f'{image}:benefits',shard['benefits'])
  current_scores=sorted(k[7:] for k in shard if k.startswith('scores_'));current_features=sorted(k[9:] for k in shard if k.startswith('features_'))
  if score_names is None:score_names,feature_names=current_scores,current_features
  if current_scores!=score_names or current_features!=feature_names:raise ValueError(f'{image}: inconsistent saved score/feature keys')
  for prefix,names in (('scores_',score_names),('features_',feature_names)):
   for name in names:
    x=shard[prefix+name]
    if x.shape[0]!=n:raise ValueError(f'{image}:{prefix}{name} has wrong candidate count')
    finite(f'{image}:{prefix}{name}',x)
  pieces.append(shard)
 b=np.concatenate([x['benefits'] for x in pieces]).astype(float);image_ids=np.concatenate([np.repeat(image,len(x['benefits'])) for image,x in zip(ids,pieces)])
 if summary.get('cached_candidates')!=len(b):raise ValueError('summary.json DDR candidate count disagrees with shards')
 if expected_ddr_candidates is not None and len(b)!=expected_ddr_candidates:raise ValueError(f'expected {expected_ddr_candidates} DDR candidates, found {len(b)}')
 return {'benefits':b,'image_ids':image_ids,'scores':{n:np.concatenate([x['scores_'+n] for x in pieces]) for n in score_names},'features':{n:np.concatenate([x['features_'+n] for x in pieces]) for n in feature_names},'state':state,'summary':summary}

def load_oof(path,expected_count=None):
 d=load_npz(path)
 if 'benefits' not in d or 'image_ids' not in d:raise ValueError('OOF artifact needs benefits and image_ids')
 b=d['benefits'].astype(float);ids=d['image_ids'];finite('OOF benefits',b)
 if len(b)!=len(ids):raise ValueError('OOF benefits/image_ids length mismatch')
 if expected_count is not None and len(b)!=expected_count:raise ValueError(f'expected {expected_count} OOF candidates, found {len(b)}')
 scores={k[7:]:v.astype(float) for k,v in d.items() if k.startswith('scores_')};features={k[9:]:v.astype(float) for k,v in d.items() if k.startswith('features_')}
 if not scores:raise ValueError('OOF artifact has no saved scores')
 for name,x in {**scores,**features}.items():
  if x.shape[0]!=len(b):raise ValueError(f'OOF {name} candidate count mismatch')
  finite(f'OOF {name}',x)
 return {'benefits':b,'image_ids':ids,'scores':scores,'features':features}

def ranking_rows(scope,data,seed):
 scores={'probability':data['features']['original'][:,0],'uncertainty':data['features']['original'][:,5],**data['scores'],'original_benefit_oracle':data['benefits'],f'random_seed_{seed}':np.random.default_rng(seed).random(len(data['benefits']))}
 return [{'scope':scope,'selector':name,**aggregate_ranking(x,data['benefits'],data['image_ids'])} for name,x in scores.items()]

def correlation_rows(scope,data):
 rows=[];b=data['benefits']
 for schema in ('v4b','v4c'):
  if schema not in data['features']:continue
  for column,name in enumerate(SCHEMAS[schema]):
   x=data['features'][schema][:,column];rows.append({'scope':scope,'schema':schema,'kind':'feature_benefit','name':name,'pearson':None if np.ptp(x)==0 or np.ptp(b)==0 else float(np.corrcoef(x,b)[0,1]),'spearman':spear(x,b)})
  if schema in data['scores']:
   x=data['scores'][schema];rows.append({'scope':scope,'schema':schema,'kind':'score_benefit','name':schema,'pearson':None if np.ptp(x)==0 or np.ptp(b)==0 else float(np.corrcoef(x,b)[0,1]),'spearman':spear(x,b)})
 return rows

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--oof-npz',type=Path);p.add_argument('--seed',type=int,default=2026);p.add_argument('--expected-images',type=int,default=149);p.add_argument('--expected-ddr-candidates',type=int,default=49314);p.add_argument('--expected-oof-candidates',type=int,default=20115);a=p.parse_args()
 out=a.output_dir;ddr=validate_artifacts(out,a.expected_images,a.expected_ddr_candidates);oof=load_oof(a.oof_npz or out/'oof_candidate_arrays.npz',a.expected_oof_candidates)
 if ddr['summary'].get('oof_candidates')!=len(oof['benefits']):raise ValueError('summary.json OOF candidate count disagrees with OOF artifact')
 if set(ddr['scores'])!=set(oof['scores']):raise ValueError('saved OOF and DDR selector score keys differ')
 if 'original' not in ddr['features'] or 'original' not in oof['features']:raise ValueError('original features required for probability/uncertainty baselines')
 csvout(out/'ranking_summary_corrected.csv',ranking_rows('oof_selector_validation',oof,a.seed)+ranking_rows('frozen_ddr_validation',ddr,a.seed))
 csvout(out/'feature_benefit_correlations_corrected.csv',correlation_rows('oof_selector_validation',oof)+correlation_rows('frozen_ddr_validation',ddr))
 report={'recovery':'aggregation_only','original_ranking_preserved':str((out/'ranking_summary.csv').resolve()),'validated':{'images':len(ddr['state']['done']),'ddr_candidates':len(ddr['benefits']),'oof_candidates':len(oof['benefits'])},'seed':a.seed,'outputs':['ranking_summary_corrected.csv','feature_benefit_correlations_corrected.csv']}
 (out/'ranking_recovery_summary.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
