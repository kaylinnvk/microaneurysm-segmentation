"""Versioned coarse-only spatial feature schemas for future selector studies."""
from __future__ import annotations
from collections.abc import Sequence
import cv2
import torch
from src.selection.features import FEATURE_NAMES, _binary_entropy, _patch_quantile, validate_probability_map

STAT_NAMES=("prob_p95","prob_p99","entropy_fraction_gt_0.6")
MORPH_NAMES=tuple(f"{name}_t{threshold:g}" for threshold in (.3,.5,.7) for name in ("component_count","component_area_mean","component_area_max","component_count_area_le_64"))
SPATIAL_NAMES=("high_probability_grid4_concentration","high_entropy_grid4_concentration")
SCHEMAS={"original":FEATURE_NAMES,"v4a":FEATURE_NAMES+STAT_NAMES,"v4b":FEATURE_NAMES+STAT_NAMES+MORPH_NAMES,"v4c":FEATURE_NAMES+STAT_NAMES+MORPH_NAMES+SPATIAL_NAMES}

def feature_names(schema: str="v4c")->tuple[str,...]:
    if schema not in SCHEMAS: raise ValueError(f"unknown feature schema: {schema}")
    return SCHEMAS[schema]

def _morphology(patch: torch.Tensor, threshold: float)->list[float]:
    count, _, stats, _=cv2.connectedComponentsWithStats((patch.cpu().numpy()>=threshold).astype("uint8"),connectivity=8)
    areas=stats[1:,cv2.CC_STAT_AREA].astype(float)
    return [float(len(areas)),float(areas.mean()) if len(areas) else 0.,float(areas.max()) if len(areas) else 0.,float((areas<=64).sum())]

def _concentration(mask: torch.Tensor)->float:
    total=int(mask.sum())
    if not total:return 0.
    height,width=mask.shape; cells=[]
    for y in range(4):
      for x in range(4): cells.append(int(mask[y*height//4:(y+1)*height//4,x*width//4:(x+1)*width//4].sum()))
    return max(cells)/total

def extract_expanded_patch_features(probabilities: torch.Tensor, coordinates: Sequence[tuple[int,int]], patch_size:int, schema:str="v4c")->torch.Tensor:
    """Return ordered [N,F] coarse-only features; components are patch-local."""
    probabilities=validate_probability_map(probabilities); names=feature_names(schema)
    if patch_size<=0: raise ValueError("patch_size must be positive")
    entropy=_binary_entropy(probabilities); values=[]
    for x,y in coordinates:
      patch=probabilities[0,y:y+patch_size,x:x+patch_size]; ent=entropy[0,y:y+patch_size,x:x+patch_size]
      if tuple(patch.shape)!=(patch_size,patch_size):raise ValueError("candidate patch is outside probability map")
      flat=patch.flatten(); row=[float(flat.max()),float(flat.mean()),float(flat.std(unbiased=False)),float(_patch_quantile(flat[None],.9)[0]),float((patch>.5).float().mean()),float(ent.mean()),float(ent.max())]
      if schema!="original": row += [float(_patch_quantile(flat[None],.95)[0]),float(_patch_quantile(flat[None],.99)[0]),float((ent>.6).float().mean())]
      if schema in ("v4b","v4c"):
       for threshold in (.3,.5,.7):row += _morphology(patch,threshold)
      if schema=="v4c":row += [_concentration(patch>=.5),_concentration(ent>.6)]
      values.append(row)
    result=torch.tensor(values,dtype=probabilities.dtype,device=probabilities.device) if values else torch.empty((0,len(names)),dtype=probabilities.dtype,device=probabilities.device)
    if result.shape[1]!=len(names) or not torch.isfinite(result).all():raise ValueError("invalid expanded feature matrix")
    return result
