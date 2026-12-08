import torch
from src.selection.expanded_features import extract_expanded_patch_features, feature_names
from src.selection.features import extract_patch_features, feature_matrix

def test_original_schema_matches_production():
 x=torch.linspace(0,1,64).reshape(1,8,8); c=[(0,0),(4,4)]
 torch.testing.assert_close(extract_expanded_patch_features(x,c,4,"original"),feature_matrix(extract_patch_features(x,c,4)))

def test_schema_dimensions_and_spatial_morphology():
 a=torch.zeros(1,8,8); b=a.clone(); a[0,1:3,1:3]=.8; b[0,1,1]=b[0,2,2]=.8
 for schema,n in (("original",7),("v4a",10),("v4b",22),("v4c",24)):
  z=extract_expanded_patch_features(a,[(0,0)],8,schema);assert z.shape==(1,n) and len(feature_names(schema))==n and torch.isfinite(z).all()
 za=extract_expanded_patch_features(a,[(0,0)],8,"v4c");zb=extract_expanded_patch_features(b,[(0,0)],8,"v4c")
 assert za[0,10] == 1 and zb[0,10] == 1 # diagonal pixels are 8-connected
 assert za[0,12] == 4 and zb[0,12] == 2

def test_empty_boundary_entropy_and_concentration():
 x=torch.zeros(1,8,8); z=extract_expanded_patch_features(x,[(0,0)],8,"v4c");assert torch.all(z[0,10:]==0)
 x[0,:2,:2]=.5; z=extract_expanded_patch_features(x,[(0,0)],8,"v4c")
 assert z[0,9] == 4/64 and z[0,-2] == 1 and z[0,-1] == 1
