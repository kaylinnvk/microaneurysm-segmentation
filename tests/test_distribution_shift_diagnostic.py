import numpy as np
import pytest
import json
import subprocess
import sys
from pathlib import Path
import torch

from scripts.diagnose_selector_distribution_shift import metrics, rank, spear, summary
from src.diagnostics.cached_analysis import PredictionCache
from src.models.selector import BenefitMLP, FeatureStandardizer, save_selector_checkpoint
from src.selection.expanded_features import feature_names
from src.selection.features import FEATURE_NAMES


def test_tied_ranks_and_constant_scores_are_handled():
    np.testing.assert_allclose(rank([2, 2, 1]), [2.5, 2.5, 1.0])
    assert spear([1, 1, 1], [1, 2, 3]) is None
    assert metrics(np.array([1., 1., 1.]), np.array([1., 0., -1.]))['pooled_spearman'] is None


def test_nonfinite_scores_rejected_and_summary_reports_outliers():
    with pytest.raises(ValueError, match='non-finite'):
        metrics(np.array([0., np.nan]), np.array([0., 1.]))
    report = summary(np.array([0., 0., 0., 100.]))
    assert report['count'] == 4 and report['nonfinite'] == 0


def test_diagnostic_cli_reads_real_cache_and_scores_original_and_expanded(tmp_path):
    cache = PredictionCache(tmp_path / 'cache', {'dataset': 'synthetic', 'patch_size': 2})
    target = torch.tensor([[1., 0.], [0., 0.]])
    cache.save('image_a', {'coarse_probs': torch.zeros(2, 2), 'patch_probs': target,
                            'target': target, 'coordinates': [(0, 0)],
                            'candidate_coordinates': [(0, 0)],
                            'individual_patch_probs': target[None, None].float()})
    names = feature_names('v4c'); npz = tmp_path / 'oof.npz'
    np.savez(npz, features=np.zeros((1, len(names)), np.float32), benefits=np.array([1.], np.float32), valid=np.array([True]), image_ids=np.array(['oof_a']), feature_names=np.array(names))
    checkpoints=[]
    for label, selected in (('v0', FEATURE_NAMES), ('v4a', feature_names('v4a'))):
        model=BenefitMLP(len(selected)); scaler=FeatureStandardizer().fit(torch.randn(4,len(selected))); path=tmp_path/f'{label}.pt'
        save_selector_checkpoint(path,model,scaler,selected,{},{});checkpoints.append(f'{label}={path}')
    output=tmp_path/'out'
    subprocess.run([sys.executable,'scripts/diagnose_selector_distribution_shift.py','--oof-npz',str(npz),'--cache-dir',str(cache.root),'--checkpoints',*checkpoints,'--output-dir',str(output),'--patch-size','2','--max-images','1'],check=True,cwd=Path(__file__).parents[1],capture_output=True,text=True)
    assert (output/'candidate_shards'/'image_a.npz').is_file()
    assert json.loads((output/'summary.json').read_text())['images']==1
