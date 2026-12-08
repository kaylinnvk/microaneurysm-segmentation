import numpy as np
import pytest
import json
import subprocess
import sys
from pathlib import Path
import torch

from scripts.diagnose_selector_distribution_shift import aggregate_ranking, metrics, rank, spear, summary
from src.diagnostics.cached_analysis import PredictionCache
from src.models.selector import BenefitMLP, FeatureStandardizer, save_selector_checkpoint
from src.selection.expanded_features import feature_names
from src.selection.features import FEATURE_NAMES


def test_tied_ranks_and_constant_scores_are_handled():
    np.testing.assert_allclose(rank([2, 2, 1]), [2.5, 2.5, 1.0])
    assert spear([1, 1, 1], [1, 2, 3]) is None
    assert metrics(np.array([1., 1., 1.]), np.array([1., 0., -1.]))['pooled_spearman'] is None


def test_aggregate_ranking_uses_every_image_with_unequal_counts_and_stable_ties():
    # Image a's stable tie deliberately selects its first two candidates. Image
    # b has three times as many candidates, but must still have equal weight.
    scores = np.array([1., 1., 0., 9., 8., 7., 6., 5., 4.])
    benefits = np.array([1., -1., -1., 0., 0., 0., 0., 0., 0.])
    ids = np.array(['a', 'a', 'a', 'b', 'b', 'b', 'b', 'b', 'b'])
    actual = aggregate_ranking(scores, benefits, ids)
    assert actual['images'] == 2 and actual['candidates'] == 9
    assert actual['benefit_at_5'] == pytest.approx(-1 / 6)  # (-1/3 + 0) / 2
    assert actual['positive_rate_at_5'] == pytest.approx(1 / 6)
    assert actual['negative_rate_at_5'] == pytest.approx(1 / 3)
    # The first image has tied (constant) scores, so it is excluded from the
    # mean image Spearman but counted explicitly rather than silently dropped.
    assert actual['undefined_image_spearman'] == 1


def test_aggregate_ranking_cannot_return_last_image_only():
    scores = np.array([3., 2., 1., 3., 2., 1.])
    benefits = np.array([9., 0., 0., -3., 0., 0.])
    actual = aggregate_ranking(scores, benefits, np.array(['first'] * 3 + ['last'] * 3))
    assert actual['benefit_at_5'] == pytest.approx(1.0)  # mean(3.0, -1.0)
    assert actual['benefit_at_5'] != pytest.approx(-1.0)


def test_saved_oof_reference_ranking_matches_independent_recomputation():
    path = Path(__file__).parents[1] / 'outputs/selector/combined_shift_v0_v4/oof_candidate_arrays.npz'
    if not path.exists():
        pytest.skip('completed diagnostic artifacts are not present')
    with np.load(path, allow_pickle=False) as data:
        benefits, ids = data['benefits'], data['image_ids']
        expected = {'probability': (.0947, .0605, .0337), 'uncertainty': (.1526, .1355, .0763),
                    'v0': (.3368, .2316, .1758), 'v1': (.3737, .2842, .1716),
                    'v2': (.3711, .2671, .1737), 'v3': (.3395, .2671, .1674),
                    'v4a': (.3711, .3000, .1753), 'v4b': (.4974, .3776, .1774),
                    'v4c': (.4816, .3724, .1816), 'original_benefit_oracle': (1.1789, .9474, .5521)}
        for selector, reference in expected.items():
            scores = (data['features_original'][:, 0] if selector == 'probability' else
                      data['features_original'][:, 5] if selector == 'uncertainty' else
                      benefits if selector == 'original_benefit_oracle' else data[f'scores_{selector}'])
            result = aggregate_ranking(scores, benefits, ids)
            assert tuple(result[f'benefit_at_{k}'] for k in (5, 10, 25)) == pytest.approx(reference, abs=5e-5)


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
