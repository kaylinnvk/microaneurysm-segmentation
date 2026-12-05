import numpy as np
import pytest

from scripts.diagnose_selector_distribution_shift import metrics, rank, spear, summary


def test_tied_ranks_and_constant_scores_are_handled():
    np.testing.assert_allclose(rank([2, 2, 1]), [2.5, 2.5, 1.0])
    assert spear([1, 1, 1], [1, 2, 3]) is None
    assert metrics(np.array([1., 1., 1.]), np.array([1., 0., -1.]))['pooled_spearman'] is None


def test_nonfinite_scores_rejected_and_summary_reports_outliers():
    with pytest.raises(ValueError, match='non-finite'):
        metrics(np.array([0., np.nan]), np.array([0., 1.]))
    report = summary(np.array([0., 0., 0., 100.]))
    assert report['count'] == 4 and report['nonfinite'] == 0
