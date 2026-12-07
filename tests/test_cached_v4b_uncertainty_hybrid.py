import numpy as np

from scripts.evaluate_cached_v4b_uncertainty_hybrid import hybrid_order, percentile_rank, production_order


def test_percentile_rank_is_high_priority_for_high_values_and_averages_ties():
    np.testing.assert_allclose(percentile_rank([1, 2, 2, 4]), [0, .5, .5, 1])


def test_hybrid_endpoints_reproduce_their_input_orderings_with_stable_ties():
    mlp = np.array([.4, .9, .9, .1])
    uncertainty = np.array([.8, .2, .8, .1])
    # Mergesort keeps candidate input order for equal scores (indices 1 then 2,
    # and 0 then 2 respectively), which is the selector tie contract.
    assert hybrid_order(mlp, uncertainty, 1)[0].tolist() == [1, 2, 0, 3]
    assert hybrid_order(mlp, uncertainty, 0)[0].tolist() == [0, 2, 1, 3]


def test_production_endpoint_order_preserves_near_equal_float_scores_and_ties():
    # The scores differ by one float32 ULP; do not coalesce them into a tie.
    near = np.array([np.float32(0.5), np.nextafter(np.float32(.5), np.float32(1)), np.float32(.5)])
    assert production_order(near).tolist() == [1, 0, 2]


def test_hybrid_midpoint_combines_within_image_ranks_not_raw_score_scale():
    order, score = hybrid_order(np.array([1000., 2., 1.]), np.array([.1, .9, .8]), .5)
    assert order.tolist() == [1, 0, 2]
    np.testing.assert_allclose(score, [.5, .75, .25])
