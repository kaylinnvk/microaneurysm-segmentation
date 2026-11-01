"""Tests for patch selection strategies."""

import pytest
import torch

from src.selection.strategies import (
    select_random,
    select_probability,
    select_uncertainty,
)


@pytest.fixture
def candidates():
    return [(0, 0), (4, 0), (0, 4), (4, 4)]


def test_random_reproducible(candidates):
    probs = torch.zeros((1, 8, 8))

    a = select_random(probs, candidates, 4, 2, seed=42)
    b = select_random(probs, candidates, 4, 2, seed=42)

    assert a == b
    assert len(a) == 2
    assert len(set(a)) == 2


def test_probability_selects_highest(candidates):
    probs = torch.zeros((1, 8, 8))
    probs[:, 4:8, 4:8] = 0.9
    probs[:, 0:4, 0:4] = 0.4

    selected = select_probability(probs, candidates, 4, 1)

    assert selected == [(4, 4)]


def test_uncertainty_selects_ambiguous(candidates):
    probs = torch.full((1, 8, 8), 0.01)
    probs[:, 0:4, 4:8] = 0.5

    selected = select_uncertainty(probs, candidates, 4, 1)

    assert selected == [(4, 0)]


@pytest.mark.parametrize(
    "selector",
    [select_random, select_probability, select_uncertainty],
)
def test_zero_budget(selector, candidates):
    probs = torch.full((1, 8, 8), 0.3)

    assert selector(probs, candidates, 4, 0) == []


@pytest.mark.parametrize(
    "selector",
    [select_random, select_probability, select_uncertainty],
)
def test_budget_larger_than_candidates(selector, candidates):
    probs = torch.full((1, 8, 8), 0.3)

    selected = selector(probs, candidates, 4, 100)

    assert len(selected) == len(candidates)
    assert set(selected) == set(candidates)


def test_invalid_probability_map(candidates):
    probs = torch.full((1, 8, 8), 1.5)

    with pytest.raises(ValueError):
        select_probability(probs, candidates, 4, 1)
