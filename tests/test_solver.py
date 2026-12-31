"""Tests for the WFC solver: validity, determinism, frequencies,
backtracking and honest failure."""

import numpy as np
import pytest

from wavecollapse.rules import learn_rules, tile_frequencies, verify_grid
from wavecollapse.solver import GenerationFailure, generate
from wavecollapse.stats import max_frequency_drift
from wavecollapse.tiles import sample_grid


@pytest.fixture(scope="module")
def rules():
    return learn_rules(sample_grid())


def test_generated_maps_satisfy_all_rules(rules):
    for seed in range(5):
        result = generate(rules, 12, 12, seed=seed)
        assert result.grid.shape == (12, 12)
        assert verify_grid(result.grid, rules) == []


def test_same_seed_same_map(rules):
    first = generate(rules, 12, 12, seed=7)
    second = generate(rules, 12, 12, seed=7)
    assert np.array_equal(first.grid, second.grid)
    assert first.steps == second.steps
    assert first.nodes == second.nodes


def test_different_seeds_differ(rules):
    grids = {generate(rules, 12, 12, seed=seed).grid.tobytes() for seed in range(5)}
    assert len(grids) == 5


def test_generated_maps_use_only_known_tiles(rules):
    result = generate(rules, 10, 10, seed=3)
    assert set(np.unique(result.grid)) <= set(range(5))


def test_tile_frequencies_stay_near_the_sample(rules):
    # Worst drift across seeds 0-9 on 12x12 was 0.172 when measured
    # during the build; the 0.20 band leaves headroom without
    # pretending the match is exact.
    for seed in range(10):
        result = generate(rules, 12, 12, seed=seed)
        assert max_frequency_drift(result.grid, rules.sample_frequencies) < 0.20


def test_larger_maps_also_satisfy_rules(rules):
    result = generate(rules, 16, 16, seed=7)
    assert verify_grid(result.grid, rules) == []
    assert max_frequency_drift(result.grid, rules.sample_frequencies) < 0.20


def test_tiny_maps(rules):
    assert generate(rules, 1, 1, seed=0).grid.shape == (1, 1)
    result = generate(rules, 2, 2, seed=0)
    assert verify_grid(result.grid, rules) == []


def test_over_constrained_sample_reports_failure_not_a_loop():
    # A 1x1 sample has no adjacent pairs, so no tile has an allowed
    # neighbour: a 3x3 map cannot exist. Generation must fail fast
    # and say where it died, never loop or emit an invalid map.
    single = np.array([[2]], dtype=np.int64)
    rules = learn_rules(single)
    with pytest.raises(GenerationFailure) as excinfo:
        generate(rules, 3, 3, seed=7)
    assert excinfo.value.row >= 0 and excinfo.value.col >= 0
    assert "contradiction" in str(excinfo.value)


def test_node_budget_failure_is_reported():
    rules = learn_rules(sample_grid())
    with pytest.raises(GenerationFailure) as excinfo:
        generate(rules, 12, 12, seed=7, max_nodes=1)
    assert "node budget" in str(excinfo.value)


def test_invalid_sizes_rejected(rules):
    with pytest.raises(ValueError):
        generate(rules, 0, 12, seed=0)
    with pytest.raises(ValueError):
        generate(rules, 12, 0, seed=0)
    with pytest.raises(ValueError):
        generate(rules, 12, 12, seed=0, max_nodes=0)


def test_backtracking_happens_on_some_seeds(rules):
    # Seed 3 (12x12) needed backtracking during the build; the solver
    # must be able to recover from contradictions, not just succeed
    # on the first try every time.
    result = generate(rules, 12, 12, seed=3)
    assert result.backtracks > 0 or result.contradictions > 0
    assert verify_grid(result.grid, rules) == []


def test_sample_frequencies_are_the_steering_target(rules):
    # The sample's own frequencies: grass most common, water rarest.
    freqs = tile_frequencies(sample_grid())
    assert freqs[2] > freqs[0]
    assert rules.sample_frequencies == tuple(freqs)
