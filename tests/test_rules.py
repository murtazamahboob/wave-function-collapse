"""Tests for rule learning and independent verification."""

import numpy as np

from wavecollapse.rules import (
    Violation,
    learn_rules,
    tile_frequencies,
    verify_grid,
)
from wavecollapse.tiles import sample_grid


def test_learned_pairs_come_only_from_the_sample():
    rules = learn_rules(sample_grid())
    # Water sits left of water and sand in the sample, never of grass.
    assert rules.allowed_right(0, 0)
    assert rules.allowed_right(0, 1)
    assert not rules.allowed_right(0, 2)
    # Grass sits left of grass and forest, never of water.
    assert rules.allowed_right(2, 2)
    assert rules.allowed_right(2, 3)
    assert not rules.allowed_right(2, 0)
    # Mountain sits below forest and mountain.
    assert rules.allowed_down(3, 4)
    assert rules.allowed_down(4, 4)


def test_pond_adds_water_next_to_grass_and_mountain():
    rules = learn_rules(sample_grid())
    assert rules.allowed_right(4, 0)  # mountain left of pond water
    assert rules.allowed_down(2, 0)  # grass above pond water
    assert rules.allowed_down(0, 2)  # pond water above grass


def test_every_tile_has_a_neighbour_in_each_direction():
    # No tile is a dead end: each has at least one allowed right and
    # one allowed down neighbour, and at least one tile that may sit
    # to its left / above it.
    rules = learn_rules(sample_grid())
    for tile in range(5):
        assert rules.right[tile].any()
        assert rules.down[tile].any()
        assert rules.right[:, tile].any()
        assert rules.down[:, tile].any()


def test_sample_verifies_against_its_own_rules():
    rules = learn_rules(sample_grid())
    assert verify_grid(sample_grid(), rules) == []


def test_verify_catches_a_tampered_pair():
    rules = learn_rules(sample_grid())
    grid = sample_grid().copy()
    # Top-left corner is water; put mountain next to it on the right
    # (water is never left of mountain in the sample).
    grid[0, 1] = 4
    violations = verify_grid(grid, rules)
    assert violations
    assert violations[0].direction == "right"
    assert violations[0].first == 0 and violations[0].second == 4


def test_frequencies_sum_to_one():
    freqs = tile_frequencies(sample_grid())
    assert len(freqs) == 5
    assert abs(sum(freqs) - 1.0) < 1e-9
    # Grass is the most common tile in the sample.
    assert freqs[2] == max(freqs)


def test_learn_rules_rejects_non_2d():
    import pytest

    with pytest.raises(ValueError):
        learn_rules(np.array([0, 1, 2]))


def test_violation_str_names_tiles():
    text = str(Violation(1, 2, "right", 0, 4))
    assert "water" in text and "mountain" in text
