"""Tests for tiles and the bundled sample map."""

import numpy as np

from wavecollapse.tiles import (
    SAMPLE_MAP,
    TILE_COLOURS,
    TILE_COUNT,
    TILE_NAMES,
    TILE_SYMBOLS,
    sample_grid,
    tile_colour,
    tile_name,
    tile_symbol,
)


def test_sample_is_rectangular():
    widths = {len(row) for row in SAMPLE_MAP}
    assert widths == {10}
    assert len(SAMPLE_MAP) == 8


def test_sample_uses_only_known_symbols():
    grid = sample_grid()
    assert grid.shape == (8, 10)
    assert set(np.unique(grid)) <= set(range(TILE_COUNT))


def test_all_five_tiles_appear_in_sample():
    grid = sample_grid()
    assert set(np.unique(grid)) == set(range(TILE_COUNT))


def test_tile_names_symbols_colours_unique():
    assert len(set(TILE_NAMES)) == TILE_COUNT
    assert len(set(TILE_SYMBOLS)) == TILE_COUNT
    assert len(set(TILE_COLOURS)) == TILE_COUNT
    assert all(colour.startswith("#") and len(colour) == 7 for colour in TILE_COLOURS)


def test_tile_accessors():
    assert tile_name(0) == "water"
    assert tile_symbol(1) == "."
    assert tile_colour(4) == "#78716c"


def test_sample_contains_a_pond():
    # The pond (water surrounded by grass/mountain, not just the
    # western water) is what stops one water collapse from flooding
    # the map by forced propagation — see tiles.py.
    grid = sample_grid()
    assert grid[5, 8] == 0 and grid[5, 9] == 0  # water
    assert grid[4, 9] == 2  # grass above the pond
