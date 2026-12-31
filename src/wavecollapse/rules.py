"""Adjacency rules learned from a sample map, and verification.

A rule is two boolean matrices over tile pairs:

* ``right[a, b]`` — tile ``a`` may sit immediately left of tile ``b``.
* ``down[a, b]`` — tile ``a`` may sit immediately above tile ``b``.

Left and up adjacency are the same pairs read in reverse, so only
these two directions are stored. A pair is allowed only if it occurs
at least once in the sample map — the solver never invents a
neighbour pairing the sample did not show.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tiles import TILE_COUNT, TILE_NAMES


@dataclass(frozen=True)
class Rules:
    """Adjacency rules learned from one sample map."""

    right: np.ndarray  # shape (tiles, tiles), bool
    down: np.ndarray  # shape (tiles, tiles), bool
    tile_count: int = TILE_COUNT
    sample_frequencies: tuple = ()

    def allowed_right(self, left: int, right_tile: int) -> bool:
        return bool(self.right[int(left), int(right_tile)])

    def allowed_down(self, upper: int, lower: int) -> bool:
        return bool(self.down[int(upper), int(lower)])


def learn_rules(sample: np.ndarray) -> Rules:
    """Learn adjacency rules (and tile frequencies) from a sample grid."""
    sample = np.asarray(sample, dtype=np.int64)
    if sample.ndim != 2:
        raise ValueError("sample must be a 2-D grid of tile ids")
    n = int(sample.max()) + 1 if sample.size else 0
    n = max(n, TILE_COUNT)
    right = np.zeros((n, n), dtype=bool)
    down = np.zeros((n, n), dtype=bool)
    height, width = sample.shape
    for r in range(height):
        for c in range(width):
            tile = int(sample[r, c])
            if c + 1 < width:
                right[tile, int(sample[r, c + 1])] = True
            if r + 1 < height:
                down[tile, int(sample[r + 1, c])] = True
    counts = np.bincount(sample.ravel(), minlength=n).astype(float)
    frequencies = tuple((counts / counts.sum()).tolist()) if counts.sum() else tuple(0.0 for _ in range(n))
    return Rules(right=right, down=down, tile_count=n, sample_frequencies=frequencies)


@dataclass(frozen=True)
class Violation:
    row: int
    col: int
    direction: str  # "right" or "down"
    first: int
    second: int

    def __str__(self) -> str:
        return (
            f"({self.row}, {self.col}) {self.direction}: "
            f"{TILE_NAMES[self.first]} next to {TILE_NAMES[self.second]}"
        )


def verify_grid(grid: np.ndarray, rules: Rules) -> list:
    """Check every adjacent pair against the rules, independently of
    the solver. Returns the list of violations (empty means valid)."""
    grid = np.asarray(grid, dtype=np.int64)
    violations: list = []
    height, width = grid.shape
    for r in range(height):
        for c in range(width):
            tile = int(grid[r, c])
            if c + 1 < width and not rules.allowed_right(tile, int(grid[r, c + 1])):
                violations.append(Violation(r, c, "right", tile, int(grid[r, c + 1])))
            if r + 1 < height and not rules.allowed_down(tile, int(grid[r + 1, c])):
                violations.append(Violation(r, c, "down", tile, int(grid[r + 1, c])))
    return violations


def tile_frequencies(grid: np.ndarray, tile_count: int = TILE_COUNT) -> tuple:
    """Fraction of cells occupied by each tile id."""
    grid = np.asarray(grid, dtype=np.int64)
    counts = np.bincount(grid.ravel(), minlength=tile_count).astype(float)
    total = counts.sum()
    if total == 0:
        return tuple(0.0 for _ in range(tile_count))
    return tuple((counts / total).tolist())
