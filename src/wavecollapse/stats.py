"""Tile-frequency statistics: generated maps vs the sample."""

from __future__ import annotations

import numpy as np

from .rules import tile_frequencies
from .tiles import TILE_COUNT, TILE_NAMES


def frequency_table(grid: np.ndarray, sample_frequencies: tuple) -> list:
    """Per tile: (name, sample %, generated %, difference)."""
    generated = tile_frequencies(grid, TILE_COUNT)
    rows = []
    for tile_id, name in enumerate(TILE_NAMES):
        sample = sample_frequencies[tile_id] if tile_id < len(sample_frequencies) else 0.0
        rows.append((name, sample, generated[tile_id], generated[tile_id] - sample))
    return rows


def frequency_report(grid: np.ndarray, sample_frequencies: tuple) -> str:
    lines = ["tile       sample  generated   diff"]
    for name, sample, generated, diff in frequency_table(grid, sample_frequencies):
        lines.append(f"{name:<10} {sample:6.1%}  {generated:7.1%}  {diff:+7.1%}")
    return "\n".join(lines)


def max_frequency_drift(grid: np.ndarray, sample_frequencies: tuple) -> float:
    """Largest absolute frequency difference across tiles."""
    return max(
        abs(generated - sample)
        for _, sample, generated, _ in frequency_table(grid, sample_frequencies)
    )
