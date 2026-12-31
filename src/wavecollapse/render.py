"""Rendering: ASCII maps and SVG images (no external assets)."""

from __future__ import annotations

import numpy as np

from .tiles import TILE_COLOURS, TILE_NAMES, TILE_SYMBOLS


def render_ascii(grid: np.ndarray) -> str:
    """One character per cell, one row per line."""
    grid = np.asarray(grid, dtype=np.int64)
    return "\n".join(
        "".join(TILE_SYMBOLS[int(tile)] for tile in row) for row in grid
    )


def render_svg(grid: np.ndarray, cell: int = 24) -> str:
    """An SVG image: one coloured rectangle per cell, plus a legend."""
    grid = np.asarray(grid, dtype=np.int64)
    height, width = grid.shape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width * cell}" '
        f'height="{height * cell + 28}" viewBox="0 0 {width * cell} {height * cell + 28}">'
    ]
    for r in range(height):
        for c in range(width):
            colour = TILE_COLOURS[int(grid[r, c])]
            parts.append(
                f'<rect x="{c * cell}" y="{r * cell}" width="{cell}" '
                f'height="{cell}" fill="{colour}" />'
            )
    legend_y = height * cell + 18
    x = 0
    for tile_id, name in enumerate(TILE_NAMES):
        parts.append(
            f'<rect x="{x}" y="{legend_y - 10}" width="12" height="12" '
            f'fill="{TILE_COLOURS[tile_id]}" />'
            f'<text x="{x + 16}" y="{legend_y}" font-family="monospace" '
            f'font-size="12">{name}</text>'
        )
        x += 16 + len(name) * 8 + 18
    parts.append("</svg>")
    return "\n".join(parts)
