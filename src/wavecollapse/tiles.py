"""Tiles and the bundled sample map for Wave Function Collapse.

The terrain is fictional: five tile types, each with a one-character
ASCII symbol and a flat colour used by the SVG renderer. No external
assets — every tile is defined here in code.
"""

from __future__ import annotations

import numpy as np

WATER = 0
SAND = 1
GRASS = 2
FOREST = 3
MOUNTAIN = 4

TILE_NAMES = ("water", "sand", "grass", "forest", "mountain")
TILE_SYMBOLS = ("~", ".", ",", "T", "^")
TILE_COLOURS = ("#2563eb", "#eab308", "#22c55e", "#166534", "#78716c")
TILE_COUNT = 5

# A small hand-made terrain map (10 wide x 8 high). Water on the
# west, a sand beach, grass in the middle, forest patches, a
# mountain ridge in the north-east — and a small pond in the grass
# at the south-east, so water is also seen next to grass and
# mountain: without it, water would be the only tile with a single
# possible left/above neighbour, and one water collapse would flood
# everything up-and-left of it by forced propagation.
SAMPLE_MAP = (
    "~~~.,,TT^^",
    "~~..,,T^^^",
    "~..,,TT^^^",
    "..,,,TTT^^",
    ".,,,TTT^^,",
    ",,,TT^^^~~",
    ",,TT^^,,,,",
    ",TT^^,,,,,",
)

_SYMBOL_TO_TILE = {symbol: i for i, symbol in enumerate(TILE_SYMBOLS)}


def sample_grid() -> np.ndarray:
    """The bundled sample map as an int array of tile ids."""
    rows = [[_SYMBOL_TO_TILE[ch] for ch in row] for row in SAMPLE_MAP]
    return np.array(rows, dtype=np.int64)


def tile_name(tile_id: int) -> str:
    return TILE_NAMES[int(tile_id)]


def tile_symbol(tile_id: int) -> str:
    return TILE_SYMBOLS[int(tile_id)]


def tile_colour(tile_id: int) -> str:
    return TILE_COLOURS[int(tile_id)]
