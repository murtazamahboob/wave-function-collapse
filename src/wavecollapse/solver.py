"""Wave Function Collapse solver, from scratch.

The wave is a NumPy boolean array ``possible[row, col, tile]``.
Generation is entropy-guided collapse plus constraint propagation,
with depth-first backtracking on contradiction:

1. Pick the uncollapsed cell with the fewest remaining tiles
   (lowest entropy); ties are broken by the seeded RNG.
2. Collapse it to one tile, trying tiles in an order biased toward
   the sample's tile frequencies (exponential race on the seeded RNG)
   and steered by each tile's remaining quota, so the finished map's
   tile frequencies stay near the sample's instead of drifting into
   one band of terrain.
3. Propagate: a neighbour keeps only tiles compatible with at least
   one tile still possible in the changed cell. Repeat until fixed.
4. If a cell ever runs out of tiles, that is a contradiction: restore
   the snapshot taken before the collapse and try the next tile.
5. If every tile choice at a cell fails, or the node budget runs out,
   generation fails honestly — it reports the cell and step where it
   died instead of emitting a map that breaks a rule.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass

import numpy as np

from .rules import Rules, verify_grid

# (row offset, col offset, direction from the neighbour back to the
# changed cell): "right" means the neighbour is right of the cell,
# so the pair (cell tile, neighbour tile) must be in rules.right, etc.
_NEIGHBOURS = (
    (0, 1, "right"),   # neighbour to the right
    (0, -1, "left"),   # neighbour to the left
    (1, 0, "down"),    # neighbour below
    (-1, 0, "up"),     # neighbour above
)


@dataclass
class GenerationResult:
    grid: np.ndarray
    seed: int
    steps: int
    nodes: int
    backtracks: int
    contradictions: int

    @property
    def height(self) -> int:
        return int(self.grid.shape[0])

    @property
    def width(self) -> int:
        return int(self.grid.shape[1])


@dataclass
class GenerationFailure(Exception):
    """Raised when no valid map could be generated."""

    row: int
    col: int
    step: int
    reason: str

    def __str__(self) -> str:
        return (
            f"generation failed at cell ({self.row}, {self.col}) "
            f"after {self.step} steps: {self.reason}"
        )
