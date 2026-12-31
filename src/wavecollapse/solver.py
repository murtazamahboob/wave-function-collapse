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


def _compatible_mask(rules: Rules, cell_possible: np.ndarray, direction: str) -> np.ndarray:
    """Tiles a neighbour may still take, given the cell's possibilities.

    ``direction`` is where the neighbour sits relative to the cell.
    """
    if direction == "right":
        # neighbour tile b needs some cell tile a with right[a, b].
        return rules.right[cell_possible, :].any(axis=0)
    if direction == "left":
        # neighbour tile a needs some cell tile b with right[a, b].
        return rules.right[:, cell_possible].any(axis=1)
    if direction == "down":
        return rules.down[cell_possible, :].any(axis=0)
    # "up"
    return rules.down[:, cell_possible].any(axis=1)


def _propagate(possible: np.ndarray, rules: Rules, start: tuple) -> tuple:
    """Propagate constraints from ``start`` through the wave.

    Returns ``(ok, steps)``; on failure ``ok`` is False and the
    second value is the (row, col) of the first emptied cell.
    """
    height, width, _ = possible.shape
    steps = 0
    queue: deque = deque([start])
    seen = {start}
    while queue:
        r, c = queue.popleft()
        seen.discard((r, c))
        cell_possible = possible[r, c]
        for dr, dc, direction in _NEIGHBOURS:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            steps += 1
            mask = _compatible_mask(rules, cell_possible, direction)
            neighbour = possible[nr, nc]
            new = neighbour & mask
            if not new.any():
                return False, (nr, nc)
            if not np.array_equal(new, neighbour):
                possible[nr, nc] = new
                if (nr, nc) not in seen:
                    seen.add((nr, nc))
                    queue.append((nr, nc))
    return True, steps


def _lowest_entropy_cell(possible: np.ndarray, rng: random.Random) -> tuple:
    entropy = possible.sum(axis=2)
    # Uncollapsed cells have entropy > 1; collapsed cells have 1.
    candidates = np.argwhere(entropy > 1)
    lowest = int(entropy[candidates[:, 0], candidates[:, 1]].min())
    tied = [tuple(cell) for cell in candidates if entropy[cell[0], cell[1]] == lowest]
    return rng.choice(tied)


def _tile_order(
    possible_tiles: list,
    frequencies: tuple,
    rng: random.Random,
    collapsed_counts: tuple | None = None,
    total_cells: int | None = None,
) -> list:
    """Order candidate tiles, biased toward the sample frequencies
    and steered toward them as the map fills in.

    Exponential race: each tile draws ``rng.random() ** (1 / weight)``
    and the largest key goes first. The weight starts at the sample
    frequency and is then scaled by the tile's remaining quota
    (target count minus cells already collapsed to it), so a tile
    that is already over-represented in the map loses priority and
    an under-represented one gains it. Without the steering, banded
    terrain like this sample drifts badly — e.g. an early water
    collapse can grow into a water region covering most of the map.
    The floor keeps an over-quota tile possible, which the rules
    sometimes require. Deterministic for a seed.
    """
    weights: dict = {}
    for tile in possible_tiles:
        freq = frequencies[tile] if tile < len(frequencies) else 0.0
        weight = max(freq, 0.01)
        if collapsed_counts is not None and total_cells:
            target = freq * total_cells
            count = collapsed_counts[tile] if tile < len(collapsed_counts) else 0
            remaining = target - count
            weight *= max(remaining, 0.5) / max(target, 1.0)
        weights[tile] = max(weight, 0.001)
    total_weight = sum(weights.values())
    normalised = {t: w / total_weight for t, w in weights.items()}

    def key(tile: int) -> float:
        return rng.random() ** (1.0 / normalised[tile])

    return sorted(possible_tiles, key=key, reverse=True)


class _Search:
    def __init__(self, rules: Rules, rng: random.Random, max_nodes: int):
        self.rules = rules
        self.rng = rng
        self.max_nodes = max_nodes
        self.nodes = 0
        self.steps = 0
        self.backtracks = 0
        self.contradictions = 0
        self.last_failure: tuple = (-1, -1)

    def run(self, possible: np.ndarray) -> np.ndarray | None:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            self.last_failure = (-1, -1)
            return None
        entropy = possible.sum(axis=2)
        if bool((entropy == 1).all()):
            return possible.argmax(axis=2).astype(np.int64)
        r, c = _lowest_entropy_cell(possible, self.rng)
        tiles = [int(t) for t in np.flatnonzero(possible[r, c])]
        collapsed = possible.sum(axis=2) == 1
        counts = np.bincount(
            possible.argmax(axis=2)[collapsed],
            minlength=self.rules.tile_count,
        )
        ordered = _tile_order(
            tiles,
            self.rules.sample_frequencies,
            self.rng,
            collapsed_counts=tuple(int(x) for x in counts),
            total_cells=int(possible.shape[0] * possible.shape[1]),
        )
        for tile in ordered:
            trial = possible.copy()
            trial[r, c, :] = False
            trial[r, c, tile] = True
            ok, info = _propagate(trial, self.rules, (r, c))
