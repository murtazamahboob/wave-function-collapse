# Wave Function Collapse from Scratch

Generate tile maps that satisfy rules learned from a small sample —
the Wave Function Collapse algorithm, built from scratch in pure
NumPy + standard library. No model, no API key, no external assets:
the terrain (water, sand, grass, forest, mountain) is five tile
types defined in code, and every rule is learned from one bundled
10×8 fictional sample map.

A pair of tiles may sit next to each
other only if that pairing occurs in the sample. Every generated
map is verified cell-by-cell against those rules before it is
reported — and when no valid map exists, generation fails honestly
and says where it died, instead of emitting a map that breaks a rule.

## Quickstart

```bash
pip install -r requirements.txt
pip install .
wavecollapse sample                                  # the bundled sample map
wavecollapse generate --width 12 --height 12 --seed 7
wavecollapse generate --width 16 --height 16 --seed 3 --svg map.svg
wavecollapse stats --width 12 --height 12 --seed 7   # frequencies vs the sample
wavecollapse demo                                    # the full demo below
```

`python -m wavecollapse` runs the demo. From Python:

```python
from wavecollapse import generate, learn_rules, sample_grid, verify_grid

rules = learn_rules(sample_grid())
result = generate(rules, 12, 12, seed=7)
assert verify_grid(result.grid, rules) == []  # 0 violations
```

## Demo

`python examples/demo.py` (or `wavecollapse demo`):

```text
Wave Function Collapse — demo

Sample map (10x8), rules learned from it:
~~~.,,TT^^
~~..,,T^^^
~..,,TT^^^
..,,,TTT^^
.,,,TTT^^,
,,,TT^^^~~
,,TT^^,,,,
,TT^^,,,,,

Generated map (12x12, seed 7):
~..,,,,,,T^~
~..,,,,TT^,,
~..,,,T^^,,T
...,TTTTTTT^
,,,T^^^^^^^~
TTT^^^^^^^~.
TT^^^^~~~~~.
T^,T^~.,,,,,
TTT^,,,,,,,,
T^^,,,,,,,,,
TT^~~~~~~~~~
T^^~..,,,,,,

Verified cell-by-cell against the learned rules: 0 violations (1765 propagation steps, 93 search nodes, 0 backtracks, 0 contradictions)

Tile frequencies (generated vs sample):
tile       sample  generated   diff
water       10.0%    15.3%    +5.3%
sand        10.0%     9.7%    -0.3%
grass       35.0%    34.7%    -0.3%
forest      21.2%    18.8%    -2.5%
mountain    23.8%    21.5%    -2.2%

Honest failure — rules learned from a 1x1 sample have no
allowed neighbours, so a 3x3 map cannot exist:
  failed as expected: generation failed at cell (1, 1) after 5 steps: every tile choice at a cell led to a contradiction
```

`python examples/benchmark.py` reports deterministic costs (search
nodes, propagation steps, backtracks) and the worst tile-frequency
drift — no wall-clock timings, so it is reproducible:

```text
size      seed  nodes  steps  backtracks  contradictions  violations  max freq drift
8x8      0     51     758    0           0              0           0.041
12x12     7     93     1765   0           0              0           0.053
12x12     42    102    1834   0           0              0           0.038
16x16     7     158    3374   0           0              0           0.022
20x20     3     279    5900   34          35             0           0.028
```

## How it works

- **Tiles** (`src/wavecollapse/tiles.py`) — five tiles with an ASCII
  symbol and an SVG colour each, plus the bundled sample map. The
  sample has water on the west, a sand beach, grass in the middle,
  forest patches, a mountain ridge — and a small pond in the grass
  at the south-east. The pond matters: without it, water is the only
  tile with a single possible left/above neighbour, so one water
  collapse floods everything up-and-left of it by forced
  propagation (measured during the build: a 12×12 seed-7 map came
  out 53% water, drift 0.46). With the pond, every tile has at
  least two possible neighbours in each direction, and drift stays
  under 0.18 across seeds 0–9 at 12×12 and 16×16.
- **Rules** (`src/wavecollapse/rules.py`) — two boolean matrices,
  `right[a, b]` and `down[a, b]`, learned from the sample: a pair is
  allowed only if it occurs there. `verify_grid` checks a finished
  map independently of the solver.
- **Solver** (`src/wavecollapse/solver.py`) — the wave is a NumPy
  boolean array `possible[row, col, tile]`. Each step picks the
  uncollapsed cell with the fewest remaining tiles (lowest entropy,
  ties broken by the seeded RNG), collapses it, and propagates:
  a neighbour keeps only tiles compatible with at least one tile
  still possible in the changed cell. On contradiction the solver
  restores the pre-collapse snapshot and tries the next tile
  (depth-first backtracking, bounded by a node budget, default
  5000). If every choice fails, or the budget runs out, it raises
  `GenerationFailure` with the cell and step — it never returns an
  invalid map, and the final grid is re-verified before it is
  handed back.
- **Frequency steering** (`solver.py`, `_tile_order`) — tiles are
  tried in an exponential-race order weighted by the sample
  frequencies, then steered by each tile's remaining quota (target
  count minus cells already collapsed to it). Without steering,
  banded terrain drifts badly: the first collapse's band can grow
  to cover most of the map. With it, generated frequencies stay
  within 0.20 of the sample's across seeds 0–9 (worst measured
  0.172). The steering is a bias, not a guarantee — frequencies
  are reported honestly in `wavecollapse stats`, never forced.
- **Rendering** (`src/wavecollapse/render.py`) — ASCII maps
  (one character per cell) and SVG maps (one coloured rectangle
  per cell, plus a legend). No external assets.
- **Statistics** (`src/wavecollapse/stats.py`) — per-tile
  frequencies of a generated map against the sample, and the
  maximum drift.

## Tests

```bash
pip install -r requirements.txt
python -m pytest tests -q
```

41 tests, including: rule learning (pairs come only from the
sample, every tile has a neighbour in each direction), the sample
verifying against its own rules, generated maps satisfying 100% of
the rules at 12×12 (seeds 0–4) and 16×16, same-seed determinism
(byte-identical maps and step counts), tile frequencies within
0.20 of the sample across seeds 0–9, the over-constrained 1×1
sample failing fast with a reported cell instead of looping, the
node-budget failure being reported, ASCII/SVG rendering, and CLI
behaviour (including `python -m wavecollapse`).

## Limitations

- Tile adjacency only: the solver learns which pairs may touch,
  never larger patterns — it cannot reproduce, say, a river that
  must run the full width of the map.
- Frequencies are steered, not exact: a generated map's tile
  shares are close to the sample's (within 0.20 in tests), not
  equal to them.
- The search is depth-first with a node budget (default 5000):
  on a very large or very constrained map it can report failure
  even though a valid map exists — the failure then says the
  budget ran out, not that the map is impossible.
- The sample is one fixed fictional terrain. Different samples
  give different rules and different maps; that is the point, but
  it also means a sample with a single tile, or with a tile that
  has no allowed neighbour, cannot generate anything larger than
  1×1 — by design, that fails loudly.
