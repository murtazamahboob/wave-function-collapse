"""Benchmark: generate maps at several sizes and seeds and report
deterministic costs (search nodes, propagation steps, backtracks)
plus the worst tile-frequency drift from the sample. No wall-clock
timings, so the output is reproducible run to run.
"""

from wavecollapse.rules import learn_rules, verify_grid
from wavecollapse.solver import generate
from wavecollapse.stats import max_frequency_drift
from wavecollapse.tiles import sample_grid

CASES = [
    (8, 8, 0),
    (12, 12, 7),
    (12, 12, 42),
    (16, 16, 7),
    (20, 20, 3),
]


def main() -> None:
    rules = learn_rules(sample_grid())
    print("size      seed  nodes  steps  backtracks  contradictions  violations  max freq drift")
    for height, width, seed in CASES:
        result = generate(rules, height, width, seed=seed)
        drift = max_frequency_drift(result.grid, rules.sample_frequencies)
        print(
            f"{width}x{height:<6} {seed:<5} {result.nodes:<6} {result.steps:<6} "
            f"{result.backtracks:<11} {result.contradictions:<14} "
            f"{len(verify_grid(result.grid, rules)):<11} {drift:.3f}"
        )


if __name__ == "__main__":
    main()
