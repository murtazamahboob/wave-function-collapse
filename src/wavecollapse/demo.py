"""Demo: learn rules from the sample, generate a map, verify it,
and show the honest failure case."""

from __future__ import annotations

import numpy as np

from .render import render_ascii
from .rules import learn_rules, tile_frequencies, verify_grid
from .solver import GenerationFailure, generate
from .stats import frequency_report
from .tiles import sample_grid


def run_demo(seed: int = 7, height: int = 12, width: int = 12) -> str:
    sample = sample_grid()
    rules = learn_rules(sample)
    lines = ["Wave Function Collapse — demo", ""]
    lines.append(f"Sample map ({sample.shape[1]}x{sample.shape[0]}), rules learned from it:")
    lines.append(render_ascii(sample))
    lines.append("")
    result = generate(rules, height, width, seed=seed)
    lines.append(f"Generated map ({width}x{height}, seed {seed}):")
    lines.append(render_ascii(result.grid))
    lines.append("")
    violations = verify_grid(result.grid, rules)
    lines.append(
        f"Verified cell-by-cell against the learned rules: "
        f"{len(violations)} violations "
        f"({result.steps} propagation steps, {result.nodes} search nodes, "
        f"{result.backtracks} backtracks, {result.contradictions} contradictions)"
    )
    lines.append("")
    lines.append("Tile frequencies (generated vs sample):")
    lines.append(frequency_report(result.grid, rules.sample_frequencies))
    lines.append("")
    lines.append("Honest failure — rules learned from a 1x1 sample have no")
    lines.append("allowed neighbours, so a 3x3 map cannot exist:")
    single = np.array([[2]], dtype=np.int64)  # one grass cell, no pairs
    try:
        generate(learn_rules(single), 3, 3, seed=seed)
        lines.append("  unexpected: generation succeeded")
    except GenerationFailure as exc:
        lines.append(f"  failed as expected: {exc}")
    return "\n".join(lines)


def main() -> None:
    print(run_demo())


if __name__ == "__main__":
    main()
