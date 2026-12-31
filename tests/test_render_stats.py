"""Tests for ASCII/SVG rendering and frequency statistics."""

import numpy as np

from wavecollapse.render import render_ascii, render_svg
from wavecollapse.rules import learn_rules, tile_frequencies
from wavecollapse.solver import generate
from wavecollapse.stats import frequency_report, frequency_table, max_frequency_drift
from wavecollapse.tiles import TILE_NAMES, sample_grid


def test_ascii_matches_sample_rows():
    ascii_map = render_ascii(sample_grid())
    assert ascii_map.splitlines()[0] == "~~~.,,TT^^"
    assert ascii_map.splitlines()[5] == ",,,TT^^^~~"
    assert len(ascii_map.splitlines()) == 8


def test_ascii_dimensions_match_generated_grid():
    rules = learn_rules(sample_grid())
    result = generate(rules, 6, 9, seed=1)
    lines = render_ascii(result.grid).splitlines()
    assert len(lines) == 6
    assert all(len(line) == 9 for line in lines)


def test_svg_has_one_rect_per_cell_plus_legend():
    grid = np.array([[0, 1], [2, 3]], dtype=np.int64)
    svg = render_svg(grid, cell=10)
    assert svg.count("<rect") == 4 + len(TILE_NAMES)
    assert "#2563eb" in svg  # water
    assert "#eab308" in svg  # sand
    assert svg.startswith("<svg")
    assert svg.strip().endswith("</svg>")


def test_svg_size_scales_with_grid():
    grid = np.zeros((3, 4), dtype=np.int64)
    svg = render_svg(grid, cell=24)
    assert 'width="96"' in svg
    assert 'height="100"' in svg  # 3*24 + 28 legend strip


def test_frequency_table_rows_cover_all_tiles():
    rules = learn_rules(sample_grid())
    result = generate(rules, 12, 12, seed=7)
    rows = frequency_table(result.grid, rules.sample_frequencies)
    assert [row[0] for row in rows] == list(TILE_NAMES)
    for _, sample, generated, diff in rows:
        assert abs(diff - (generated - sample)) < 1e-9


def test_frequency_report_names_tiles_and_percentages():
    rules = learn_rules(sample_grid())
    result = generate(rules, 12, 12, seed=7)
    report = frequency_report(result.grid, rules.sample_frequencies)
    assert "grass" in report and "%" in report


def test_max_drift_is_zero_for_the_sample_itself():
    rules = learn_rules(sample_grid())
    assert max_frequency_drift(sample_grid(), rules.sample_frequencies) == 0.0


def test_frequencies_of_generated_grid_sum_to_one():
    rules = learn_rules(sample_grid())
    result = generate(rules, 12, 12, seed=7)
    assert abs(sum(tile_frequencies(result.grid)) - 1.0) < 1e-9
