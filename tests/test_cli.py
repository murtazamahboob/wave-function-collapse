"""Tests for the ``wavecollapse`` CLI."""

import subprocess
import sys

import pytest

from wavecollapse.cli import main


def test_cli_sample_prints_the_sample_map():
    assert main(["sample"]) == 0


def test_cli_demo_prints_sample_and_generated_map(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "Sample map" in out
    assert "Generated map" in out
    assert "0 violations" in out
    assert "failed as expected" in out


def test_cli_generate_is_deterministic(capsys):
    assert main(["generate", "--width", "8", "--height", "8", "--seed", "5"]) == 0
    first = capsys.readouterr().out
    assert main(["generate", "--width", "8", "--height", "8", "--seed", "5"]) == 0
    second = capsys.readouterr().out
    assert first == second
    assert "0 rule violations" in first


def test_cli_generate_writes_svg(tmp_path):
    svg_path = tmp_path / "map.svg"
    assert main(["generate", "--width", "6", "--height", "6", "--seed", "2",
                 "--svg", str(svg_path)]) == 0
    assert svg_path.exists()
    assert svg_path.read_text(encoding="utf-8").startswith("<svg")


def test_cli_stats_prints_frequencies(capsys):
    assert main(["stats", "--width", "8", "--height", "8", "--seed", "5"]) == 0
    out = capsys.readouterr().out
    assert "grass" in out and "%" in out


def test_cli_rejects_zero_size():
    assert main(["generate", "--width", "0", "--height", "8"]) == 2


def test_cli_module_runs_as_script():
    proc = subprocess.run(
        [sys.executable, "-m", "wavecollapse"],
        cwd=".",
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
        timeout=60,
    )
    assert proc.returncode == 0
    assert "Generated map" in proc.stdout
