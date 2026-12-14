"""CPU regression checks for timeline overlap accounting."""

import importlib.util
from pathlib import Path

import pytest


def module():
    path = (
        Path(__file__).resolve().parents[2]
        / "reproduction/analysis/analyze_nsight_sqlite.py"
    )
    spec = importlib.util.spec_from_file_location("nsight_analysis", path)
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_union_does_not_double_count_nested_or_touching_intervals():
    m = module()
    assert m.union([(4, 6), (1, 5), (2, 3), (6, 7), (9, 9)]) == [(1, 7)]
    assert m.duration([(0, 2_000_000_000), (1_000_000_000, 3_000_000_000)]) == 3


def test_overlap_handles_multiple_streams_and_disjoint_ranges():
    m = module()
    a = [(0, 4), (2, 6), (10, 12)]
    b = [(3, 5), (4, 11)]
    assert m.overlap(a, b) == pytest.approx(4e-9)
    assert m.overlap(a, b) == m.overlap(b, a)


def test_empty_and_touching_intervals_have_no_overlap():
    m = module()
    assert m.overlap([], [(1, 3)]) == 0
    assert m.overlap([(0, 2)], [(2, 4)]) == 0
