"""Tests for benchmark statistics helpers."""

from benchmarks.common import percentile, summarize_latencies


def test_percentile_basic():
    data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(data, 50) == 5.5
    assert percentile(data, 0) == 1
    assert percentile(data, 100) == 10


def test_summarize_latencies_shape():
    s = summarize_latencies([0.1, 0.2, 0.3])
    assert s["count"] == 3
    assert s["min_s"] == 0.1
    assert s["max_s"] == 0.3
    assert s["p50_s"] == 0.2


def test_summarize_empty():
    s = summarize_latencies([])
    assert s["count"] == 0
    assert s["p95_s"] == 0.0
