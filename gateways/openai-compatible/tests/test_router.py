"""Tests for the gateway router and load balancer.

The gateway directory name contains a hyphen, so it is not importable as a normal
package. ``conftest.py`` puts the gateway root on ``sys.path`` so we can import the
``app`` package directly here.
"""

import json
import sys


def _fresh_router(monkeypatch, engines, strategy=None):
    monkeypatch.setenv("ENGINES", json.dumps(engines))
    if strategy:
        monkeypatch.setenv("LB_STRATEGY", strategy)
    # Re-import cleanly so env vars are re-read.
    for mod in list(sys.modules):
        if mod == "app" or mod.startswith("app."):
            del sys.modules[mod]
    from app.router import Router

    return Router()


def test_default_and_alias_resolution(monkeypatch):
    r = _fresh_router(monkeypatch, {"m": ["http://a:9000"]})
    assert r.resolve_model("m") == "m"
    assert r.resolve_model("unknown") == "m"  # falls back to default


def test_least_loaded_picks_lower_inflight(monkeypatch):
    r = _fresh_router(monkeypatch, {"m": ["http://a:9000", "http://b:9000"]})
    pool = r.pools["m"]
    pool.replicas[0].inflight = 5
    pool.replicas[1].inflight = 1
    _, replica = r.pick_replica("m")
    assert replica.base_url == "http://b:9000"


def test_round_robin_strategy(monkeypatch):
    r = _fresh_router(monkeypatch, {"m": ["http://a:9000", "http://b:9000"]}, strategy="round_robin")
    picks = {r.pick_replica("m")[1].base_url for _ in range(4)}
    assert picks == {"http://a:9000", "http://b:9000"}
