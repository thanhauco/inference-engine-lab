"""Tests for control-plane service modules."""

import time

from services.prompt_cache.cache import PromptCache, SemanticCache
from services.rate_limiter.limiter import RateLimiter
from services.token_accounting.accounting import PriceTable, TokenAccounting


def test_rate_limiter_blocks_then_refills():
    rl = RateLimiter(capacity=2, refill_per_sec=100)
    assert rl.allow("t1") is True
    assert rl.allow("t1") is True
    assert rl.allow("t1") is False  # bucket empty
    time.sleep(0.05)  # refill 100/s -> ~5 tokens
    assert rl.allow("t1") is True


def test_rate_limiter_isolated_per_key():
    rl = RateLimiter(capacity=1, refill_per_sec=0)
    assert rl.allow("a") is True
    assert rl.allow("a") is False
    assert rl.allow("b") is True  # separate bucket


def test_prompt_cache_exact_hit_and_lru():
    c = PromptCache(max_size=2, ttl_seconds=100)
    assert c.get("m", "hello") is None
    c.put("m", "hello", "world")
    assert c.get("m", "hello") == "world"
    assert c.hits == 1

    c.put("m", "a", "1")
    c.put("m", "b", "2")  # evicts "hello" (LRU, since a/b newer)
    assert c.get("m", "hello") is None


def test_prompt_cache_ttl_expiry():
    c = PromptCache(max_size=8, ttl_seconds=0.01)
    c.put("m", "k", "v")
    time.sleep(0.02)
    assert c.get("m", "k") is None


def test_semantic_cache_similarity():
    # toy embedding: bag-of-words over a tiny vocab
    vocab = ["cat", "dog", "fast", "slow", "car"]

    def embed(text: str) -> list[float]:
        toks = text.lower().split()
        return [float(toks.count(w)) for w in vocab]

    sc = SemanticCache(embed=embed, threshold=0.9)
    sc.put("the fast car", "vroom")
    # near-identical prompt should hit
    assert sc.get("the fast car") == "vroom"
    # unrelated prompt should miss
    assert sc.get("the slow dog") is None


def test_token_accounting_cost():
    acct = TokenAccounting(prices={"m": PriceTable(prompt_per_1k=1.0, completion_per_1k=2.0)})
    acct.record("tenantA", "m", prompt_tokens=1000, completion_tokens=500)
    assert acct.usage("tenantA").total_tokens == 1500
    # 1000/1k * 1.0 + 500/1k * 2.0 = 1.0 + 1.0 = 2.0
    assert abs(acct.cost("tenantA", "m") - 2.0) < 1e-9
    assert acct.report()["tenantA"]["requests"] == 1
