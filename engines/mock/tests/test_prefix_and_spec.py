"""Tests for prefix cache reuse and the speculative simulator."""

from engines.mock.app.paged_kv import PagedKVCache
from engines.mock.app.prefix_cache import PrefixCache
from engines.mock.app.speculative import SpeculativeDecoder


def test_prefix_lookup_hit_and_miss():
    kv = PagedKVCache(num_blocks=16, block_size=4)
    cache = PrefixCache(kv)

    prompt = list(range(10))
    table = kv.new_table()
    kv.append_tokens(table, len(prompt))
    cache.insert(prompt, table)

    # Same prefix should produce a hit covering some leading tokens.
    match = cache.lookup(prompt)
    assert match.num_tokens > 0
    assert cache.hits == 1

    # A totally different prompt is a miss.
    cache.lookup([999, 1000, 1001])
    assert cache.misses == 1


def test_speculative_speedup_increases_with_acceptance():
    low = SpeculativeDecoder(draft_len=4, acceptance=0.1, seed=1)
    high = SpeculativeDecoder(draft_len=4, acceptance=0.95, seed=1)
    n = 256
    low_res = low.run(n)
    high_res = high.run(n)
    assert high.speedup_vs_autoregressive(high_res, n) >= low.speedup_vs_autoregressive(low_res, n)
