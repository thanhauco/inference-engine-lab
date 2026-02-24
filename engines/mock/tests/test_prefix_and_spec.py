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


def test_prefix_only_credits_full_matching_blocks():
    # Two prompts that diverge inside the first block must NOT share that block.
    kv = PagedKVCache(num_blocks=16, block_size=4)
    cache = PrefixCache(kv)

    a = list(range(8))  # [0,1,2,3, 4,5,6,7]
    ta = kv.new_table()
    kv.append_tokens(ta, len(a))
    cache.insert(a, ta)

    # Shares only the first token, then diverges within block 0 -> no full block match.
    b = [0, 99, 98, 97, 96]
    assert cache.lookup(b).num_tokens == 0


def test_pinned_prefix_survives_request_free():
    # Regression: cached blocks are pinned, so the producing request's free() must
    # not return them to the pool, and used-block count must never go negative.
    kv = PagedKVCache(num_blocks=16, block_size=4)
    cache = PrefixCache(kv)

    prompt = list(range(8))  # 2 full blocks
    table = kv.new_table()
    kv.append_tokens(table, len(prompt))
    cache.insert(prompt, table)
    used_after_insert = kv.used_blocks

    kv.free(table)  # request finishes
    assert kv.used_blocks >= 0
    # Pinned prefix blocks remain held by the cache.
    assert kv.used_blocks == used_after_insert
    # And they are still reusable by a later request.
    assert cache.lookup(prompt).num_tokens == 8


def test_speculative_speedup_increases_with_acceptance():
    low = SpeculativeDecoder(draft_len=4, acceptance=0.1, seed=1)
    high = SpeculativeDecoder(draft_len=4, acceptance=0.95, seed=1)
    n = 256
    low_res = low.run(n)
    high_res = high.run(n)
    assert high.speedup_vs_autoregressive(high_res, n) >= low.speedup_vs_autoregressive(low_res, n)
