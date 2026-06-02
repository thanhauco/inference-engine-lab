# Prefix Caching

## Why it matters

If 100 requests share the same long system prompt, recomputing its KV every time is
pure waste. Prefix caching stores the KV of common prefixes (keyed by token
sequence) so a new request reuses them and only prefills its unique suffix. For
multi-turn chat and shared system prompts this is a large TTFT win.

## Radix/trie of token sequences

```
                     (root)
                       |
              "You are a ..."   <- shared system prompt S (KV computed ONCE)
               refcount = 3
          ┌────────────┼────────────┐
   "...summarize"  "...translate"  "...code"
      req#1           req#2          req#3
   (only the unique suffix is prefilled)
```

- **hit**  → skip prefill of S, jump to the suffix → big TTFT win
- **miss** → prefill, then insert into the tree for the next caller
- **evict**→ refcount hits 0 and memory is needed → drop the node's blocks

## Correctness notes (learned in this repo)

1. **Pin cached blocks.** When the request that produced a prefix finishes, its
   `free()` must not return cached blocks to the pool — the cache still references
   them. The mock pins blocks on insert and unpins on eviction.
2. **Credit whole blocks only.** A block is reusable only if *every* token in it
   matches. Crediting a block from just its first token falsely reports hits for
   prompts that diverge mid-block.

Both bugs were caught by the prefix-cache benchmark showing a speedup < 1 and a
negative `kv_blocks_used`; see the regression tests.

## In this repo

- [`engines/mock/app/prefix_cache.py`](../engines/mock/app/prefix_cache.py)
- Benchmark: `python -m benchmarks.prefix_cache` → reports `ttft_speedup_x`
- Metric: `mock_engine_prefix_hit_ratio`

## See also

- [PagedAttention internals](paged-attention.md) · [KV cache architecture](kv-cache.md)
