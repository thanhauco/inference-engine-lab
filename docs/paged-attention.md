# PagedAttention Internals

## Why it matters

PagedAttention (vLLM's headline innovation) manages the KV cache like **OS virtual
memory**: fixed-size blocks (pages) handed out on demand, with a per-sequence block
table mapping logical token positions to physical blocks. It eliminates the internal
fragmentation of contiguous pre-allocation, which is what lets engines run much
larger batches on the same HBM.

## Block tables

```
 Request A tokens: [t0 t1 t2 t3 | t4 t5 t6 t7 | t8 ..]
                        page0         page1     page2

 A.block_table = [B0, B3, B5]   (physical blocks, non-contiguous)
 B.block_table = [B1, B4]
 C.block_table = [B2]

 Physical pool: [B0][B1][B2][B3][B4][B5] ... + free list
```

When a block fills, the allocator pops the next free block (any location). When a
request finishes, its blocks return to the free list. Shared prefixes are handled
with **refcounts**: a block freed by one holder stays alive while another references
it (see prefix caching).

## Copy-on-write for shared prefixes

Reused prefix blocks are read-only. A request that diverges from a shared prefix
starts a **new** block for its unique suffix instead of writing into the shared one.
The mock models this by only reusing *full* blocks, so suffixes always begin fresh.

## In this repo

- [`engines/mock/app/paged_kv.py`](../engines/mock/app/paged_kv.py) — allocator, block table, refcounts, `pin`/`unpin`
- Real implementation flags: [`engines/vllm/README.md`](../engines/vllm/README.md)

## See also

- [KV cache architecture](kv-cache.md) · [Prefix caching](prefix-caching.md)
