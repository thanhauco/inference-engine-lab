# Speculative Decoding

## Why it matters

Autoregressive decoding produces one token per forward pass of the large model —
memory-bandwidth bound and slow. Speculative decoding uses a small **draft** model
to propose several tokens cheaply, then the large **target** model verifies them all
in a single pass. Accepted tokens are free speedup (2–3× typical) with **no quality
loss**, because the target model always has final say.

## Draft then verify

```
 draft (fast)    proposes k:   d1  d2  d3  d4
 target (1 pass) verifies:     ✓   ✓   ✗   –
                               accept d1,d2 ; reject d3 -> emit target token ; restart
 committed: t1 t2 t3'
```

The **acceptance rate α** drives the speedup:

```
 high α  -> most drafted tokens kept   -> ~2–3x faster
 low  α  -> many rejects               -> approaches plain decoding
```

## Variants

- **Draft model** — a smaller model of the same family.
- **Self-speculation (Medusa/EAGLE)** — extra heads predict future tokens, no
  separate model.
- **n-gram / prompt lookup** — propose tokens by matching the prompt.

## In this repo

- Simulator: [`engines/mock/app/speculative.py`](../engines/mock/app/speculative.py)
- Endpoint: `POST /admin/speculative?num_tokens=256&draft_len=4&acceptance=0.7`
- Benchmark: `python -m benchmarks.speculative` sweeps draft length × acceptance and
  reports the best speedup.

## See also

- [Continuous batching](continuous-batching.md)
