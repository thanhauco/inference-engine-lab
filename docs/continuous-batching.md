# Continuous Batching

## Why it matters

Static batching waits for the **slowest** request in a batch before starting new
work, so the GPU idles whenever requests finish at different times (they always do).
Continuous batching re-packs the running batch **every decode step**: finished
sequences free their KV blocks and waiting sequences are admitted immediately. This
keeps GPU utilization high and is the single biggest throughput win after
PagedAttention.

## Static vs continuous

```
 static (idle gaps)                 continuous (re-packed each step)
 step 1 2 3 4 5 6 7 8               step 1 2 3 4 5 6 7 8
 R1  [====done]                     R1  [==done]
 R2  [============done]             R2  [======done]
 R3  [==done]   idle idle           R3  [=done]
 new          (wait for whole       R4    [===done]   admitted as slots free
              batch to drain)       R5      [====...]
```

## Scheduler responsibilities

```
 waiting queue --admission--> running batch --completion--> free KV blocks
       ^                          |
       +-------- preemption <------+   (evict + requeue under KV pressure)
```

- **Admission**: pull from the waiting queue while batch slots and KV blocks allow.
- **Completion**: on EOS or max_tokens, evict and free blocks for newcomers.
- **Preemption**: under high KV pressure, evict a running sequence and requeue it.

## In this repo

- [`engines/mock/app/scheduler.py`](../engines/mock/app/scheduler.py) — single-loop scheduler with admission, decode step, eviction
- Metrics: `mock_engine_running_batch`, `mock_engine_queue_depth` (Grafana panel "Running batch vs queue depth")

## See also

- [KV cache architecture](kv-cache.md) · [Disaggregated prefill/decode](disaggregation.md)
