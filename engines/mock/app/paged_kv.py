"""PagedAttention-style KV cache allocator.

The KV cache is modeled as a fixed pool of equal-size *blocks* (pages). Each
sequence holds a *block table*: an ordered list of physical block ids. Blocks are
not contiguous and are not pre-reserved for a sequence's full length — they are
handed out lazily as tokens are produced, exactly like OS virtual memory pages.

This is the readable, no-GPU analogue of vLLM's PagedAttention. There are no real
tensors here; a "block" just tracks how many token slots it holds.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class OutOfBlocks(Exception):
    """Raised when the free pool cannot satisfy an allocation."""


@dataclass
class BlockTable:
    """Per-sequence mapping of logical token positions to physical blocks."""

    block_size: int
    block_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0

    @property
    def num_blocks(self) -> int:
        return len(self.block_ids)

    def capacity(self) -> int:
        return self.num_blocks * self.block_size

    def slots_free_in_last_block(self) -> int:
        return self.capacity() - self.num_tokens


class PagedKVCache:
    """A pool of fixed-size KV blocks with a free list.

    Parameters
    ----------
    num_blocks: total physical blocks in the pool (≈ HBM budget / block bytes).
    block_size: token slots per block (vLLM default is 16).
    """

    def __init__(self, num_blocks: int = 1024, block_size: int = 16) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: list[int] = list(range(num_blocks))
        self._ref: dict[int, int] = {}  # block_id -> refcount (for shared prefixes)

    # ---- accounting -------------------------------------------------------
    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def utilization(self) -> float:
        return self.used_blocks / self.num_blocks if self.num_blocks else 0.0

    def blocks_needed(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_allocate(self, num_tokens: int) -> bool:
        return self.blocks_needed(num_tokens) <= self.free_blocks

    # ---- allocation -------------------------------------------------------
    def new_table(self) -> BlockTable:
        return BlockTable(block_size=self.block_size)

    def _alloc_block(self) -> int:
        if not self._free:
            raise OutOfBlocks("KV cache exhausted")
        bid = self._free.pop()
        self._ref[bid] = 1
        return bid

    def append_tokens(self, table: BlockTable, num_tokens: int) -> None:
        """Grow a sequence by ``num_tokens``, allocating blocks as needed."""
        remaining = num_tokens
        while remaining > 0:
            if table.slots_free_in_last_block() == 0:
                table.block_ids.append(self._alloc_block())
            take = min(remaining, table.slots_free_in_last_block())
            table.num_tokens += take
            remaining -= take

    def attach_shared(self, table: BlockTable, block_ids: list[int], num_tokens: int) -> None:
        """Attach already-computed (prefix) blocks by bumping their refcount."""
        for bid in block_ids:
            self._ref[bid] = self._ref.get(bid, 0) + 1
        table.block_ids.extend(block_ids)
        table.num_tokens += num_tokens

    def pin(self, block_id: int) -> None:
        """Pin a block on behalf of the prefix cache so a request's ``free`` does
        not return it to the pool while the cache still references it."""
        self._ref[block_id] = self._ref.get(block_id, 0) + 1

    def unpin(self, block_id: int) -> None:
        """Release a prefix-cache pin; return the block to the pool if unreferenced."""
        rc = self._ref.get(block_id, 0) - 1
        if rc <= 0:
            self._ref.pop(block_id, None)
            if block_id not in self._free:
                self._free.append(block_id)
        else:
            self._ref[block_id] = rc

    def free(self, table: BlockTable) -> None:
        """Release a sequence's blocks, returning unshared ones to the pool."""
        for bid in table.block_ids:
            rc = self._ref.get(bid, 0) - 1
            if rc <= 0:
                self._ref.pop(bid, None)
                if bid not in self._free:
                    self._free.append(bid)
            else:
                self._ref[bid] = rc
        table.block_ids = []
        table.num_tokens = 0
