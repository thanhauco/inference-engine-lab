"""Prefix cache modeled as a radix/trie over token ids.

When many requests share a long system prompt, recomputing its KV every time is
wasteful. This trie keys cached KV *blocks* by their token sequence. A new request
walks the trie as far as its prompt matches, reuses those blocks (bumping their
refcount in the KV pool), and only prefills the unique suffix.

This is the readable analogue of vLLM automatic prefix caching / SGLang RadixAttention.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .paged_kv import BlockTable, PagedKVCache


@dataclass
class _Node:
    token: int | None = None
    children: dict[int, "_Node"] = field(default_factory=dict)
    # Physical KV blocks that hold this node's token (and ancestors collectively).
    block_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0
    is_end: bool = False


@dataclass
class PrefixMatch:
    block_ids: list[int]
    num_tokens: int  # number of leading prompt tokens covered by the cache


class PrefixCache:
    """Trie of cached prefixes. Insert full prompts; look up the longest match."""

    def __init__(self, kv: PagedKVCache) -> None:
        self._kv = kv
        self._root = _Node()
        self.hits = 0
        self.misses = 0

    @property
    def hit_ratio(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def lookup(self, token_ids: list[int]) -> PrefixMatch:
        """Return the longest cached prefix of ``token_ids``."""
        node = self._root
        block_ids: list[int] = []
        covered = 0
        for tok in token_ids:
            child = node.children.get(tok)
            if child is None:
                break
            node = child
            block_ids.extend(child.block_ids)
            covered += child.num_tokens
        if covered > 0:
            self.hits += 1
        else:
            self.misses += 1
        return PrefixMatch(block_ids=block_ids, num_tokens=covered)

    def insert(self, token_ids: list[int], table: BlockTable) -> None:
        """Record a computed prompt so later requests can reuse its prefix blocks.

        Only *full* blocks are cached. Reuse is therefore always whole-block and
        read-only: a divergent suffix starts a fresh block (the mock analogue of
        copy-on-write), so a shared prefix block is never written into. Cached
        blocks are *pinned* in the KV pool so the producing request's ``free`` does
        not return them to the free list while the cache still references them.
        """
        node = self._root
        bsize = self._kv.block_size
        num_full_blocks = len(token_ids) // bsize  # ignore the trailing partial block
        for i, tok in enumerate(token_ids):
            node = node.children.setdefault(tok, _Node(token=tok))
            block_index = i // bsize
            # Credit a block at its LAST token: reaching this node during lookup means
            # every token of the block matched, so the block is genuinely reusable.
            if (i % bsize == bsize - 1) and block_index < num_full_blocks:
                if block_index < len(table.block_ids):
                    bid = table.block_ids[block_index]
                    if bid not in node.block_ids:
                        node.block_ids.append(bid)
                        node.num_tokens += bsize
                        self._kv.pin(bid)
        node.is_end = True
