"""Unit tests for the PagedAttention-style KV allocator."""

from engines.mock.app.paged_kv import PagedKVCache


def test_block_allocation_and_free():
    kv = PagedKVCache(num_blocks=4, block_size=4)
    table = kv.new_table()
    assert kv.free_blocks == 4

    kv.append_tokens(table, 5)  # needs 2 blocks (4 + 1)
    assert table.num_blocks == 2
    assert kv.used_blocks == 2

    kv.free(table)
    assert kv.free_blocks == 4
    assert table.num_blocks == 0


def test_can_allocate_respects_pool():
    kv = PagedKVCache(num_blocks=2, block_size=4)
    assert kv.can_allocate(8) is True
    assert kv.can_allocate(9) is False


def test_shared_blocks_refcounted():
    kv = PagedKVCache(num_blocks=4, block_size=4)
    a = kv.new_table()
    kv.append_tokens(a, 8)  # 2 blocks
    shared = list(a.block_ids)

    b = kv.new_table()
    kv.attach_shared(b, shared, 8)
    # freeing one holder must not return shared blocks to the pool
    kv.free(a)
    assert kv.free_blocks == 2
    kv.free(b)
    assert kv.free_blocks == 4
