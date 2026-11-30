import torch

from flashinfer import decode as decode_module
from flashinfer import prefill as prefill_module
from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper


def test_paged_prefill_builds_page_table_and_returns_lse(monkeypatch) -> None:
    captured = {}

    def fake_attention(q, k_cache, v_cache, **kwargs):
        captured.update(kwargs)
        attention = torch.zeros_like(q)
        lse = torch.zeros((q.shape[1], q.shape[0]))
        return attention, lse

    monkeypatch.setattr(
        prefill_module,
        "flash_attn_with_kvcache",
        fake_attention,
    )
    wrapper = BatchPrefillWithPagedKVCacheWrapper(torch.empty(1))
    wrapper.plan(
        qo_indptr=torch.tensor([0, 1, 3], dtype=torch.int32),
        paged_kv_indptr=torch.tensor([0, 2, 4], dtype=torch.int32),
        paged_kv_indices=torch.tensor([0, 3, 1, 2], dtype=torch.int32),
        paged_kv_last_page_len=torch.tensor([2, 2], dtype=torch.int32),
        num_qo_heads=2,
        num_kv_heads=2,
        head_dim_qk=4,
        page_size=2,
        causal=True,
    )
    q = torch.empty((3, 2, 4))
    k_cache = torch.empty((4, 2, 2, 4))
    v_cache = torch.empty((4, 2, 2, 4))

    attention, lse = wrapper.run(q, (k_cache, v_cache), return_lse=True)

    assert torch.equal(
        captured["page_table"],
        torch.tensor([[0, 3, 0, 0], [1, 2, 0, 0]]),
    )
    assert torch.equal(captured["cache_seqlens"], torch.tensor([4, 4]))
    assert captured["max_seqlen_q"] == 2
    assert attention.shape == q.shape
    assert lse.shape == (3, 2)


def test_paged_decode_squeezes_query_length(monkeypatch) -> None:
    captured = {}

    def fake_attention(q, k_cache, v_cache, **kwargs):
        captured["q_shape"] = tuple(q.shape)
        captured.update(kwargs)
        attention = torch.zeros_like(q)
        lse = torch.zeros((q.shape[2], q.shape[0]))
        return attention, lse

    monkeypatch.setattr(
        decode_module,
        "flash_attn_with_kvcache",
        fake_attention,
    )
    wrapper = BatchDecodeWithPagedKVCacheWrapper(torch.empty(1))
    wrapper.plan(
        indptr=torch.tensor([0, 2, 4], dtype=torch.int32),
        indices=torch.tensor([0, 3, 1, 2], dtype=torch.int32),
        last_page_len=torch.tensor([2, 2], dtype=torch.int32),
        num_qo_heads=2,
        num_kv_heads=2,
        head_dim=4,
        page_size=2,
    )
    q = torch.empty((2, 2, 4))
    k_cache = torch.empty((4, 2, 2, 4))
    v_cache = torch.empty((4, 2, 2, 4))

    attention, lse = wrapper.run(q, (k_cache, v_cache), return_lse=True)

    assert captured["q_shape"] == (2, 1, 2, 4)
    assert torch.equal(
        captured["page_table"],
        torch.tensor([[0, 3, 0, 0], [1, 2, 0, 0]]),
    )
    assert torch.equal(captured["cache_seqlens"], torch.tensor([4, 4]))
    assert attention.shape == q.shape
    assert lse.shape == (2, 2)
