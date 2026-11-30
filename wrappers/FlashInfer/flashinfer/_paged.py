from __future__ import annotations

from collections.abc import Sequence

import torch


def as_int32_tensor(
    value: torch.Tensor | Sequence[int],
    *,
    device: torch.device,
) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.int32, device=device).contiguous()


def unpack_paged_kv_cache(
    paged_kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(paged_kv_cache, tuple):
        if len(paged_kv_cache) != 2:
            raise ValueError("paged_kv_cache tuple must contain (k_cache, v_cache)")
        return paged_kv_cache
    if paged_kv_cache.shape[-1] % 2:
        raise ValueError("combined paged_kv_cache must have an even last dimension")
    k_cache, v_cache = paged_kv_cache.chunk(2, dim=-1)
    return k_cache, v_cache


def build_paged_metadata(
    *,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    page_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indptr = as_int32_tensor(indptr, device=device)
    indices = as_int32_tensor(indices, device=device)
    last_page_len = as_int32_tensor(last_page_len, device=device)

    batch_size = last_page_len.numel()
    if indptr.numel() != batch_size + 1:
        raise ValueError("paged_kv_indptr length must equal batch_size + 1")

    page_lengths = indptr[1:] - indptr[:-1]
    total_pages = int(indptr[-1].item())
    max_pages = int(page_lengths.max().item()) if batch_size else 0
    page_table = torch.zeros(
        (batch_size, max_pages),
        dtype=torch.int32,
        device=device,
    )
    if total_pages:
        rows = torch.repeat_interleave(
            torch.arange(batch_size, dtype=torch.int32, device=device),
            page_lengths,
        )
        starts = torch.repeat_interleave(indptr[:-1], page_lengths)
        columns = torch.arange(total_pages, dtype=torch.int32, device=device) - starts
        page_table[rows, columns] = indices[:total_pages]

    cache_seqlens = (page_lengths - 1) * page_size + last_page_len
    return page_table.contiguous(), cache_seqlens.contiguous()


def make_window_size(window_left: int) -> tuple[int, int]:
    return (window_left, 0) if window_left >= 0 else (-1, -1)
