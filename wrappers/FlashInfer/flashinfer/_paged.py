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
    detect_uniform: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    build_device = torch.device("cpu")
    indptr = as_int32_tensor(indptr, device=build_device)
    indices = as_int32_tensor(indices, device=build_device)
    last_page_len = as_int32_tensor(last_page_len, device=build_device)

    batch_size = last_page_len.numel()
    if indptr.numel() != batch_size + 1:
        raise ValueError("paged_kv_indptr length must equal batch_size + 1")

    page_lengths = indptr[1:] - indptr[:-1]
    if (
        detect_uniform
        and batch_size
        and bool(torch.all(page_lengths == page_lengths[0]).item())
    ):
        pages_per_sequence = int(page_lengths[0].item())
        total_pages = batch_size * pages_per_sequence
        page_table = indices[:total_pages].reshape(batch_size, pages_per_sequence)
        cache_seqlens = ((page_lengths - 1) * page_size + last_page_len).contiguous()
        return (
            page_table.to(device=device, non_blocking=True).contiguous(),
            cache_seqlens.to(device=device, non_blocking=True).contiguous(),
        )
    else:
        pass

    max_pages = indices.numel()
    page_table = torch.zeros(
        (batch_size, max_pages),
        dtype=torch.int32,
        device=build_device,
    )
    rows = torch.repeat_interleave(
        torch.arange(batch_size, dtype=torch.int32, device=build_device),
        page_lengths,
    )
    total_pages = rows.numel()
    if total_pages:
        starts = torch.repeat_interleave(indptr[:-1], page_lengths)
        columns = (
            torch.arange(total_pages, dtype=torch.int32, device=build_device) - starts
        )
        page_table[rows, columns] = indices[:total_pages]

    cache_seqlens = (page_lengths - 1) * page_size + last_page_len
    return (
        page_table.to(device=device, non_blocking=True).contiguous(),
        cache_seqlens.to(device=device, non_blocking=True).contiguous(),
    )


def make_window_size(window_left: int) -> tuple[int, int]:
    return (window_left, 0) if window_left >= 0 else (-1, -1)
