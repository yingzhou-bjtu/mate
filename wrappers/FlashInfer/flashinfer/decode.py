from __future__ import annotations

import torch

from mate.mha_interface import flash_attn_with_kvcache
from mate.sparse_mla_interface import (
    get_batch_decode_metadata_mla,
    sparse_mla_fp8_decode as trtllm_batch_decode_with_kv_cache_mla,
)

from ._paged import (
    as_int32_tensor,
    build_paged_metadata,
    make_window_size,
    unpack_paged_kv_cache,
)


class BatchDecodeWithPagedKVCacheWrapper:
    """FlashInfer-compatible paged decode backed by MATE attention."""

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        indptr_buf: torch.Tensor | None = None,
        indices_buf: torch.Tensor | None = None,
        last_page_len_buf: torch.Tensor | None = None,
        use_tensor_cores: bool = False,
        backend: str = "auto",
        **kwargs,
    ) -> None:
        if kv_layout != "NHD":
            raise NotImplementedError("MATE paged decode currently supports NHD")
        self._device = float_workspace_buffer.device
        del use_cuda_graph, use_tensor_cores, backend, kwargs
        self._indptr_buf = indptr_buf
        self._indices_buf = indices_buf
        self._last_page_len_buf = last_page_len_buf
        self._planned = False

    def plan(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        pos_encoding_mode: str = "NONE",
        window_left: int = -1,
        logits_soft_cap: float | None = None,
        q_data_type: torch.dtype | None = None,
        kv_data_type: torch.dtype | None = None,
        data_type: torch.dtype | None = None,
        sm_scale: float | None = None,
        rope_scale: float | None = None,
        rope_theta: float | None = None,
        non_blocking: bool = True,
        **kwargs,
    ) -> None:
        del num_qo_heads, num_kv_heads, head_dim, q_data_type, kv_data_type
        del data_type, rope_scale, rope_theta, non_blocking, kwargs
        if pos_encoding_mode != "NONE":
            raise NotImplementedError(
                "MATE paged decode does not apply positional encoding"
            )

        device = self._device
        self._indptr = as_int32_tensor(indptr, device=device)
        self._indices = as_int32_tensor(indices, device=device)
        self._last_page_len = as_int32_tensor(last_page_len, device=device)
        self._page_size = page_size
        self._window_left = window_left
        self._softcap = logits_soft_cap or 0.0
        self._sm_scale = sm_scale
        self._page_table, self._cache_seqlens = build_paged_metadata(
            indptr=self._indptr,
            indices=self._indices,
            last_page_len=self._last_page_len,
            page_size=self._page_size,
            device=device,
        )
        self._planned = True

    def begin_forward(self, *args, **kwargs) -> None:
        self.plan(*args, **kwargs)

    def fast_decode_plan(self, *args, **kwargs) -> None:
        self.plan(*args, **kwargs)

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        *,
        out: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        return_lse: bool = False,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del kwargs
        if not self._planned:
            raise RuntimeError("plan() must be called before run()")
        if q.device != self._device:
            raise ValueError("query device must match the planning workspace device")

        if q.ndim == 3:
            q = q.unsqueeze(1)
        k_cache, v_cache = unpack_paged_kv_cache(paged_kv_cache)
        result = flash_attn_with_kvcache(
            q,
            k_cache,
            v_cache,
            cache_seqlens=self._cache_seqlens,
            page_table=self._page_table,
            softmax_scale=self._sm_scale,
            causal=False,
            window_size=make_window_size(self._window_left),
            softcap=self._softcap,
            return_softmax_lse=return_lse or lse is not None,
        )
        if return_lse or lse is not None:
            attention, attention_lse = result
            attention_lse = attention_lse.transpose(0, 1).contiguous()
        else:
            attention = result
            attention_lse = None
        attention = attention.squeeze(1)
        if out is not None:
            out.copy_(attention)
            attention = out
        if lse is not None:
            lse.copy_(attention_lse)
        if not return_lse:
            return attention
        return attention, attention_lse

    def forward(self, *args, **kwargs):
        return self.run(*args, **kwargs)

    def end_forward(self) -> None:
        return None


fast_decode_plan = BatchDecodeWithPagedKVCacheWrapper.fast_decode_plan

__all__ = [
    "BatchDecodeWithPagedKVCacheWrapper",
    "fast_decode_plan",
    "get_batch_decode_metadata_mla",
    "trtllm_batch_decode_with_kv_cache_mla",
]
