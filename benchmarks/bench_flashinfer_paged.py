from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

import flashinfer
from flashinfer._paged import build_paged_metadata
from mate.mha_interface import flash_attn_with_kvcache


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--page-size", type=int, default=16)
    parser.add_argument("--num-qo-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    return parser.parse_args()


def make_paged_case(
    *,
    seq_lens: list[int],
    q_lens: list[int],
    page_size: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
) -> dict[str, object]:
    device = torch.device("musa")
    page_counts = [(length + page_size - 1) // page_size for length in seq_lens]
    indptr = torch.tensor(
        [0, *torch.tensor(page_counts).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    num_pages = int(indptr[-1].item())
    indices = torch.randperm(num_pages, device=device, dtype=torch.int32)
    last_page_len = torch.tensor(
        [((length - 1) % page_size) + 1 for length in seq_lens],
        dtype=torch.int32,
        device=device,
    )
    qo_indptr = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    q = torch.randn(
        (int(qo_indptr[-1].item()), num_qo_heads, head_dim),
        device=device,
        dtype=dtype,
    )
    k_cache = torch.randn(
        (num_pages, page_size, num_kv_heads, head_dim),
        device=device,
        dtype=dtype,
    )
    v_cache = torch.randn_like(k_cache)
    return {
        "q": q,
        "kv_cache": (k_cache, v_cache),
        "qo_indptr": qo_indptr,
        "indptr": indptr,
        "indices": indices,
        "last_page_len": last_page_len,
        "page_size": page_size,
    }


def measure(fn, *, warmup: int, iterations: int, trials: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()

    samples = []
    for _ in range(trials):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.musa.synchronize()
        samples.append((time.perf_counter() - start) * 1e3 / iterations)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
    }


def benchmark_prefill(args: argparse.Namespace) -> list[dict[str, object]]:
    dtype = getattr(torch, args.dtype)
    results = []
    for q_len in (128, 512, 1024):
        case = make_paged_case(
            seq_lens=[q_len] * 4,
            q_lens=[q_len] * 4,
            page_size=args.page_size,
            num_qo_heads=args.num_qo_heads,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            dtype=dtype,
        )
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            torch.empty(1, device="musa")
        )
        wrapper.plan(
            case["qo_indptr"],
            case["indptr"],
            case["indices"],
            case["last_page_len"],
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            args.page_size,
            causal=True,
        )
        page_table, cache_seqlens = build_paged_metadata(
            indptr=case["indptr"],
            indices=case["indices"],
            last_page_len=case["last_page_len"],
            page_size=args.page_size,
            device=case["q"].device,
            detect_uniform=True,
        )
        q_lengths = case["qo_indptr"][1:] - case["qo_indptr"][:-1]
        max_seqlen_q = int(q_lengths.max().item()) if q_lengths.numel() else 0

        direct = lambda: flash_attn_with_kvcache(
            case["q"],
            case["kv_cache"][0],
            case["kv_cache"][1],
            cache_seqlens=cache_seqlens,
            page_table=page_table,
            cu_seqlens_q=case["qo_indptr"],
            max_seqlen_q=max_seqlen_q,
            causal=True,
        )
        wrapped = lambda: wrapper.run(case["q"], case["kv_cache"])
        torch.testing.assert_close(wrapped(), direct(), rtol=0, atol=0)
        results.append(
            {
                "operator": "prefill",
                "q_len": q_len,
                "batch": 4,
                "direct": measure(
                    direct,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    trials=args.trials,
                ),
                "wrapper": measure(
                    wrapped,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    trials=args.trials,
                ),
                "metadata": measure(
                    lambda: build_paged_metadata(
                        indptr=case["indptr"],
                        indices=case["indices"],
                        last_page_len=case["last_page_len"],
                        page_size=args.page_size,
                        device=case["q"].device,
                        detect_uniform=True,
                    ),
                    warmup=args.warmup,
                    iterations=args.iterations,
                    trials=args.trials,
                ),
            }
        )
    return results


def benchmark_decode(args: argparse.Namespace) -> list[dict[str, object]]:
    dtype = getattr(torch, args.dtype)
    results = []
    for batch_size in (4, 8, 16):
        seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
        seq_lens = (seq_lens * ((batch_size + 7) // 8))[:batch_size]
        case = make_paged_case(
            seq_lens=seq_lens,
            q_lens=[1] * batch_size,
            page_size=args.page_size,
            num_qo_heads=args.num_qo_heads,
            num_kv_heads=args.num_kv_heads,
            head_dim=args.head_dim,
            dtype=dtype,
        )
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            torch.empty(1, device="musa")
        )
        wrapper.plan(
            case["indptr"],
            case["indices"],
            case["last_page_len"],
            args.num_qo_heads,
            args.num_kv_heads,
            args.head_dim,
            args.page_size,
        )
        page_table, cache_seqlens = build_paged_metadata(
            indptr=case["indptr"],
            indices=case["indices"],
            last_page_len=case["last_page_len"],
            page_size=args.page_size,
            device=case["q"].device,
        )
        q = case["q"].squeeze(1)

        direct = lambda: flash_attn_with_kvcache(
            q.unsqueeze(1),
            case["kv_cache"][0],
            case["kv_cache"][1],
            cache_seqlens=cache_seqlens,
            page_table=page_table,
        )
        wrapped = lambda: wrapper.run(q, case["kv_cache"])
        torch.testing.assert_close(wrapped(), direct().squeeze(1), rtol=0, atol=0)
        results.append(
            {
                "operator": "decode",
                "batch": batch_size,
                "direct": measure(
                    direct,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    trials=args.trials,
                ),
                "wrapper": measure(
                    wrapped,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    trials=args.trials,
                ),
                "metadata": measure(
                    lambda: build_paged_metadata(
                        indptr=case["indptr"],
                        indices=case["indices"],
                        last_page_len=case["last_page_len"],
                        page_size=args.page_size,
                        device=q.device,
                    ),
                    warmup=args.warmup,
                    iterations=args.iterations,
                    trials=args.trials,
                ),
            }
        )
    return results


def main() -> None:
    args = parse_args()
    torch.musa.set_device(0)
    results = {
        "environment": {
            "torch": torch.__version__,
            "musa": torch.version.musa,
            "device": torch.musa.get_device_name(0),
            "dtype": args.dtype,
            "page_size": args.page_size,
            "num_qo_heads": args.num_qo_heads,
            "num_kv_heads": args.num_kv_heads,
            "head_dim": args.head_dim,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "trials": args.trials,
        },
        "prefill": benchmark_prefill(args),
        "decode": benchmark_decode(args),
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
