#!/usr/bin/env python3
"""Latency & accuracy profiler for SHORE + Horizon-Guided Active-Band Dual-KV Caching (Section 5.2 & Appendix G)."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from shore import (
    HorizonDualCacheProvider,
    ModelBackend,
    PrefixCacheProvider,
    StockUncachedProvider,
    UncommitEventSink,
    create_mock_backend,
    decode_shore,
    make_kv_engine,
)
from shore.evaluation import (
    build_prompt,
    evaluate_prediction,
    get_default_canvas_len,
    load_benchmark,
    normalize_task_and_split,
)

PROFILE_MODES: Tuple[str, ...] = (
    "shore_uncached",
    "shore_prefix_kv",
    "shore_dual_kv",
    "shore_fast_uncached",
    "shore_fast_dual_kv",
)


def _run_timed_decode(
    backend: ModelBackend,
    kv_engine: Any,
    prompt_tensor: torch.Tensor,
    mode: str,
    canvas_len: int,
    steps: int,
) -> Tuple[List[int], float, int]:
    P = int(prompt_tensor.shape[1])
    L = int(canvas_len)
    is_fast = mode.startswith("shore_fast")
    variant = "shore_fast" if is_fast else "shore"
    need_attn = not is_fast

    sink = None
    if mode.endswith("_uncached"):
        provider = StockUncachedProvider(allow_attention_capture=need_attn, P=P, L=L)
    elif mode == "shore_prefix_kv":
        sink = UncommitEventSink()
        provider = PrefixCacheProvider(
            kv_engine, P=P, L=L, sink=sink, allow_attention_capture=need_attn
        )
    elif mode.endswith("_dual_kv"):
        sink = UncommitEventSink()
        provider = HorizonDualCacheProvider(
            kv_engine, P=P, L=L, sink=sink, allow_attention_capture=need_attn
        )
    else:
        raise ValueError(f"Unsupported mode={mode!r}")

    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        out = decode_shore(
            backend,
            prompt_tensor,
            canvas_len=L,
            nfe_budget=steps,
            variant=variant,
            observation_provider=provider,
            event_sink=sink,
            ids_only=True,
        )
        ev_end.record()
        torch.cuda.synchronize(backend.device)
        elapsed_ms = float(ev_start.elapsed_time(ev_end))
    else:
        t0 = time.perf_counter()
        out = decode_shore(
            backend,
            prompt_tensor,
            canvas_len=L,
            nfe_budget=steps,
            variant=variant,
            observation_provider=provider,
            event_sink=sink,
            ids_only=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return out["gen_ids"], elapsed_ms, int(provider.total_canvas_query_rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark SHORE & SHORE-Fast Active-Band Dual-KV speedups.")
    p.add_argument("--model", choices=("llada", "dream"), default="llada")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--task", choices=("gsm8k", "math500", "mbpp", "humaneval"), default="gsm8k")
    p.add_argument("--split", type=str, default=None)
    p.add_argument("--canvas-len", type=int, default=None)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--limit", type=int, default=64, help="Number of benchmark items to profile.")
    p.add_argument("--warmup", type=int, default=2, help="Number of untimed warmup items.")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--output", type=str, default=None, help="Optional JSON summary path.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mock", action="store_true", help="Run offline verification on mock backend.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    default_split = "sanitized" if args.task == "mbpp" and args.split is None else (args.split or "test")
    task_norm, split_norm = normalize_task_and_split(args.task, default_split)
    L = int(args.canvas_len) if args.canvas_len is not None else get_default_canvas_len(task_norm, split_norm)

    out_path = Path(args.output) if args.output else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    all_items = load_benchmark(task_norm, split_norm, data_dir=args.data_dir, limit=args.warmup + args.limit)
    warmup_items = all_items[: args.warmup]
    eval_items = all_items[args.warmup :] or all_items

    if args.mock:
        backend = create_mock_backend(args.model, device="cpu")
    else:
        backend = ModelBackend.from_pretrained(args.model, args.model_path, device=args.device)
    kv_engine = make_kv_engine(backend)

    # Untimed warmup across all modes
    for w_item in warmup_items:
        pspec = build_prompt(task_norm, w_item, backend.tokenizer, args.model, device=backend.device)
        for mode in PROFILE_MODES:
            _run_timed_decode(backend, kv_engine, pspec.prompt_tensor, mode, L, args.steps)

    latencies: Dict[str, List[float]] = {m: [] for m in PROFILE_MODES}
    corrects: Dict[str, int] = {m: 0 for m in PROFILE_MODES}
    query_rows: Dict[str, List[int]] = {m: [] for m in PROFILE_MODES}

    for idx, item in enumerate(eval_items):
        pspec = build_prompt(task_norm, item, backend.tokenizer, args.model, device=backend.device)
        # Rotate mode order across items to eliminate thermal/clock drift bias
        order = PROFILE_MODES[idx % len(PROFILE_MODES) :] + PROFILE_MODES[: idx % len(PROFILE_MODES)]
        for mode in order:
            gen_ids, ms, c_rows = _run_timed_decode(
                backend, kv_engine, pspec.prompt_tensor, mode, L, args.steps
            )
            gen_text = backend.decode_tokens(gen_ids, skip_special_tokens=True)
            raw_text = backend.tokenizer.decode(gen_ids, skip_special_tokens=False)
            ev = evaluate_prediction(task_norm, item, gen_text, raw_text=raw_text)
            latencies[mode].append(ms)
            query_rows[mode].append(c_rows)
            if ev["correct"]:
                corrects[mode] += 1

    base_med = statistics.median(latencies["shore_uncached"])
    n_eval = max(1, len(eval_items))
    report: Dict[str, Any] = {
        "model": args.model,
        "task": task_norm,
        "split": split_norm,
        "canvas_len": L,
        "steps": args.steps,
        "items": len(eval_items),
        "modes": {},
    }
    for mode in PROFILE_MODES:
        med_ms = statistics.median(latencies[mode])
        mean_q = statistics.mean(query_rows[mode]) / float(args.steps * L)
        report["modes"][mode] = {
            "median_ms": round(med_ms, 2),
            "speedup_vs_shore_uncached": round(base_med / max(med_ms, 1e-6), 3),
            "accuracy": round(100.0 * corrects[mode] / n_eval, 2),
            "active_canvas_row_fraction": round(mean_q, 4),
        }

    text_out = json.dumps(report, indent=2)
    print(text_out)
    if out_path is not None:
        out_path.write_text(text_out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
