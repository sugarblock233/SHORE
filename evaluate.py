#!/usr/bin/env python3
"""Benchmark evaluation runner for SHORE across English, Code, Chinese, and Base suites."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from shore import (
    HorizonDualCacheProvider,
    ModelBackend,
    PrefixCacheProvider,
    SHORE_ABLATION_SPECS,
    StockUncachedProvider,
    UncommitEventSink,
    base_structural_stop_context,
    create_mock_backend,
    decode_shore,
    make_kv_engine,
)
from shore.base_horizon import get_base_vocab_table
from shore.evaluation import (
    build_base_fewshot_prompt,
    build_prompt,
    evaluate_prediction,
    get_default_canvas_len,
    load_benchmark,
    normalize_task_and_split,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate SHORE variants on reasoning and code benchmarks.")
    p.add_argument("--model", choices=("llada", "dream"), default="llada", help="Backbone dLLM family.")
    p.add_argument("--model-path", type=str, default=None, help="Local path or HuggingFace Hub ID.")
    p.add_argument(
        "--mode",
        choices=("instruct", "base", "base_raw_eos"),
        default="instruct",
        help="`instruct` (0-shot chat), `base` (Base + structural stop horizon), or `base_raw_eos` (Base w/ raw EOS).",
    )
    p.add_argument(
        "--task",
        choices=("gsm8k", "math500", "mbpp", "humaneval", "mgsm_zh", "cmath"),
        required=True,
        help="Target benchmark task.",
    )
    p.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split (`test`, `sanitized` for MBPP, `plus` for EvalPlus).",
    )
    p.add_argument(
        "--variant",
        choices=sorted(SHORE_ABLATION_SPECS.keys()),
        default="shore",
        help="SHORE variant or ablation key (`shore`, `shore_fast`, `shore_core`, `lat_111`, etc.).",
    )
    p.add_argument(
        "--kv-cache",
        choices=("none", "prefix", "dual"),
        default="none",
        help="Optional KV cache mode (`none`, `prefix`, or `dual`).",
    )
    p.add_argument("--canvas-len", type=int, default=None, help="Override canvas length L.")
    p.add_argument("--steps", type=int, default=64, help="Fixed forward pass budget B (NFE).")
    p.add_argument("--data-dir", type=str, default=None, help="Custom benchmark data directory.")
    p.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Fixed row subset: a name in data/subsets/ (e.g. math500_compl_400) or a JSON path. Applied before --limit.",
    )
    p.add_argument("--limit", type=int, default=None, help="Evaluate at most N items.")
    p.add_argument("--shard-idx", type=int, default=0, help="0-based shard index.")
    p.add_argument("--num-shards", type=int, default=1, help="Total number of shards.")
    p.add_argument("--output", type=str, default=None, help="Optional output JSONL path for per-item records.")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mock", action="store_true", help="Run offline smoke evaluation using mock backend.")
    args = p.parse_args()
    if args.mode != "instruct" and args.task in ("mgsm_zh", "cmath"):
        p.error("Chinese benchmarks require --mode instruct.")
    return args


def main() -> None:
    args = parse_args()
    default_split = "sanitized" if args.task == "mbpp" and args.split is None else (args.split or "test")
    task_norm, split_norm = normalize_task_and_split(args.task, default_split)
    canvas_len = int(args.canvas_len) if args.canvas_len is not None else get_default_canvas_len(task_norm, split_norm)
    is_base_ckpt = args.mode in ("base", "base_raw_eos")

    items = load_benchmark(
        task_norm,
        split_norm,
        data_dir=args.data_dir,
        limit=args.limit,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
        subset=args.subset,
    )

    if args.mock:
        backend = create_mock_backend(args.model, device="cpu")
    else:
        backend = ModelBackend.from_pretrained(
            args.model,
            args.model_path,
            is_base=is_base_ckpt,
            device=args.device,
        )

    kv_engine = make_kv_engine(backend) if args.kv_cache in ("prefix", "dual") else None
    vocab_tbl = get_base_vocab_table(backend) if args.mode == "base" else None
    spec = SHORE_ABLATION_SPECS[args.variant]
    need_attn = (spec.attn_repulsion_gamma is None) or (float(spec.attn_repulsion_gamma) != 0.0)
    stop_set = set(backend.stop_token_ids)

    out_path = Path(args.output) if args.output else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    n_correct = 0
    n_plus_pass = 0
    has_plus = False
    n_unstopped = 0
    total_ms = 0.0

    out_handle = out_path.open("w", encoding="utf-8") if out_path is not None else None
    try:
        for idx, item in enumerate(items, start=1):
            if is_base_ckpt:
                pspec = build_base_fewshot_prompt(
                    task_norm,
                    item,
                    backend.tokenizer,
                    args.model,
                    mask_id=backend.mask_id,
                    device=backend.device,
                    data_dir=args.data_dir,
                )
            else:
                pspec = build_prompt(
                    task_norm,
                    item,
                    backend.tokenizer,
                    args.model,
                    mask_id=backend.mask_id,
                    device=backend.device,
                )

            P = len(pspec.prompt_ids)
            sink: Optional[UncommitEventSink] = None
            provider = None
            if args.kv_cache == "prefix":
                assert kv_engine is not None
                sink = UncommitEventSink()
                provider = PrefixCacheProvider(
                    kv_engine, P=P, L=canvas_len, sink=sink, allow_attention_capture=need_attn
                )
            elif args.kv_cache == "dual":
                assert kv_engine is not None
                sink = UncommitEventSink()
                provider = HorizonDualCacheProvider(
                    kv_engine, P=P, L=canvas_len, sink=sink, allow_attention_capture=need_attn
                )
            elif not need_attn:
                provider = StockUncachedProvider(allow_attention_capture=False, P=P, L=canvas_len)

            if backend.device.type == "cuda":
                torch.cuda.synchronize(backend.device)
            t0 = time.perf_counter()

            if args.mode == "base":
                with base_structural_stop_context(backend, task=task_norm, item=item, vocab_tbl=vocab_tbl):
                    dec = decode_shore(
                        backend,
                        pspec.prompt_tensor,
                        canvas_len=canvas_len,
                        nfe_budget=args.steps,
                        variant=args.variant,
                        observation_provider=provider,
                        event_sink=sink,
                    )
            else:
                dec = decode_shore(
                    backend,
                    pspec.prompt_tensor,
                    canvas_len=canvas_len,
                    nfe_budget=args.steps,
                    variant=args.variant,
                    observation_provider=provider,
                    event_sink=sink,
                )

            if backend.device.type == "cuda":
                torch.cuda.synchronize(backend.device)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += lat_ms

            ev = evaluate_prediction(
                task_norm,
                item,
                dec["gen_text"],
                raw_text=dec["raw_text"],
                is_base=is_base_ckpt,
            )
            first_stop = next((j for j, tid in enumerate(dec["gen_ids"]) if tid in stop_set), canvas_len)
            unstopped = first_stop == canvas_len

            if ev["correct"]:
                n_correct += 1
            if ev.get("plus_pass") is not None:
                has_plus = True
                if ev["plus_pass"]:
                    n_plus_pass += 1
            if unstopped:
                n_unstopped += 1

            rec = {
                "question_id": item["question_id"],
                "benchmark_index": item["benchmark_index"],
                "task": task_norm,
                "split": split_norm,
                "model": args.model,
                "mode": args.mode,
                "variant": args.variant,
                "kv_cache": args.kv_cache,
                "canvas_len": canvas_len,
                "nfe": dec["nfe"],
                "latency_ms": round(lat_ms, 2),
                "effective_len": first_stop,
                "unstopped": unstopped,
                "correct": bool(ev["correct"]),
                "base_pass": ev.get("base_pass"),
                "plus_pass": ev.get("plus_pass"),
                "extracted_answer": ev.get("extracted_answer"),
                "gold_answer": ev.get("gold_answer"),
                "status": ev.get("status"),
                "gen_text": dec["gen_text"],
            }
            records.append(rec)
            if out_handle is not None:
                out_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_handle.flush()

            if idx % 10 == 0 or idx == len(items):
                acc_now = 100.0 * n_correct / idx
                print(
                    f"[{idx}/{len(items)}] {args.model} ({args.mode}) {task_norm}:{split_norm} "
                    f"{args.variant} kv={args.kv_cache} | acc={acc_now:.2f}% | "
                    f"mean_ms={total_ms / idx:.1f}",
                    flush=True,
                )
    finally:
        if out_handle is not None:
            out_handle.close()

    n_total = len(records)
    if not n_total:
        raise ValueError("Empty evaluation. Check --limit and sharding.")
    summary = {
        "model": args.model,
        "mode": args.mode,
        "task": task_norm,
        "split": split_norm,
        "variant": args.variant,
        "kv_cache": args.kv_cache,
        "canvas_len": canvas_len,
        "steps": args.steps,
        "count": len(records),
        "accuracy": round(100.0 * n_correct / n_total, 2),
        "base_accuracy_on_overlap": (
            round(100.0 * sum(r["base_pass"] for r in records) / n_total, 2) if has_plus else None
        ),
        "plus_accuracy": round(100.0 * n_plus_pass / n_total, 2) if has_plus else None,
        "unstopped_rate": round(100.0 * n_unstopped / n_total, 2),
        "mean_latency_ms": round(total_ms / n_total, 2),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
