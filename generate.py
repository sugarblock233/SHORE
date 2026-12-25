#!/usr/bin/env python3
"""Single-prompt parallel generation CLI for SHORE and SHORE-Fast."""

from __future__ import annotations

import argparse
import time
from typing import Optional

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


def _format_prompt(backend: ModelBackend, prompt: str, is_base: bool) -> torch.Tensor:
    if not is_base and hasattr(backend.tokenizer, "apply_chat_template"):
        rendered = backend.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if isinstance(rendered, str):
            prompt = rendered
    ids = list(backend.tokenizer.encode(prompt, add_special_tokens=False))
    return torch.tensor([ids], dtype=torch.long, device=backend.device)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate text with SHORE / SHORE-Fast on LLaDA or Dream.")
    p.add_argument("--model", choices=("llada", "dream"), default="llada", help="Backbone dLLM family.")
    p.add_argument("--model-path", type=str, default=None, help="Local path or HuggingFace Hub ID.")
    p.add_argument("--revision", type=str, default=None, help="Optional HuggingFace Hub commit revision.")
    p.add_argument("--base", action="store_true", help="Load unaligned Base checkpoint + structural stop horizon.")
    p.add_argument(
        "--base-task",
        choices=("gsm8k", "math500", "humaneval"),
        default="gsm8k",
        help="Task-specific structural stop cues for --base.",
    )
    p.add_argument(
        "--variant",
        choices=sorted(SHORE_ABLATION_SPECS.keys()),
        default="shore",
        help="Decoding variant (`shore`, `shore_fast`, `shore_core`, etc.).",
    )
    p.add_argument(
        "--kv-cache",
        choices=("none", "prefix", "dual"),
        default="none",
        help="KV caching mode (`none` uncached, `prefix` left-prefix KV, `dual` Horizon Active-Band Dual-KV).",
    )
    p.add_argument("--prompt", type=str, required=True, help="Input user prompt.")
    p.add_argument("--canvas-len", type=int, default=256, help="Generation canvas length L.")
    p.add_argument("--steps", type=int, default=64, help="Fixed forward pass budget B (NFE).")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mock", action="store_true", help="Run with lightweight deterministic mock model.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.canvas_len < 1:
        raise ValueError(f"--canvas-len must be >= 1, got {args.canvas_len}")
    if args.steps < 2:
        raise ValueError(f"--steps must be >= 2, got {args.steps}")

    if args.mock:
        backend = create_mock_backend(args.model, device="cpu")
    else:
        backend = ModelBackend.from_pretrained(
            args.model,
            args.model_path,
            is_base=args.base,
            device=args.device,
            revision=args.revision,
        )

    prompt_tensor = _format_prompt(backend, args.prompt, is_base=args.base)
    P = int(prompt_tensor.shape[1])
    if P < backend.delta:
        raise ValueError(
            f"Encoded prompt length P={P} must be >= delta={backend.delta} for {backend.model_family}. "
            "Provide a non-empty prompt."
        )
    L = int(args.canvas_len)

    spec = SHORE_ABLATION_SPECS[args.variant]
    need_attn = (spec.attn_repulsion_gamma is None) or (float(spec.attn_repulsion_gamma) != 0.0)

    sink: Optional[UncommitEventSink] = None
    provider = None
    if args.kv_cache == "prefix":
        sink = UncommitEventSink()
        provider = PrefixCacheProvider(
            make_kv_engine(backend), P=P, L=L, sink=sink, allow_attention_capture=need_attn
        )
    elif args.kv_cache == "dual":
        sink = UncommitEventSink()
        provider = HorizonDualCacheProvider(
            make_kv_engine(backend), P=P, L=L, sink=sink, allow_attention_capture=need_attn
        )
    elif not need_attn:
        provider = StockUncachedProvider(allow_attention_capture=False, P=P, L=L)

    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)
    t0 = time.perf_counter()

    if args.base:
        with base_structural_stop_context(backend, task=args.base_task):
            out = decode_shore(
                backend,
                prompt_tensor,
                canvas_len=L,
                nfe_budget=args.steps,
                variant=args.variant,
                observation_provider=provider,
                event_sink=sink,
            )
    else:
        out = decode_shore(
            backend,
            prompt_tensor,
            canvas_len=L,
            nfe_budget=args.steps,
            variant=args.variant,
            observation_provider=provider,
            event_sink=sink,
        )

    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    stop_set = set(backend.stop_token_ids)
    eff_len = next((i for i, t in enumerate(out["gen_ids"]) if t in stop_set), L)

    print(
        f"[{args.model} | variant={args.variant} | kv={args.kv_cache} | "
        f"NFE={out['nfe']} | L={L} (content={eff_len}) | {elapsed_ms:.1f} ms]"
    )
    print("-" * 80)
    print(out["gen_text"])


if __name__ == "__main__":
    main()
