"""Horizon-Guided Active-Band Dual KV Caching for SHORE & SHORE-Fast (Section 5.2 & Appendix G)."""

from __future__ import annotations

import math
import types
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backend import ModelBackend, forward_canvas_logits_and_last_attn, locate_transformer_blocks

DEFAULT_REFRESH_INTERVAL = 16
DEFAULT_PAD_MARGIN = 4
REOPEN_KINDS = ("stop_release", "paid_reopen", "surplus_revision")


def _capture_probs(
    q_rows: torch.Tensor,
    k_all: torch.Tensor,
    rel_lo: int,
    n_rows: int,
    P: int,
    L: int,
) -> torch.Tensor:
    """Head-averaged last-layer attention probabilities over `[0, T)`, sliced to `[P, P+L)`."""
    q_sub = q_rows[:, :, rel_lo : rel_lo + n_rows, :]
    k_rep = k_all
    if q_sub.size(1) != k_rep.size(1):
        rep = q_sub.size(1) // k_rep.size(1)
        k_rep = k_rep.repeat_interleave(rep, dim=1, output_size=q_sub.size(1))
    scores = torch.matmul(q_sub.float(), k_rep.float().transpose(-1, -2)) / math.sqrt(max(1, q_sub.size(-1)))
    return torch.softmax(scores, dim=-1)[0, :, :, P : P + L].mean(dim=0).detach()


class KVEngineBase:
    """Base KV engine storing compact `[1, n_kv_heads, T, head_dim]` K/V per layer."""

    family = "base"

    def __init__(self, backend: ModelBackend) -> None:
        self.backend = backend
        self.k_store: List[Optional[torch.Tensor]] = []
        self.v_store: List[Optional[torch.Tensor]] = []
        self.T: Optional[int] = None
        self.generation: int = 0
        self.written_mask: Optional[torch.Tensor] = None
        self.capture_calls: int = 0

    def reset(self) -> None:
        self.k_store = [None] * len(self.k_store)
        self.v_store = [None] * len(self.v_store)
        self.T = None
        self.generation = 0
        self.written_mask = None
        self.capture_calls = 0
        self._reset_extra()

    def _reset_extra(self) -> None:
        pass

    @property
    def ready(self) -> bool:
        return self.T is not None

    def _no_cache_kwargs(self) -> Dict[str, Any]:
        b = self.backend
        if getattr(b, "_accepts_var_kw", True) or "use_cache" in getattr(b, "_accepted_kw_names", set()):
            return {"use_cache": False}
        return {}

    def forward_rows(
        self,
        x: torch.Tensor,
        a: int,
        b: int,
        *,
        warm: bool,
        capture: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        T = int(x.shape[1])
        if warm:
            if (a, b) != (0, T):
                raise ValueError(f"warm forward must cover [0, {T}), got [{a}, {b})")
        else:
            if not self.ready or self.T != T:
                raise RuntimeError("incremental forward without a valid K/V store")
            if not (0 <= a < b <= T):
                raise ValueError(f"bad region [{a}, {b}) for T={T}")
        if capture is not None:
            if not (a <= capture[0] and capture[0] + capture[1] <= b):
                raise ValueError(f"capture rows {capture[:2]} outside query rows [{a}, {b})")
            self.capture_calls += 1
        captured: List[Optional[torch.Tensor]] = [None]
        raw = self._call(x, a, b, warm=warm, capture=capture, captured=captured)
        self.generation += 1
        if warm:
            self.T = T
            self.written_mask = torch.ones(T, dtype=torch.bool, device="cpu")
        return raw, captured[0]

    def _call(
        self,
        x: torch.Tensor,
        a: int,
        b: int,
        *,
        warm: bool,
        capture: Optional[Tuple[int, int, int, int]],
        captured: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        raise NotImplementedError


class LLaDAKVEngine(KVEngineBase):
    """LLaDA KV Engine with cached rotary `(sin, cos)` tables and native GQA SDPA."""

    family = "llada"

    def __init__(self, backend: ModelBackend) -> None:
        super().__init__(backend)
        blocks = locate_transformer_blocks(backend.model)
        if not blocks or not all(
            hasattr(blk, "attention") and hasattr(blk, "rotary_emb") and hasattr(blk, "attn_out")
            for blk in blocks
        ):
            raise TypeError("not a stock LLaDA block stack")
        self.blocks = blocks
        self.k_store = [None] * len(blocks)
        self.v_store = [None] * len(blocks)
        self._rope_T: Optional[int] = None
        self._pos_sin: Optional[torch.Tensor] = None
        self._pos_cos: Optional[torch.Tensor] = None

    def _reset_extra(self) -> None:
        self._rope_T = None
        self._pos_sin = None
        self._pos_cos = None

    def _apply_cached_rope(
        self, rot: nn.Module, q: torch.Tensor, k: torch.Tensor, a: int, b: int, T: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_in, k_in = (q.float(), k.float()) if rot.config.rope_full_precision else (q, k)
        with torch.autocast(q.device.type, enabled=False):
            if self._rope_T != T or self._pos_sin is None or self._pos_cos is None:
                ps, pc = rot.get_rotary_embedding(T, q_in.device)
                self._pos_sin = ps.type_as(q_in)
                self._pos_cos = pc.type_as(q_in)
                self._rope_T = T
            sin_ab = self._pos_sin[:, :, a:b, :]
            cos_ab = self._pos_cos[:, :, a:b, :]
            q_out = rot.apply_rotary_pos_emb(sin_ab, cos_ab, q_in)
            k_out = rot.apply_rotary_pos_emb(sin_ab, cos_ab, k_in)
        return q_out.type_as(q), k_out.type_as(k)

    def _attention_fn(
        self,
        i: int,
        a: int,
        b: int,
        T: int,
        warm: bool,
        capture: Optional[Tuple[int, int, int, int]],
        captured: List[Optional[torch.Tensor]],
    ) -> Callable[..., Any]:
        blk = self.blocks[i]
        last = i == len(self.blocks) - 1
        n_heads = int(blk.config.n_heads)
        n_kv = int(blk.config.effective_n_kv_heads)
        use_gqa = n_heads != n_kv

        def attention(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attention_bias: Optional[torch.Tensor] = None,
            layer_past: Any = None,
            use_cache: bool = False,
        ) -> Tuple[torch.Tensor, None]:
            if layer_past is not None or use_cache or attention_bias is not None:
                raise RuntimeError("LLaDAKVEngine expects stock no-cache, no-bias call")
            B_, T_, C = q.size()
            dtype = k.dtype
            if blk.q_norm is not None and blk.k_norm is not None:
                q = blk.q_norm(q).to(dtype=dtype)
                k = blk.k_norm(k).to(dtype=dtype)
            hd = C // n_heads
            q = q.view(B_, T_, n_heads, hd).transpose(1, 2)
            k = k.view(B_, T_, n_kv, hd).transpose(1, 2)
            v = v.view(B_, T_, n_kv, hd).transpose(1, 2)
            q, k = self._apply_cached_rope(blk.rotary_emb, q, k, a, b, T)
            if warm:
                self.k_store[i], self.v_store[i] = k, v
                k_all, v_all = k, v
            else:
                assert self.k_store[i] is not None and self.v_store[i] is not None
                self.k_store[i][:, :, a:b] = k
                self.v_store[i][:, :, a:b] = v
                k_all, v_all = self.k_store[i], self.v_store[i]
            if last and capture is not None:
                captured[0] = _capture_probs(q, k_all, capture[0] - a, capture[1], capture[2], capture[3])
            att = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=None, dropout_p=0.0, is_causal=False, enable_gqa=use_gqa
            )
            att = att.transpose(1, 2).contiguous().view(B_, T_, C)
            return blk.attn_out(att), None

        return attention

    def _call(
        self,
        x: torch.Tensor,
        a: int,
        b: int,
        *,
        warm: bool,
        capture: Optional[Tuple[int, int, int, int]],
        captured: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        T = int(x.shape[1])
        saved = [blk.__dict__.get("attention") for blk in self.blocks]
        try:
            for i, blk in enumerate(self.blocks):
                blk.attention = self._attention_fn(i, a, b, T, warm, capture, captured)
            out = self.backend.model(x[:, a:b], **self._no_cache_kwargs())
        finally:
            for blk, prev in zip(self.blocks, saved):
                if prev is None:
                    blk.__dict__.pop("attention", None)
                else:
                    blk.attention = prev
        return out.logits if hasattr(out, "logits") else out[0]


class DreamKVEngine(KVEngineBase):
    """Dream KV Engine with native GQA SDPA (`enable_gqa=True`, zero `repeat_kv`) and cached RoPE."""

    family = "dream"

    def __init__(self, backend: ModelBackend) -> None:
        super().__init__(backend)
        layers = locate_transformer_blocks(backend.model)
        if not layers or not all(hasattr(lyr, "self_attn") and hasattr(lyr.self_attn, "q_proj") for lyr in layers):
            raise TypeError("not a stock Dream decoder stack")
        self.layers = layers
        g = layers[0].self_attn.__class__.forward.__globals__
        self.apply_rope = g["apply_rotary_pos_emb"]
        self.k_store = [None] * len(layers)
        self.v_store = [None] * len(layers)
        self._rope_T: Optional[int] = None
        self._cos_full: Optional[torch.Tensor] = None
        self._sin_full: Optional[torch.Tensor] = None
        self._pos_grid: Optional[torch.Tensor] = None

    def _reset_extra(self) -> None:
        self._rope_T = None
        self._cos_full = None
        self._sin_full = None
        self._pos_grid = None

    def _forward_fn(
        self,
        i: int,
        a: int,
        b: int,
        T: int,
        warm: bool,
        capture: Optional[Tuple[int, int, int, int]],
        captured: List[Optional[torch.Tensor]],
    ) -> Callable[..., Any]:
        sa = self.layers[i].self_attn
        last = i == len(self.layers) - 1
        use_gqa = int(sa.num_heads) != int(sa.num_key_value_heads)

        def forward(
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            past_key_value: Any = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: Any = None,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            **_: Any,
        ) -> Any:
            if past_key_value is not None or use_cache or output_attentions:
                raise RuntimeError("DreamKVEngine expects stock no-cache Dream attention call")
            if attention_mask is not None:
                raise RuntimeError("DreamKVEngine supports singleton calls (attention_mask=None)")
            bsz, q_len, _ = hidden_states.size()
            q = sa.q_proj(hidden_states).view(bsz, q_len, sa.num_heads, sa.head_dim).transpose(1, 2)
            k = sa.k_proj(hidden_states).view(bsz, q_len, sa.num_key_value_heads, sa.head_dim).transpose(1, 2)
            v = sa.v_proj(hidden_states).view(bsz, q_len, sa.num_key_value_heads, sa.head_dim).transpose(1, 2)

            if warm:
                if i == 0 or self._rope_T != T or self._cos_full is None or self._sin_full is None:
                    if position_embeddings is not None:
                        cos_f, sin_f = position_embeddings
                    else:
                        cos_f, sin_f = sa.rotary_emb(v, position_ids)
                    self._cos_full = cos_f
                    self._sin_full = sin_f
                    self._rope_T = T
                cos_ab, sin_ab = self._cos_full, self._sin_full
            else:
                assert self._cos_full is not None and self._sin_full is not None
                cos_ab = self._cos_full[:, a:b, :]
                sin_ab = self._sin_full[:, a:b, :]

            q, k = self.apply_rope(q, k, cos_ab, sin_ab)
            if warm:
                self.k_store[i], self.v_store[i] = k, v
                k_all, v_all = k, v
            else:
                assert self.k_store[i] is not None and self.v_store[i] is not None
                self.k_store[i][:, :, a:b] = k
                self.v_store[i][:, :, a:b] = v
                k_all, v_all = self.k_store[i], self.v_store[i]

            if last and capture is not None:
                captured[0] = _capture_probs(q, k_all, capture[0] - a, capture[1], capture[2], capture[3])

            out = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=None, dropout_p=0.0, is_causal=False, enable_gqa=use_gqa
            )
            out = out.transpose(1, 2).contiguous().view(bsz, q_len, sa.hidden_size)
            return sa.o_proj(out), None, past_key_value

        return forward

    def _call(
        self,
        x: torch.Tensor,
        a: int,
        b: int,
        *,
        warm: bool,
        capture: Optional[Tuple[int, int, int, int]],
        captured: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        T = int(x.shape[1])
        if self._pos_grid is None or self._pos_grid.shape[1] != T or self._pos_grid.device != x.device:
            self._pos_grid = torch.arange(T, device=x.device, dtype=torch.long).unsqueeze(0)
        saved = [lyr.self_attn.__dict__.get("forward") for lyr in self.layers]
        try:
            for i, lyr in enumerate(self.layers):
                lyr.self_attn.forward = self._forward_fn(i, a, b, T, warm, capture, captured)
            if warm:
                out = self.backend.model(x, position_ids=self._pos_grid, **self._no_cache_kwargs())
            else:
                out = self.backend.model(x[:, a:b], position_ids=self._pos_grid[:, a:b], **self._no_cache_kwargs())
        finally:
            for lyr, prev in zip(self.layers, saved):
                if prev is None:
                    lyr.self_attn.__dict__.pop("forward", None)
                else:
                    lyr.self_attn.forward = prev
        return out.logits if hasattr(out, "logits") else out[0]


class MockKVEngine(KVEngineBase):
    """Lightweight KV engine for `MockDiffusionModel` offline unit testing."""

    family = "mock"

    def __init__(self, backend: ModelBackend) -> None:
        super().__init__(backend)
        m = backend.model
        if not all(hasattr(m, n) for n in ("embed_tokens", "pos_proj", "q_proj", "k_proj", "v_proj", "lm_head")):
            raise TypeError("not a MockDiffusionModel")
        self.k_store = [None]
        self.v_store = [None]
        self.last_stored_tokens: Optional[torch.Tensor] = None

    def _reset_extra(self) -> None:
        self.last_stored_tokens = None

    def _call(
        self,
        x: torch.Tensor,
        a: int,
        b: int,
        *,
        warm: bool,
        capture: Optional[Tuple[int, int, int, int]],
        captured: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        m = self.backend.model
        engine = self
        T = int(x.shape[1])

        def forward(input_ids: torch.Tensor, **_: Any) -> Any:
            h = m.embed_tokens(input_ids)
            bsz, seq_len, dim = h.shape
            pos_idx = torch.arange(a, b, device=h.device, dtype=torch.float32).unsqueeze(-1)
            freq = torch.arange(dim, device=h.device, dtype=torch.float32).unsqueeze(0) + 1.0
            pos_emb = (0.05 * torch.sin(pos_idx / (4.0 + freq))).to(h.dtype).unsqueeze(0)
            h = h + m.pos_proj(pos_emb)
            n_heads = m.config.num_attention_heads
            hd = dim // n_heads
            q = m.q_proj(h).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
            k = m.k_proj(h).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
            v = m.v_proj(h).view(bsz, seq_len, n_heads, hd).transpose(1, 2)
            if warm:
                engine.k_store[0], engine.v_store[0] = k, v
                engine.last_stored_tokens = x[0].detach().clone()
            else:
                assert engine.k_store[0] is not None and engine.v_store[0] is not None
                engine.k_store[0][:, :, a:b] = k
                engine.v_store[0][:, :, a:b] = v
                assert engine.last_stored_tokens is not None and engine.last_stored_tokens.numel() == T
                engine.last_stored_tokens[a:b] = x[0, a:b].detach()
            k_all, v_all = engine.k_store[0], engine.v_store[0]
            if capture is not None:
                captured[0] = _capture_probs(q, k_all, capture[0] - a, capture[1], capture[2], capture[3])
            ctx = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
            return types.SimpleNamespace(logits=m.lm_head(h + ctx))

        saved = m.__dict__.get("forward")
        try:
            m.forward = forward
            out = self.backend.model(x[:, a:b])
        finally:
            if saved is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = saved
        return out.logits


def make_kv_engine(backend: ModelBackend) -> KVEngineBase:
    """Instantiate the matching KV engine (`LLaDAKVEngine`, `DreamKVEngine`, or `MockKVEngine`)."""
    for cls in (LLaDAKVEngine, DreamKVEngine, MockKVEngine):
        try:
            eng = cls(backend)
        except TypeError:
            continue
        if cls is LLaDAKVEngine and backend.model_family != "llada":
            continue
        if cls is DreamKVEngine and backend.model_family != "dream":
            continue
        return eng
    raise TypeError(f"Unsupported model class {type(backend.model).__name__} ({backend.model_family})")


class UncommitEventSink:
    """Event sink detecting slot reopen/release transitions so KV caches refresh cleanly."""

    __slots__ = ("dirty", "n_uncommit_events")

    def __init__(self) -> None:
        self.dirty = False
        self.n_uncommit_events = 0

    def __call__(self, event: Dict[str, Any]) -> None:
        if event["kind"] in REOPEN_KINDS:
            pos = event.get("positions")
            if pos is not None and pos.numel() > 0:
                self.dirty = True
                self.n_uncommit_events += 1

    def consume(self) -> bool:
        was = self.dirty
        self.dirty = False
        return was


class StockUncachedProvider:
    """Uncached BF16 observation provider (`allow_attention_capture=False` for `SHORE-Fast`)."""

    def __init__(self, *, allow_attention_capture: bool, P: int, L: int) -> None:
        self.allow_attention_capture = bool(allow_attention_capture)
        self.P = int(P)
        self.L = int(L)
        self.total_query_rows: int = 0
        self.total_canvas_query_rows: int = 0
        self.warm_calls: int = 0
        self.inc_calls: int = 0

    def __call__(
        self, backend: ModelBackend, x: torch.Tensor, P: int, L: int, *, capture_attention: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        cap = bool(capture_attention and self.allow_attention_capture)
        lg, at = forward_canvas_logits_and_last_attn(backend, x, P, L, capture_attention=cap)
        self.total_query_rows += int(x.shape[1])
        self.total_canvas_query_rows += int(L)
        return lg, at


class PrefixCacheProvider:
    """Prefix-only KV reuse over `[P - delta, P + L)` (`SHORE + Prefix-KV`)."""

    def __init__(
        self,
        engine: KVEngineBase,
        *,
        P: int,
        L: int,
        sink: Optional[UncommitEventSink] = None,
        allow_attention_capture: bool = True,
    ) -> None:
        self.engine = engine
        self.P, self.L = int(P), int(L)
        self.sink = sink if sink is not None else UncommitEventSink()
        self.allow_attention_capture = bool(allow_attention_capture)
        self.last_x: Optional[torch.Tensor] = None
        self.warm_calls: int = 0
        self.inc_calls: int = 0
        self.total_query_rows: int = 0
        self.total_canvas_query_rows: int = 0
        self.refresh_reasons: Counter = Counter()
        engine.reset()

    def _refresh_reason(self, x: torch.Tensor, mask_id: int) -> Optional[str]:
        uncommit_ev = self.sink.consume()
        if not self.engine.ready or self.last_x is None:
            return "init"
        if uncommit_ev:
            return "uncommit_event"
        if x.shape != self.last_x.shape:
            return "shape_change"
        P, L = self.P, self.L
        prev, cur = self.last_x[0], x[0]
        if not torch.equal(prev[:P], cur[:P]) or not torch.equal(prev[P + L :], cur[P + L :]):
            return "out_of_span_edit"
        c_prev, c_cur = prev[P : P + L], cur[P : P + L]
        changed = c_prev != c_cur
        if bool((changed & (c_cur == mask_id)).any().item()):
            return "uncommit"
        if bool((changed & (c_prev != mask_id)).any().item()):
            return "rewrite"
        return None

    def __call__(
        self, backend: ModelBackend, x: torch.Tensor, P: int, L: int, *, capture_attention: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert int(P) == self.P and int(L) == self.L
        delta = int(backend.delta)
        if P < delta:
            raise ValueError(f"prompt length {P} < delta {delta}")
        T = int(x.shape[1])
        q_lo = P - delta
        do_cap = bool(capture_attention and self.allow_attention_capture)
        capture = (q_lo, L, P, L) if do_cap else None
        reason = self._refresh_reason(x, backend.mask_id)
        if reason is not None:
            raw, attn = self.engine.forward_rows(x, 0, T, warm=True, capture=capture)
            logits = raw[0, q_lo : q_lo + L].float()
            self.warm_calls += 1
            self.refresh_reasons[reason] += 1
            self.total_query_rows += T
        else:
            raw, attn = self.engine.forward_rows(x, q_lo, P + L, warm=False, capture=capture)
            logits = raw[0, 0:L].float()
            self.inc_calls += 1
            self.total_query_rows += (P + L) - q_lo
        self.total_canvas_query_rows += L
        del raw
        self.last_x = x.detach().clone()
        return logits, attn


class HorizonDualCacheProvider:
    """Two-sided Horizon-Guided Active-Band Dual KV Cache (`SHORE + Dual-KV` & `SHORE-Fast + Dual-KV`).

    Freezes both the committed left prefix `[0 : P + s_act - delta)` AND the horizon-padded `<eos>` tail
    `[P + e_act : P + L)` once newly written slots have pushed fresh K/V into `k_store`/`v_store`,
    running Transformer blocks + `lm_head` strictly on the active band `[P + s_act - delta, P + e_act)`.
    """

    def __init__(
        self,
        engine: KVEngineBase,
        *,
        P: int,
        L: int,
        sink: Optional[UncommitEventSink] = None,
        allow_attention_capture: bool = True,
        refresh_interval: int = DEFAULT_REFRESH_INTERVAL,
        pad_margin: int = DEFAULT_PAD_MARGIN,
    ) -> None:
        self.engine = engine
        self.P, self.L = int(P), int(L)
        self.sink = sink if sink is not None else UncommitEventSink()
        self.allow_attention_capture = bool(allow_attention_capture)
        self.refresh_interval = int(refresh_interval)
        self.pad_margin = int(pad_margin)
        self.last_x: Optional[torch.Tensor] = None
        self.cached_logits: Optional[torch.Tensor] = None
        self.cached_attn: Optional[torch.Tensor] = None
        self.steps_since_warm: int = 0
        self.warm_calls: int = 0
        self.inc_calls: int = 0
        self.total_query_rows: int = 0
        self.total_canvas_query_rows: int = 0
        self.refresh_reasons: Counter = Counter()
        self.band_spans: List[Tuple[int, int]] = []
        engine.reset()

    def _refresh_reason(self, x: torch.Tensor, mask_id: int) -> Optional[str]:
        uncommit_ev = self.sink.consume()
        if not self.engine.ready or self.last_x is None or self.cached_logits is None:
            return "init"
        if uncommit_ev:
            return "uncommit_event"
        if x.shape != self.last_x.shape:
            return "shape_change"
        P, L = self.P, self.L
        prev, cur = self.last_x[0], x[0]
        if not torch.equal(prev[:P], cur[:P]) or not torch.equal(prev[P + L :], cur[P + L :]):
            return "out_of_span_edit"
        c_prev, c_cur = prev[P : P + L], cur[P : P + L]
        changed = c_prev != c_cur
        if bool((changed & (c_cur == mask_id)).any().item()):
            return "uncommit"
        if bool((changed & (c_prev != mask_id)).any().item()):
            return "rewrite"
        if self.refresh_interval > 0 and self.steps_since_warm >= self.refresh_interval:
            return "periodic_refresh"
        return None

    def __call__(
        self, backend: ModelBackend, x: torch.Tensor, P: int, L: int, *, capture_attention: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert int(P) == self.P and int(L) == self.L
        delta = int(backend.delta)
        if P < delta:
            raise ValueError(f"prompt length {P} < delta {delta}")
        T = int(x.shape[1])
        q_lo_full = P - delta
        do_cap = bool(capture_attention and self.allow_attention_capture)
        reason = self._refresh_reason(x, backend.mask_id)
        if do_cap and reason is None and self.cached_attn is None:
            reason = "attn_cache_init"

        if reason is not None:
            cap_full = (q_lo_full, L, P, L) if do_cap else None
            raw, attn = self.engine.forward_rows(x, 0, T, warm=True, capture=cap_full)
            self.cached_logits = raw[0, q_lo_full : q_lo_full + L].detach().clone()
            self.cached_attn = attn.detach().clone() if attn is not None else None
            self.steps_since_warm = 1
            self.warm_calls += 1
            self.refresh_reasons[reason] += 1
            self.total_query_rows += T
            self.total_canvas_query_rows += L
            self.band_spans.append((0, L))
            del raw
        else:
            assert self.last_x is not None and self.cached_logits is not None
            c_prev = self.last_x[0, P : P + L]
            c_cur = x[0, P : P + L]
            active_or_dirty = (c_cur == backend.mask_id) | (c_cur != c_prev)
            if bool(active_or_dirty.any().item()):
                nz = active_or_dirty.nonzero(as_tuple=False).squeeze(-1)
                lo = int(nz[0].item())
                hi = int(nz[-1].item()) + 1
                s_act = max(0, lo - self.pad_margin)
                e_act = min(L, hi + self.pad_margin)
            else:
                s_act, e_act = 0, min(L, 8)
            n_act = e_act - s_act
            a = P + s_act - delta
            b = P + e_act
            cap_inc = (a, n_act, P, L) if do_cap else None
            raw, attn_sub = self.engine.forward_rows(x, a, b, warm=False, capture=cap_inc)
            self.cached_logits[s_act:e_act] = raw[0, 0:n_act].detach()
            if do_cap and attn_sub is not None:
                assert self.cached_attn is not None
                self.cached_attn[s_act:e_act, :] = attn_sub.detach()
            self.steps_since_warm += 1
            self.inc_calls += 1
            self.total_query_rows += b - a
            self.total_canvas_query_rows += n_act
            self.band_spans.append((s_act, e_act))
            del raw

        self.last_x = x.detach().clone()
        out_logits = self.cached_logits.float()
        out_attn = self.cached_attn if do_cap else None
        return out_logits, out_attn
