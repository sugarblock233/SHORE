"""Structural stop horizon `tilde{z}_j` for unaligned Base diffusion LLMs (Section 5.2 & Appendix E.3)."""

from __future__ import annotations

import re
from bisect import bisect_right
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .backend import ModelBackend
from .sampler import _ACTIVE_Z_OVERRIDE_FN


class BaseVocabStopTable:
    """Precomputed vocabulary partition for Base pure-newline suffixes & rollover triggers."""

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        stop_ids: Sequence[int],
        mask_id: int,
        device: torch.device,
    ) -> None:
        self.vocab_size = int(vocab_size)
        stop_set = set(int(s) for s in stop_ids) | {int(mask_id)}

        tok_limit = int(vocab_size)
        try:
            tok_len = len(tokenizer)
            tok_limit = min(tok_limit, int(tok_len)) if tok_len > 0 else tok_limit
        except Exception:
            pass

        pieces: List[str] = [""] * tok_limit
        if hasattr(tokenizer, "batch_decode"):
            try:
                batch = tokenizer.batch_decode([[i] for i in range(tok_limit)], skip_special_tokens=False)
                if len(batch) == tok_limit:
                    pieces = [str(s) for s in batch]
            except Exception:
                pieces = [str(tokenizer.decode([i], skip_special_tokens=False)) for i in range(tok_limit)]
        else:
            for i in range(tok_limit):
                pieces[i] = str(tokenizer.decode([i], skip_special_tokens=False))

        ws_nl: List[int] = []
        ws_2nl: List[int] = []
        ws_3nl: List[int] = []
        math_roll_heads: List[int] = []
        mbpp_roll_heads: List[int] = []

        for tid, s in enumerate(pieces):
            if tid in stop_set:
                pieces[tid] = ""
                continue
            if not s:
                continue
            if ("\n" in s) and all(ch in " \t\r\n" for ch in s):
                ws_nl.append(tid)
                nl_c = s.count("\n")
                if nl_c >= 2:
                    ws_2nl.append(tid)
                if nl_c >= 3:
                    ws_3nl.append(tid)
            s_low = s.strip().lower()
            if s_low in ("question", "question:", "problem", "problem:", "q:"):
                math_roll_heads.append(tid)
            if s_low in ("[done]", "done", "task", "task:", "you"):
                mbpp_roll_heads.append(tid)

        self.id_to_piece = pieces
        self.tok_limit = tok_limit
        self.ws_nl_t = torch.tensor(ws_nl, dtype=torch.long, device=device)
        self.ws_2nl_t = torch.tensor(ws_2nl, dtype=torch.long, device=device)
        self.ws_3nl_t = torch.tensor(ws_3nl, dtype=torch.long, device=device)
        self.math_roll_t = torch.tensor(math_roll_heads, dtype=torch.long, device=device)
        self.mbpp_roll_t = torch.tensor(mbpp_roll_heads, dtype=torch.long, device=device)


_VOCAB_TABLE_CACHE: Dict[Tuple[int, int, str], BaseVocabStopTable] = {}


def get_base_vocab_table(backend: ModelBackend, vocab_size: Optional[int] = None) -> BaseVocabStopTable:
    v_sz = int(vocab_size if vocab_size is not None else backend.vocab_size)
    key = (id(backend.tokenizer), v_sz, str(backend.device))
    tbl = _VOCAB_TABLE_CACHE.get(key)
    if tbl is None:
        tbl = BaseVocabStopTable(
            backend.tokenizer,
            vocab_size=v_sz,
            stop_ids=backend.stop_token_ids,
            mask_id=backend.mask_id,
            device=backend.device,
        )
        _VOCAB_TABLE_CACHE[key] = tbl
    return tbl


def compute_base_structural_stop_evidence(
    *,
    vocab_tbl: BaseVocabStopTable,
    logits_c: torch.Tensor,
    canvas_tokens: torch.Tensor,
    stop_ids_t: torch.Tensor,
    mask_id: int,
    task: str,
    item: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Compute Base structural stop evidence `tilde{z}_j` fed into Equation (1)."""
    L = int(logits_c.shape[0])
    device = logits_c.device

    logits_m = logits_c.clone()
    logits_m[:, int(mask_id)] = -1e9
    p = F.softmax(logits_m, dim=-1)
    lp = F.log_softmax(logits_m, dim=-1)
    H = (-(p * lp).sum(dim=-1)).clamp_min(0.0)
    p1, top1 = p.max(dim=-1)

    z_eos = p[:, stop_ids_t].sum(dim=-1).clamp(0.0, 1.0)
    if L == 0:
        return z_eos

    masked = canvas_tokens == int(mask_id)
    is_stop_comm = (~masked) & torch.isin(canvas_tokens, stop_ids_t)
    is_content_comm = (~masked) & (~is_stop_comm)
    is_stop_top1 = torch.isin(top1, stop_ids_t)

    content_idx = torch.nonzero(is_content_comm, as_tuple=False).flatten()
    c_last = int(content_idx[-1].item()) if content_idx.numel() > 0 else -1

    # 1. Sustained multi-newline / EOS tail mass s_j^tail
    p_nl = p[:, vocab_tbl.ws_nl_t].sum(dim=-1) if vocab_tbl.ws_nl_t.numel() > 0 else torch.zeros(L, device=device)
    p_nl2 = (
        p[:, vocab_tbl.ws_2nl_t].sum(dim=-1) if vocab_tbl.ws_2nl_t.numel() > 0 else torch.zeros(L, device=device)
    )
    p_nl3 = (
        p[:, vocab_tbl.ws_3nl_t].sum(dim=-1) if vocab_tbl.ws_3nl_t.numel() > 0 else torch.zeros(L, device=device)
    )
    p_atom = (p_nl + z_eos).clamp(0.0, 1.0)
    p_atom2 = (p_nl2 + z_eos).clamp(0.0, 1.0)

    s_tail = p_nl3.clone()
    if L >= 3:
        t3 = torch.minimum(p_atom[:-2], torch.minimum(p_atom[1:-1], p_atom[2:]))
        s_tail[:-2] = torch.maximum(s_tail[:-2], t3)
        s_tail[-2] = torch.maximum(s_tail[-2], torch.minimum(p_atom[-2], p_atom[-1]))
        s_tail[-1] = torch.maximum(s_tail[-1], s_tail[-2])
    elif L == 2:
        pair_min = torch.minimum(p_atom[0], p_atom[1])
        s_tail = torch.maximum(s_tail, pair_min)

    if L >= 2:
        t2_next = torch.minimum(p_atom2[:-1], p_atom[1:])
        s_tail[:-1] = torch.maximum(s_tail[:-1], t2_next)
        s_tail[-1] = torch.maximum(s_tail[-1], torch.minimum(s_tail[-2], p_atom[-1]))

    # 2. Point-delimiter hazard d_u -> absorbing survival Z_surv = 1 - cumprod(1 - d_u)
    d = torch.zeros(L, dtype=torch.float32, device=device)
    eos_spike = is_stop_comm | (masked & is_stop_top1 & (z_eos >= 0.25)) | (masked & (z_eos >= 0.45))
    d = torch.where(eos_spike, torch.maximum(d, torch.maximum(z_eos, torch.full_like(z_eos, 0.82))), d)
    d = torch.where(s_tail >= 0.45, torch.maximum(d, s_tail), d)

    if task in ("gsm8k", "math500") and L >= 2 and vocab_tbl.math_roll_t.numel() > 0:
        p_head = p[:, vocab_tbl.math_roll_t].sum(dim=-1)
        soft_r = torch.minimum(p_atom[:-1], p_head[1:])
        d[:-1] = torch.where(soft_r >= 0.45, torch.maximum(d[:-1], soft_r), d[:-1])
    elif task == "mbpp" and L >= 2 and vocab_tbl.mbpp_roll_t.numel() > 0:
        p_head = p[:, vocab_tbl.mbpp_roll_t].sum(dim=-1)
        soft_r = torch.minimum(p_atom[:-1], p_head[1:])
        d[:-1] = torch.where(soft_r >= 0.45, torch.maximum(d[:-1], soft_r), d[:-1])

    seq_tok = torch.where(masked, top1, canvas_tokens).detach().cpu().tolist()
    slot_starts: List[int] = [0] * L
    parts: List[str] = []
    cur = 0
    id_to_piece = vocab_tbl.id_to_piece
    tok_limit = vocab_tbl.tok_limit
    for j, tid in enumerate(seq_tok):
        slot_starts[j] = cur
        piece = id_to_piece[tid] if 0 <= tid < tok_limit else ""
        parts.append(piece)
        cur += len(piece)
    joined = "".join(parts)

    j_roll_best: Optional[int] = None
    trig_lo_best = 0
    trig_hi_best = 1
    if joined and cur > 0:
        candidates: List[Tuple[int, int, int, int]] = []
        if task == "gsm8k":
            m1 = re.search(r"\n+\s*(?:Question|Q|Problem|user|assistant)\s*:", joined)
            if m1 is not None:
                candidates.append((m1.start(), m1.start(), m1.end(), 1))
            m2 = re.search(
                r"####\s*-?\d[\d,]*(?:\.\d+)?(?=[ \t]*(?:\n+|#|(?:Thread|Problem|Question|user|assistant)\b))",
                joined,
            )
            if m2 is not None and m2.end() < cur:
                candidates.append((m2.end(), m2.end(), min(cur, m2.end() + 8), 0))
        elif task == "math500":
            m1 = re.search(r"\n+\s*(?:Problem|Question|user|assistant)\s*:", joined)
            if m1 is not None:
                candidates.append((m1.start(), m1.start(), m1.end(), 1))
            m2 = re.search(
                r"\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}(?:\s*(?:\\\]|\$))?"
                r"(?=\s*(?:\n+\s*#|(?:user|assistant|Problem|Question)\s*:))",
                joined,
            )
            if m2 is not None and m2.end() < cur:
                candidates.append((m2.end(), m2.end(), min(cur, m2.end() + 8), 0))
        elif task == "mbpp":
            m1 = re.search(r"\[DONE\]|\n+\s*(?:You are an expert|Task\s*:|(?:user|assistant)\s*:)", joined)
            if m1 is not None:
                candidates.append((m1.start(), m1.start(), m1.end(), 1))
        elif task == "humaneval":
            entry = str((item or {}).get("entry_point", ""))
            redefined = bool(
                entry and re.search(rf"^\s*def\s+{re.escape(entry)}\b", joined, flags=re.MULTILINE)
            )
            if not redefined:
                m1 = re.search(
                    r"\n(?=def |class |if __name__|if name ==|print\(|assert |```|# In\[|(?:user|assistant)\s*:)"
                    r"|```(?=\s*(?:\n|assistant|The corrected|Here is))",
                    joined,
                )
                if m1 is not None:
                    candidates.append((m1.start(), m1.start(), max(m1.start() + 1, m1.end()), 1))

        if candidates:
            cut_c, trig_s, trig_e, adv_nonws = min(candidates, key=lambda t: t[0])
            c_clamped = max(0, min(cur - 1, cut_c))
            j_start = max(0, min(L - 1, bisect_right(slot_starts, c_clamped) - 1))
            start_piece = parts[j_start]
            if adv_nonws and start_piece and not all(ch in " \t\r\n" for ch in start_piece):
                j_roll_best = min(L - 1, j_start + 1)
            else:
                j_roll_best = j_start
            t_s = max(0, min(cur - 1, trig_s))
            t_e = max(t_s, min(cur - 1, trig_e - 1))
            trig_lo_best = max(0, min(L - 1, bisect_right(slot_starts, t_s) - 1))
            trig_hi_best = min(L, max(trig_lo_best + 1, bisect_right(slot_starts, t_e)))

    if j_roll_best is not None:
        eff_conf = torch.where(
            masked[trig_lo_best:trig_hi_best],
            p1[trig_lo_best:trig_hi_best],
            torch.ones_like(p1[trig_lo_best:trig_hi_best]),
        )
        trig_conf = float(eff_conf.mean().item()) if eff_conf.numel() > 0 else 0.0
        if trig_conf >= 0.35:
            d_roll = max(0.82, min(0.99, trig_conf))
            if d[j_roll_best] < d_roll:
                d[j_roll_best] = d_roll

    d = torch.where(is_content_comm, torch.zeros_like(d), d)
    if c_last >= 0:
        d[: c_last + 1] = 0.0
    z_surv = 1.0 - torch.cumprod(1.0 - d.clamp(0.0, 0.99), dim=0)

    # 3. Sliding frontier ignorance prior on ungrounded far-field masks
    h_look = min(80, max(48, L // 4))
    idx_grid = torch.arange(L, device=device)
    is_ws_nl_top1 = (
        torch.isin(top1, vocab_tbl.ws_nl_t)
        if vocab_tbl.ws_nl_t.numel() > 0
        else torch.zeros(L, dtype=torch.bool, device=device)
    )
    sharp_content = (p1 >= 0.92) & (H <= 0.20) & (~is_stop_top1) & (~is_ws_nl_top1)
    far_field = masked & (idx_grid > (c_last + h_look)) & (~sharp_content)
    z_prior = torch.where(far_field, torch.full_like(z_eos, 0.60), torch.zeros_like(z_eos))

    z_tilde = torch.maximum(torch.maximum(z_eos, s_tail), torch.maximum(z_surv, z_prior))
    z_tilde = torch.where(is_content_comm, torch.zeros_like(z_tilde), z_tilde)
    return z_tilde.clamp(1e-5, 1.0 - 1e-5)


def make_base_stop_override_fn(
    backend: ModelBackend,
    *,
    task: str,
    item: Optional[Dict[str, Any]] = None,
    vocab_tbl: Optional[BaseVocabStopTable] = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Create a `z_override_fn` callback for `decode_shore` on unaligned Base models."""
    stop_ids_t = torch.tensor(list(backend.stop_token_ids), dtype=torch.long, device=backend.device)

    def _override(logits_c: torch.Tensor, canvas_tokens: torch.Tensor) -> torch.Tensor:
        tbl = vocab_tbl if vocab_tbl is not None else get_base_vocab_table(backend, int(logits_c.shape[1]))
        return compute_base_structural_stop_evidence(
            vocab_tbl=tbl,
            logits_c=logits_c,
            canvas_tokens=canvas_tokens,
            stop_ids_t=stop_ids_t,
            mask_id=backend.mask_id,
            task=task,
            item=item,
        )

    return _override


@contextmanager
def base_structural_stop_context(
    backend: ModelBackend,
    *,
    task: str,
    item: Optional[Dict[str, Any]] = None,
    vocab_tbl: Optional[BaseVocabStopTable] = None,
) -> Iterator[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
    """Context manager activating Base structural stop evidence inside `decode_shore`."""
    fn = make_base_stop_override_fn(backend, task=task, item=item, vocab_tbl=vocab_tbl)
    token = _ACTIVE_Z_OVERRIDE_FN.set(fn)
    try:
        yield fn
    finally:
        _ACTIVE_Z_OVERRIDE_FN.reset(token)
