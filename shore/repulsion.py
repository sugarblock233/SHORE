"""Micro scale (Section 3.2): Readout-aligned footprint & compatibility-aware slot selection."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from .backend import ModelBackend
from .config import DEFAULT_SHORE_CONFIG, SHOREAblationSpec, SHOREConfig


def surface_id(backend: ModelBackend, tid: int) -> int:
    """Case-preserving stripped surface ID for 2-slot lexical anti-stutter.

    Pure whitespace/newlines and pure brace/bracket/paren tokens receive unique negative IDs
    (`< 0`) so indentation, blank lines, and nested delimiters (`}}`, `))`) are never blocked.
    """
    cache: Optional[Dict[int, int]] = getattr(backend, "_shore_tid_to_surf", None)
    if cache is None:
        cache = {}
        setattr(backend, "_shore_tid_to_surf", cache)
    if tid in cache:
        return cache[tid]

    if tid < 0 or tid >= backend.vocab_size or tid == backend.mask_id or tid in backend.stop_token_ids:
        val = -1 - max(0, int(tid))
        cache[tid] = val
        return val

    tok_s = backend.tokenizer.decode([int(tid)], clean_up_tokenization_spaces=False)
    s_trim = tok_s.strip()
    if (not s_trim) or all(ch in "{}[]()" for ch in s_trim):
        val = -1 - int(tid)
        cache[tid] = val
        return val

    table: Optional[Dict[str, int]] = getattr(backend, "_shore_surface_table", None)
    if table is None:
        table = {}
        setattr(backend, "_shore_surface_table", table)
    val = table.setdefault(s_trim, len(table))
    cache[tid] = val
    return val


def percentile_ranks(values: torch.Tensor) -> torch.Tensor:
    """Compute tie-averaged ascending midranks `rk(.)` in `[0, 1]`."""
    n = int(values.numel())
    if n <= 1:
        return torch.ones_like(values, dtype=torch.float32)
    sorted_v = torch.sort(values).values
    lo = torch.searchsorted(sorted_v, values, right=False)
    hi = torch.searchsorted(sorted_v, values, right=True)
    return (0.5 * (lo + hi - 1).float() / float(max(1, n - 1))).clamp(0.0, 1.0)


def readout_aligned_footprint(q_foot: torch.Tensor, delta: int) -> torch.Tensor:
    """Evaluate Equation (5) readout-aligned spatial footprint `phi_j(u) = 0.5 * (q_j(u) + q_j(u + delta))`
    normalized over extended support `[-delta, L)`.
    """
    return 0.5 * (F.pad(q_foot, (delta, 0), value=0.0) + F.pad(q_foot, (0, delta), value=0.0))


def top_k_deterministic(scores: torch.Tensor, k: int, *, ties_to_high_index: bool = False) -> torch.Tensor:
    """Return indices of the `k` largest `scores` with deterministic device-independent tie-breaking."""
    if ties_to_high_index:
        flipped = torch.sort(scores.flip(0), descending=True, stable=True).indices[:k]
        return (int(scores.numel()) - 1) - flipped
    return torch.sort(scores, descending=True, stable=True).indices[:k]


def select_compatible_content_slots(
    *,
    backend: ModelBackend,
    cand_pos: torch.Tensor,
    k_select: int,
    p: torch.Tensor,
    p1: torch.Tensor,
    H: torch.Tensor,
    commit_tok: torch.Tensor,
    masked: torch.Tensor,
    front_pos: torch.Tensor,
    front_weight: torch.Tensor,
    front_scale: torch.Tensor,
    a_canvas: Optional[torch.Tensor],
    delta: int,
    cfg: SHOREConfig = DEFAULT_SHORE_CONFIG,
    ablation_spec: Optional[SHOREAblationSpec] = None,
    footprint_perm: Optional[torch.Tensor] = None,
    raw_q_footprint: bool = False,
    telemetry: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """Select up to `k_select` mutually compatible content slots via Equations (3)-(7)."""
    m_c = int(cand_pos.numel())
    if k_select <= 0 or m_c == 0:
        return torch.empty(0, dtype=torch.long, device=p.device)
    if k_select >= m_c:
        return cand_pos
    k_select = min(k_select, m_c)

    eff_alpha = float(cfg.wavefront_bonus_alpha)
    eff_beta = float(cfg.repulsion_beta)
    eff_gamma = float(cfg.attn_repulsion_gamma)
    eff_win_r = int(cfg.window_radius)
    disable_lex = False
    disable_kern = False
    disable_bc = False
    if ablation_spec is not None:
        if ablation_spec.front_bonus_alpha is not None:
            eff_alpha = float(ablation_spec.front_bonus_alpha)
        if ablation_spec.repulsion_beta is not None:
            eff_beta = float(ablation_spec.repulsion_beta)
        if ablation_spec.attn_repulsion_gamma is not None:
            eff_gamma = float(ablation_spec.attn_repulsion_gamma)
        if ablation_spec.footprint_win_radius is not None:
            eff_win_r = int(ablation_spec.footprint_win_radius)
        disable_lex = bool(ablation_spec.disable_lexical_filter)
        disable_kern = bool(ablation_spec.disable_local_kernel)
        disable_bc = bool(ablation_spec.disable_bc_overlap)

    p1_c = p1[cand_pos]
    neg_H_c = -H[cand_pos]
    H_c = H[cand_pos]

    # Equation (3): Rank-blended sharpness utility + bounded wavefront bonus
    rho = 1.0 - (1.0 / float(max(1, k_select)))
    u_base = (1.0 - rho) * percentile_ranks(p1_c) + rho * percentile_ranks(neg_H_c)

    if front_pos.numel() > 0 and eff_alpha != 0.0:
        j_col = cand_pos.float().unsqueeze(1)
        f_row = front_pos.float().unsqueeze(0)
        d_tok = (j_col - f_row).abs()
        d_row = (j_col - float(delta) - f_row).abs()
        d_eff = 0.5 * (d_tok + d_row)
        kern = front_weight.unsqueeze(0) * torch.exp(-d_eff / front_scale.unsqueeze(0).clamp_min(1.0))
        wf_bonus = eff_alpha * kern.max(dim=1).values
    else:
        wf_bonus = torch.zeros_like(u_base)

    u_scores = u_base + wf_bonus
    if k_select == 1:
        best_one = int(torch.argmax(u_scores).item())
        return cand_pos[best_one : best_one + 1]

    if telemetry is not None:
        telemetry["consulting_passes"] = int(telemetry.get("consulting_passes", 0)) + 1

    # Equations (4)-(5): Window-normalized token footprint & readout-aligned average
    L = int(p.shape[0])
    cand_tok = commit_tok[cand_pos]
    p_cand_tok = p[:, cand_tok].transpose(0, 1)
    l_grid = torch.arange(L, device=p.device).unsqueeze(0)
    win_mask = ((l_grid - cand_pos.unsqueeze(1)).abs() <= eff_win_r) & masked.unsqueeze(0)
    q_foot = p_cand_tok * win_mask.float()
    q_foot = q_foot / q_foot.sum(dim=1, keepdim=True).clamp_min(1e-8)

    phi = readout_aligned_footprint(q_foot, delta)
    if raw_q_footprint:
        phi = F.pad(q_foot, (int(phi.shape[1]) - int(q_foot.shape[1]), 0), value=0.0)
    sqrt_phi = torch.sqrt(phi.clamp_min(0.0))
    if footprint_perm is not None:
        perm_t = footprint_perm.to(device=sqrt_phi.device, dtype=torch.long).flatten()
        if perm_t.numel() != m_c or not torch.equal(
            torch.sort(perm_t).values, torch.arange(m_c, device=perm_t.device)
        ):
            raise ValueError(f"footprint_perm must be a permutation of range({m_c}).")
        sqrt_phi = sqrt_phi.index_select(0, perm_t)

    attn_sub: Optional[torch.Tensor] = None
    if a_canvas is not None and eff_gamma != 0.0:
        sub_ji = a_canvas.index_select(0, cand_pos).index_select(1, cand_pos)
        attn_sub = 0.5 * (sub_ji + sub_ji.transpose(0, 1))

    # Equation (6): Dual-axis uncertainty combining clipped entropy and off-slot spread
    H_clamped = H_c.clamp(0.0, 1.0)
    q_self = q_foot.gather(1, cand_pos.unsqueeze(1)).squeeze(1)
    pair_unc = torch.maximum(H_clamped, (1.0 - q_self).clamp(0.0, 1.0))

    cand_surf: Optional[torch.Tensor] = None
    if not disable_lex:
        cand_surf = torch.tensor(
            [surface_id(backend, int(t)) for t in cand_tok.tolist()],
            dtype=torch.long,
            device=p.device,
        )

    chosen_mask = torch.zeros(m_c, dtype=torch.bool, device=p.device)
    stutter_blocked = torch.zeros(m_c, dtype=torch.bool, device=p.device)
    cum_pair_pen = torch.zeros_like(u_scores)
    chosen_local_indices: List[int] = []
    bc_gt_kern_this_pass = False

    # Algorithm 1: Greedy penalized slate construction
    for _ in range(k_select):
        cur_scores = u_scores - cum_pair_pen
        available = ~chosen_mask
        unblocked = available if disable_lex else (available & (~stutter_blocked))
        if bool(unblocked.any().item()):
            available = unblocked
        step_scores = cur_scores.masked_fill(~available, -1e9)

        best_m = int(torch.argmax(step_scores).item())
        chosen_local_indices.append(best_m)
        chosen_mask[best_m] = True
        if len(chosen_local_indices) >= k_select:
            break

        pos_i = cand_pos[best_m]
        h_i = pair_unc[best_m]
        p1_i = p1_c[best_m]
        dist_ij = (cand_pos - pos_i).abs()

        if (not disable_lex) and cand_surf is not None:
            surf_i = int(cand_surf[best_m].item())
            if surf_i >= 0:
                stutter_blocked = stutter_blocked | ((cand_surf == surf_i) & (dist_ij <= 2))

        if disable_kern:
            local_kern = torch.zeros_like(H_clamped)
        else:
            local_kern = torch.where(
                dist_ij <= 3,
                cfg.dilation_decay_eta ** dist_ij.float(),
                torch.zeros_like(H_clamped),
            )
            local_kern = torch.where(dist_ij == delta, torch.ones_like(local_kern), local_kern)

        if disable_bc:
            bhatt_ij = torch.zeros_like(H_clamped)
        else:
            bhatt_ij = torch.mv(sqrt_phi, sqrt_phi[best_m]).clamp(0.0, 1.0)

        mut_unc = torch.minimum(h_i, pair_unc)
        if telemetry is not None and (not bc_gt_kern_this_pass) and (not disable_bc) and eff_beta > 0.0:
            rem_el = (~chosen_mask) if disable_lex else ((~chosen_mask) & (~stutter_blocked))
            if bool(((bhatt_ij > local_kern + 1e-6) & rem_el).any().item()):
                bc_gt_kern_this_pass = True

        # Equation (7): Pairwise spatial + optional attention repulsion penalty
        c_local_blur = eff_beta * mut_unc * torch.maximum(local_kern, bhatt_ij)
        if attn_sub is not None and eff_gamma != 0.0:
            attn_col = (cfg.attn_scale_factor * attn_sub[:, best_m]).clamp(0.0, 1.0)
            c_attn = eff_gamma * H_clamped * (1.0 - p1_i).clamp(0.0, 1.0) * attn_col
        else:
            c_attn = torch.zeros_like(c_local_blur)

        cum_pair_pen = cum_pair_pen + c_local_blur + c_attn

    if telemetry is not None and bc_gt_kern_this_pass:
        telemetry["bc_gt_kernel_passes"] = int(telemetry.get("bc_gt_kernel_passes", 0)) + 1

    sel_idx_t = torch.tensor(chosen_local_indices, dtype=torch.long, device=p.device)
    return cand_pos[sel_idx_t]
