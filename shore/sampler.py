"""Algorithm 1: SHORE fixed-budget parallel diffusion sampler."""

from __future__ import annotations

import math
from contextvars import ContextVar
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .backend import ModelBackend, forward_canvas_logits_and_last_attn
from .config import (
    DEFAULT_SHORE_CONFIG,
    SHORE_ABLATION_SPECS,
    SHOREAblationSpec,
    SHOREConfig,
    resolve_effective_config,
)
from .horizon import compute_open_boundary_posterior
from .repulsion import select_compatible_content_slots, surface_id, top_k_deterministic

# Thread/coroutine-local hook used by `base_structural_stop_context` for Base checkpoints
_ACTIVE_Z_OVERRIDE_FN: ContextVar[Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]] = ContextVar(
    "_ACTIVE_Z_OVERRIDE_FN", default=None
)


def _to_2d_long(ids: Union[torch.Tensor, Sequence[int]], device: torch.device) -> torch.Tensor:
    if isinstance(ids, torch.Tensor):
        t = ids.to(device=device, dtype=torch.long)
        if t.ndim == 1:
            return t.unsqueeze(0)
        if t.ndim == 2 and t.shape[0] == 1:
            return t
        raise ValueError(f"Expected `[S]` or `[1, S]` prompt tensor, got shape {tuple(t.shape)}")
    return torch.tensor([list(ids)], dtype=torch.long, device=device)


def _ledger_event(
    kind: str,
    round_num: int,
    positions: Optional[torch.Tensor] = None,
    tokens: Optional[torch.Tensor] = None,
    **meta: Any,
) -> Dict[str, Any]:
    ev: Dict[str, Any] = {"kind": str(kind), "round": int(round_num)}
    if positions is not None:
        ev["positions"] = positions.detach().to("cpu", dtype=torch.long).clone()
    if tokens is not None:
        ev["tokens"] = tokens.detach().to("cpu", dtype=torch.long).clone()
    ev.update(meta)
    return ev


@torch.inference_mode()
def decode_shore(
    backend: ModelBackend,
    prompt_ids: Union[Dict[str, Any], torch.Tensor, Sequence[int]],
    *,
    canvas_len: int = 256,
    nfe_budget: int = 64,
    variant: str = "shore",
    config: SHOREConfig = DEFAULT_SHORE_CONFIG,
    ablation_spec: Optional[SHOREAblationSpec] = None,
    z_override_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    observation_provider: Optional[Callable[..., Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
    event_sink: Optional[Callable[[Dict[str, Any]], None]] = None,
    record_history: bool = False,
    reset_counters: bool = True,
    ids_only: bool = False,
) -> Dict[str, Any]:
    """Run SHORE parallel decoding on a `[1, P + L]` canvas at exact `nfe == nfe_budget`.

    Args:
        backend: Frozen `ModelBackend` (`llada` delta=0 or `dream` delta=1).
        prompt_ids: Prompt token IDs (`Sequence[int]`, `[1, P]` tensor, or `PromptSpec` dict).
        canvas_len: Canvas length `L`.
        nfe_budget: Fixed number of forward evaluations `B >= 2`.
        variant: Named variant in `SHORE_ABLATION_SPECS` (`"shore"`, `"shore_fast"`, `"shore_core"`, etc.).
        config: Frozen `SHOREConfig` hyperparameters (`W = 9` default).
        ablation_spec: Optional explicit `SHOREAblationSpec` (overrides `variant` if provided).
        z_override_fn: Optional Base-model structural stop evidence callback `(logits_c, canvas_tokens) -> z_tilde`.
        observation_provider: Optional cached forward provider (e.g., `HorizonDualCacheProvider`).
        event_sink: Optional event callback (e.g., `UncommitEventSink` for KV cache invalidation).
        record_history: Record per-pass unmasking positions and token strings.
        reset_counters: Reset `backend.nfe_count` before decoding.
        ids_only: Skip text decoding inside the timed region (`record_history` must be `False`).
    """
    if not backend.strict_no_cache:
        raise RuntimeError("decode_shore requires `backend.strict_no_cache == True`.")
    if backend.model.training:
        raise RuntimeError("decode_shore requires `backend.model` to be in `.eval()` mode.")
    for p_w in backend.model.parameters():
        if p_w.is_floating_point() and (p_w.requires_grad or p_w.dtype != torch.bfloat16):
            raise RuntimeError(
                f"decode_shore requires frozen torch.bfloat16 weights; got dtype={p_w.dtype}, grad={p_w.requires_grad}"
            )
    if ids_only and record_history:
        raise ValueError("`ids_only=True` requires `record_history=False`.")

    L = int(canvas_len)
    B_NFE = int(nfe_budget)
    if L <= 0:
        raise ValueError(f"canvas_len must be >= 1, got {L}")
    if B_NFE < 2:
        raise ValueError(f"nfe_budget must be >= 2, got {B_NFE}")

    spec = ablation_spec
    if spec is None:
        v_key = variant.strip().lower()
        if v_key not in SHORE_ABLATION_SPECS:
            raise ValueError(
                f"Unknown variant={variant!r}; supported: {sorted(SHORE_ABLATION_SPECS.keys())}"
            )
        spec = SHORE_ABLATION_SPECS[v_key]

    cfg = resolve_effective_config(spec, config)
    eff_gamma = (
        float(spec.attn_repulsion_gamma)
        if spec.attn_repulsion_gamma is not None
        else float(cfg.attn_repulsion_gamma)
    )
    need_attn = eff_gamma != 0.0

    horizon_mode = str(spec.horizon_mode)
    entropy_pacing = bool(spec.entropy_pacing)
    strict_dual_pad = bool(spec.strict_dual_pad_gate)
    stop_release_en = bool(spec.stop_release_enabled)
    revision_en = bool(spec.revision_enabled)
    deadline_kc = bool(spec.use_deadline_kc)
    wavefront_en = bool(spec.wavefront_enabled)
    cert_escape_en = bool(spec.certainty_escape_enabled)
    surv_thresh = float(spec.survival_thresh) if spec.survival_thresh is not None else float(cfg.survival_thresh)
    f_post_max = 1.0 - surv_thresh
    n_rem_gate = surv_thresh

    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids.get("prompt_tensor", prompt_ids["prompt_ids"])

    if reset_counters:
        backend.reset_counters()

    device = backend.device
    mask_id = backend.mask_id
    delta = backend.delta
    stop_ids_t = torch.tensor(list(backend.stop_token_ids), dtype=torch.long, device=device)

    p_tensor = _to_2d_long(prompt_ids, device)
    P = int(p_tensor.shape[1])
    total_seq_len = P + L

    x = torch.full((1, total_seq_len), mask_id, dtype=torch.long, device=device)
    x[:, :P] = p_tensor

    nfe_before = backend.nfe_count
    calls_before = backend.step_calls
    toks_before = backend.total_seq_tokens

    unmask_step = torch.zeros(L, dtype=torch.long, device=device)
    commit_conf = torch.zeros(L, dtype=torch.float32, device=device)
    commit_margin = torch.zeros(L, dtype=torch.float32, device=device)
    commit_entropy = torch.zeros(L, dtype=torch.float32, device=device)
    commit_round_idx = torch.zeros(L, dtype=torch.long, device=device)
    revision_count = torch.zeros(L, dtype=torch.long, device=device)
    stop_release_count = torch.zeros(L, dtype=torch.long, device=device)

    telemetry: Dict[str, Any] = {
        "consulting_passes": 0,
        "bc_gt_kernel_passes": 0,
        "kc_per_pass": [],
        "nrem_per_pass": [],
        "surplus_revisions": 0,
        "adjacent_dup_commits": 0,
    }
    step_history: List[Dict[str, Any]] = []
    idx_grid = torch.arange(L, device=device)
    cap_per_call = max(4, 2 * int(math.ceil(L / float(B_NFE))))

    prior_lp_t: Optional[torch.Tensor] = None
    if horizon_mode == "prior":
        if spec.prior_log_pi is None:
            raise ValueError("horizon_mode='prior' requires `prior_log_pi` in SHOREAblationSpec.")
        prior_lp_t = spec.prior_log_pi.to(device=device, dtype=torch.float32)
        if prior_lp_t.shape != (L + 1,):
            raise ValueError(f"prior_log_pi shape {tuple(prior_lp_t.shape)} != ({L + 1},)")

    observe = observation_provider if observation_provider is not None else forward_canvas_logits_and_last_attn
    active_z_fn = z_override_fn if z_override_fn is not None else _ACTIVE_Z_OVERRIDE_FN.get()

    calls_used = 0
    max_kc_observed = 0
    total_reopened = 0
    round_num = 0

    # -------------------------------------------------------------------------
    # Main Fixed-Budget Denoising Loop (`round_num = 1 .. B_NFE`)
    # -------------------------------------------------------------------------
    while True:
        logits, a_canvas = observe(backend, x, P, L, capture_attention=need_attn)
        calls_used += 1
        round_num += 1
        rounds_left = 1 + B_NFE - calls_used

        if event_sink is not None:
            event_sink(_ledger_event("forward", round_num, call=calls_used, capture_attention=need_attn))

        canvas_tokens = x[0, P : P + L]
        z_override: Optional[torch.Tensor] = None
        if active_z_fn is not None:
            z_override = active_z_fn(logits, canvas_tokens)

        logits[:, mask_id] = -1e9
        p = F.softmax(logits, dim=-1)
        lp = F.log_softmax(logits, dim=-1)
        H = (-(p * lp).sum(dim=-1)).clamp_min(0.0)
        p1, top1 = p.max(dim=-1)
        p2 = p.topk(2, dim=-1).values[:, 1]
        margin = (p1 - p2).clamp_min(0.0)

        logits_no_stop = logits.index_fill(1, stop_ids_t, -1e9)
        non_stop_top1 = logits_no_stop.argmax(dim=-1)
        stop_best = stop_ids_t[p[:, stop_ids_t].argmax(dim=-1)]

        masked = canvas_tokens == mask_id
        rem_masked = int(masked.sum().item())
        is_stop_committed = (~masked) & torch.isin(canvas_tokens, stop_ids_t)
        is_content_committed = (~masked) & (~is_stop_committed)
        is_stop_top1 = torch.isin(top1, stop_ids_t)

        z_live = p[:, stop_ids_t].sum(dim=-1).clamp(0.0, 1.0)
        raw_open_log_pi: Optional[torch.Tensor] = None

        # Macro Scale: Online Change-Point Horizon Posterior (Section 3.1)
        if horizon_mode == "linear_eos_guard":
            c_idx = torch.nonzero(is_content_committed, as_tuple=False).flatten()
            s_idx = torch.nonzero(is_stop_committed, as_tuple=False).flatten()
            last_content = int(c_idx[-1].item()) if c_idx.numel() > 0 else -1
            first_stop = int(s_idx[0].item()) if s_idx.numel() > 0 else L
            f_post = torch.zeros(L, dtype=torch.float32, device=device)
            n_rem = float(rem_masked)
            h_lo_ret = 0
            h_hi_ret = L
        elif horizon_mode == "prior":
            assert prior_lp_t is not None
            c_idx = torch.nonzero(is_content_committed, as_tuple=False).flatten()
            s_idx = torch.nonzero(is_stop_committed, as_tuple=False).flatten()
            last_content = int(c_idx[-1].item()) if c_idx.numel() > 0 else -1
            first_stop = int(s_idx[0].item()) if s_idx.numel() > 0 else L
            h_lo_ret = max(0, min(L, last_content + 1))
            h_hi_ret = max(h_lo_ret, min(L, first_stop))
            raw_open_log_pi = prior_lp_t
            h_grid = torch.arange(L + 1, device=device)
            invalid_h = (h_grid < h_lo_ret) | (h_grid > L)
            pi_h = F.softmax(raw_open_log_pi.masked_fill(invalid_h, -1e9), dim=0)
            f_post = torch.cumsum(pi_h, dim=0)[:-1].clamp(0.0, 1.0)
            n_rem = float(((1.0 - f_post) * masked.float()).sum().item())
        elif horizon_mode == "naive_stop_top1":
            c_idx = torch.nonzero(is_content_committed, as_tuple=False).flatten()
            s_idx = torch.nonzero(is_stop_committed, as_tuple=False).flatten()
            last_content = int(c_idx[-1].item()) if c_idx.numel() > 0 else -1
            first_stop = int(s_idx[0].item()) if s_idx.numel() > 0 else L
            h_lo_ret = max(0, min(L, last_content + 1))
            h_hi_ret = max(h_lo_ret, min(L, first_stop))
            stop_sig = ((masked & is_stop_top1) | is_stop_committed) & (idx_grid >= h_lo_ret)
            stop_cands = torch.nonzero(stop_sig, as_tuple=False).flatten()
            h_naive = int(stop_cands[0].item()) if stop_cands.numel() > 0 else h_hi_ret
            h_naive = max(h_lo_ret, min(h_hi_ret, h_naive))
            f_post = (idx_grid >= h_naive).float()
            n_rem = float(((1.0 - f_post) * masked.float()).sum().item())
            raw_open_log_pi = (
                -torch.abs(torch.arange(L + 1, device=device, dtype=torch.float32) - float(h_naive)) * 100.0
            )
        else:
            z_raw = torch.where(is_content_committed, torch.zeros_like(p1), z_live)
            if z_override is not None and z_override.shape == z_raw.shape:
                z_comb = torch.maximum(z_raw, z_override.to(device=z_raw.device, dtype=z_raw.dtype))
                z_raw = torch.where(is_content_committed, torch.zeros_like(z_comb), z_comb).clamp(
                    1e-5, 1.0 - 1e-5
                )
            f_post, n_rem, last_content, first_stop, raw_open_log_pi = compute_open_boundary_posterior(
                z_raw,
                masked,
                is_stop_committed,
                is_content_committed,
                tau=cfg.boundary_temp_tau,
            )
            h_lo_ret = max(0, min(L, last_content + 1))
            h_hi_ret = max(h_lo_ret, min(L, first_stop))
            if horizon_mode == "hard_map":
                feas_hm = raw_open_log_pi[h_lo_ret : h_hi_ret + 1]
                h_hat = int(torch.argmax(feas_hm).item()) + h_lo_ret
                f_post = (idx_grid >= h_hat).float()
                n_rem = float(((1.0 - f_post) * masked.float()).sum().item())

        telemetry["nrem_per_pass"].append(float(n_rem))

        # Active content pool D and supported padding pool P_pad
        if horizon_mode == "linear_eos_guard":
            valid_content_domain = masked & (~is_stop_top1)
            pad_domain = torch.zeros(L, dtype=torch.bool, device=device)
        else:
            valid_content_domain = masked & (~is_stop_top1) & (f_post < f_post_max) & (idx_grid < h_hi_ret)
            num_c_pre = int(valid_content_domain.sum().item())
            if strict_dual_pad and num_c_pre >= 4 and rounds_left > 1:
                pad_domain = (
                    masked
                    & is_stop_top1
                    & (f_post >= cfg.pad_posterior_strict)
                    & (z_live >= cfg.pad_raw_z_strict)
                    & (idx_grid >= max(h_lo_ret, last_content + cfg.pad_min_offset_strict))
                )
            else:
                pad_domain = (
                    masked
                    & is_stop_top1
                    & (f_post >= cfg.pad_posterior_relaxed)
                    & (z_live >= cfg.pad_raw_z_relaxed)
                    & (idx_grid >= h_lo_ret)
                )

        all_content_positions = torch.nonzero(valid_content_domain, as_tuple=False).flatten()
        num_content_avail = int(all_content_positions.numel())
        pad_positions = torch.nonzero(pad_domain, as_tuple=False).flatten()
        num_pad_avail = int(pad_positions.numel())

        # Final Pass (`rounds_left == 1`): Exact Single-Cut MAP Closure
        if rounds_left <= 1 and horizon_mode != "linear_eos_guard":
            c_final = torch.empty(0, dtype=torch.long, device=device)
            if rem_masked > 0:
                assert raw_open_log_pi is not None
                feas_slice = raw_open_log_pi[h_lo_ret : h_hi_ret + 1]
                h_star = int(torch.argmax(feas_slice).item()) + h_lo_ret
                m_idx = torch.nonzero(masked, as_tuple=False).flatten()
                c_final = m_idx[m_idx < h_star]
                s_final = m_idx[m_idx >= h_star]
                max_kc_observed = max(max_kc_observed, int(c_final.numel()))

                if c_final.numel() > 0:
                    c_toks = torch.where(is_stop_top1[c_final], non_stop_top1[c_final], top1[c_final])
                    c_probs = p[c_final, c_toks]
                    x[0, P + c_final] = c_toks
                    unmask_step[c_final] = round_num
                    commit_conf[c_final] = c_probs
                    commit_margin[c_final] = margin[c_final]
                    commit_entropy[c_final] = H[c_final]
                    commit_round_idx[c_final] = round_num

                if s_final.numel() > 0:
                    s_toks = stop_best[s_final]
                    s_probs = p[s_final, s_toks]
                    x[0, P + s_final] = s_toks
                    unmask_step[s_final] = round_num
                    commit_conf[s_final] = s_probs
                    commit_margin[s_final] = margin[s_final]
                    commit_entropy[s_final] = H[s_final]
                    commit_round_idx[s_final] = round_num

                if record_history:
                    comb_f = torch.cat([c_final, s_final], dim=0).tolist()
                    step_history.append(
                        {
                            "step": round_num,
                            "selected_positions": comb_f,
                            "selected_tokens": [
                                backend.tokenizer.decode([int(x[0, P + idx].item())]) for idx in comb_f
                            ],
                        }
                    )
                if event_sink is not None:
                    if c_final.numel() > 0:
                        event_sink(_ledger_event("final_content", round_num, c_final, c_toks))
                    if s_final.numel() > 0:
                        event_sink(_ledger_event("final_stop", round_num, s_final, s_toks))
            if event_sink is not None:
                event_sink(
                    _ledger_event(
                        "round",
                        round_num,
                        k_total=int(rem_masked),
                        k_select=0,
                        k_c_needed=0,
                        n_cand=0,
                        rem_masked=int(rem_masked),
                        rounds_left=int(rounds_left),
                        final_cut=True,
                    )
                )
            telemetry["kc_per_pass"].append(int(c_final.numel()))
            break

        # Entropy-Paced Quota Allocation (Equation 2)
        k_min_floor = (
            max(int(rem_masked >= rounds_left), rem_masked - (rounds_left - 1) * cap_per_call)
            if rounds_left > 1
            else 0
        )
        if rounds_left <= 1:
            k_total = rem_masked
            k_c_paced = num_content_avail
            k_pad_paced = 0
        elif horizon_mode == "linear_eos_guard":
            nominal_k = int(math.ceil(rem_masked / float(rounds_left))) if rem_masked >= rounds_left else 0
            k_total = min(rem_masked, max(k_min_floor, nominal_k))
            k_c_paced = min(num_content_avail, k_total)
            k_pad_paced = 0
        else:
            nominal_k = int(math.ceil(rem_masked / float(rounds_left))) if rem_masked >= rounds_left else 0
            k_c_unpaced = (
                int(math.ceil(n_rem / float(rounds_left)))
                if (n_rem > n_rem_gate and num_content_avail > 0)
                else 0
            )
            if k_c_unpaced > 0 and num_content_avail > 0:
                if entropy_pacing:
                    span = min(
                        num_content_avail,
                        max(cfg.min_wavefront_slots, cfg.wavefront_mult_kc * k_c_unpaced),
                    )
                    probe = all_content_positions[:span]
                    h_wf_mean = float(H[probe].mean().item())
                    if (
                        spec.pace_g_min is not None
                        or spec.pace_g_max is not None
                        or spec.pace_kappa is not None
                    ):
                        g_max = float(spec.pace_g_max) if spec.pace_g_max is not None else cfg.pace_g_max
                        g_min = float(spec.pace_g_min) if spec.pace_g_min is not None else 0.5625
                        kappa = float(spec.pace_kappa) if spec.pace_kappa is not None else cfg.pace_kappa
                        gamma_pace = max(g_min, min(g_max, g_max - kappa * h_wf_mean))
                    else:
                        gamma_pace = max(
                            cfg.pace_g_min,
                            min(cfg.pace_g_max, cfg.pace_g_max - cfg.pace_kappa * min(cfg.pace_h_clip, h_wf_mean)),
                        )
                    k_c_paced = max(1, int(round(k_c_unpaced * gamma_pace)))
                    k_c_deadline = int(math.ceil(n_rem)) - (rounds_left - 1) * k_c_unpaced
                    k_c_paced = min(num_content_avail, max(k_c_paced, k_c_unpaced - 1, k_c_deadline))
                else:
                    k_c_paced = min(num_content_avail, k_c_unpaced)
                    if deadline_kc:
                        k_c_deadline = int(math.ceil(n_rem)) - (rounds_left - 1) * k_c_unpaced
                        k_c_paced = min(num_content_avail, max(k_c_paced, k_c_deadline))
            else:
                k_c_paced = 0

            k_pad_nom = max(0, nominal_k - k_c_unpaced)
            k_pad_paced = min(num_pad_avail, max(k_pad_nom, k_min_floor - k_c_paced))
            k_total = min(rem_masked, max(k_min_floor, k_c_paced + k_pad_paced))

        # Micro Scale: Sliding Wavefront + Readout-Aligned Repulsion (Section 3.2)
        if k_total > 0 and rem_masked > 0:
            k_c_needed = min(num_content_avail, min(k_c_paced, k_total))
            sel_content = torch.empty(0, dtype=torch.long, device=device)
            k_select_c = 0

            if k_c_needed > 0 and num_content_avail > 0:
                horizon_mask = torch.zeros(L, dtype=torch.bool, device=device)
                if wavefront_en and rounds_left > 1 and num_content_avail > k_c_needed:
                    wf_span = max(cfg.min_wavefront_slots, cfg.wavefront_mult_kc * max(1, k_c_needed))
                    horizon_mask[all_content_positions[: min(num_content_avail, wf_span)]] = True
                    if cert_escape_en:
                        certainty_escape = (H <= cfg.free_certainty_entropy) & (p1 >= cfg.free_certainty_p1)
                        cand_mask = valid_content_domain & (horizon_mask | certainty_escape)
                    else:
                        cand_mask = valid_content_domain & horizon_mask
                    cand_pos = torch.nonzero(cand_mask, as_tuple=False).flatten()
                    if int(cand_pos.numel()) < k_c_needed:
                        cand_pos = all_content_positions
                else:
                    horizon_mask.fill_(True)
                    cand_pos = all_content_positions

                f_pos_list: List[torch.Tensor] = [torch.tensor([-1], dtype=torch.long, device=device)]
                f_w_list: List[torch.Tensor] = [torch.tensor([1.0], dtype=torch.float32, device=device)]
                f_s_list: List[torch.Tensor] = [
                    torch.tensor([cfg.wavefront_length_scale], dtype=torch.float32, device=device)
                ]
                comm_pos = torch.nonzero(is_content_committed, as_tuple=False).flatten()
                if comm_pos.numel() > 0:
                    f_pos_list.append(comm_pos)
                    f_w_list.append(commit_conf[comm_pos].clamp(0.1, 1.0))
                    f_s_list.append(
                        torch.full(
                            (int(comm_pos.numel()),),
                            cfg.wavefront_length_scale,
                            dtype=torch.float32,
                            device=device,
                        )
                    )

                front_pos_t = torch.cat(f_pos_list, dim=0)
                front_weight_t = torch.cat(f_w_list, dim=0)
                front_scale_t = torch.cat(f_s_list, dim=0)

                k_select_c = min(k_c_needed, int(cand_pos.numel()))
                sel_content = select_compatible_content_slots(
                    backend=backend,
                    cand_pos=cand_pos,
                    k_select=k_select_c,
                    p=p,
                    p1=p1,
                    H=H,
                    commit_tok=top1,
                    masked=masked,
                    front_pos=front_pos_t,
                    front_weight=front_weight_t,
                    front_scale=front_scale_t,
                    a_canvas=a_canvas,
                    delta=delta,
                    cfg=cfg,
                    ablation_spec=spec,
                    telemetry=telemetry,
                )

            # Inward tail padding strictly right of `max_c_after`
            max_c_after = (
                max(last_content, int(sel_content.max().item()))
                if sel_content.numel() > 0
                else last_content
            )
            if horizon_mode == "linear_eos_guard":
                safe_pad_pos = torch.empty(0, dtype=torch.long, device=device)
            else:
                safe_pad_pos = pad_positions[pad_positions > max_c_after]

            k_pad_target = max(0, k_total - int(sel_content.numel()))
            k_pad_actual = min(k_pad_target, int(safe_pad_pos.numel()))
            if k_pad_actual > 0:
                top_pad_idx = top_k_deterministic(
                    safe_pad_pos.float(), k_pad_actual, ties_to_high_index=True
                )
                sel_pad = safe_pad_pos[top_pad_idx]
            else:
                sel_pad = torch.empty(0, dtype=torch.long, device=device)

            # Quota backfill when `shortfall > 0`
            already_sel = torch.zeros(L, dtype=torch.bool, device=device)
            if sel_content.numel() > 0:
                already_sel[sel_content] = True
            if sel_pad.numel() > 0:
                already_sel[sel_pad] = True

            shortfall = k_total - int(already_sel.sum().item())
            sel_extra_content = torch.empty(0, dtype=torch.long, device=device)
            sel_extra_stop = torch.empty(0, dtype=torch.long, device=device)

            if shortfall > 0:
                rem_avail = masked & (~already_sel)
                if horizon_mode == "linear_eos_guard":
                    rem_non_stop = torch.nonzero(rem_avail & (~is_stop_top1), as_tuple=False).flatten()
                    if rem_non_stop.numel() > 0:
                        take_c = min(shortfall, int(rem_non_stop.numel()))
                        c_idx = top_k_deterministic(p1[rem_non_stop], take_c)
                        sel_extra_content = rem_non_stop[c_idx]
                        already_sel[sel_extra_content] = True
                        shortfall -= take_c
                    if shortfall > 0:
                        rem_stop = torch.nonzero(masked & (~already_sel) & is_stop_top1, as_tuple=False).flatten()
                        if rem_stop.numel() > 0:
                            take_s = min(shortfall, int(rem_stop.numel()))
                            s_idx = top_k_deterministic(p1[rem_stop], take_s)
                            sel_extra_stop = rem_stop[s_idx]
                            already_sel[sel_extra_stop] = True
                            shortfall -= take_s
                else:
                    assert raw_open_log_pi is not None
                    lo_bf = max(0, min(L, max_c_after + 1))
                    hi_bf = min(h_hi_ret, int(sel_pad.min().item())) if sel_pad.numel() > 0 else h_hi_ret
                    hi_bf = max(lo_bf, hi_bf)
                    h_star_bf = int(torch.argmax(raw_open_log_pi[lo_bf : hi_bf + 1]).item()) + lo_bf

                    stop_bf_pos = torch.nonzero(rem_avail & (idx_grid >= h_star_bf), as_tuple=False).flatten()
                    if stop_bf_pos.numel() > 0:
                        take_s = min(shortfall, int(stop_bf_pos.numel()))
                        _, s_idx = torch.topk(stop_bf_pos.float(), k=take_s)
                        sel_extra_stop = stop_bf_pos[s_idx]
                        already_sel[sel_extra_stop] = True
                        shortfall -= take_s

                    if shortfall > 0:
                        cont_bf_pos = torch.nonzero(
                            masked & (~already_sel) & (idx_grid < h_star_bf), as_tuple=False
                        ).flatten()
                        if cont_bf_pos.numel() > 0:
                            take_c = min(shortfall, int(cont_bf_pos.numel()))
                            c_cand_toks = torch.where(
                                is_stop_top1[cont_bf_pos], non_stop_top1[cont_bf_pos], top1[cont_bf_pos]
                            )
                            c_cand_probs = p[cont_bf_pos, c_cand_toks]
                            c_idx = top_k_deterministic(c_cand_probs, take_c)
                            sel_extra_content = cont_bf_pos[c_idx]

            all_content_sel = (
                torch.cat([sel_content, sel_extra_content], dim=0)
                if sel_extra_content.numel() > 0
                else sel_content
            )
            all_pad_sel = (
                torch.cat([sel_pad, sel_extra_stop], dim=0)
                if sel_extra_stop.numel() > 0
                else sel_pad
            )
            max_kc_observed = max(max_kc_observed, int(all_content_sel.numel()))
            telemetry["kc_per_pass"].append(int(all_content_sel.numel()))

            if all_content_sel.numel() > 0:
                chosen_toks = torch.where(
                    is_stop_top1[all_content_sel], non_stop_top1[all_content_sel], top1[all_content_sel]
                )
                if int(all_content_sel.numel()) >= 2:
                    pos_l = all_content_sel.tolist()
                    tok_l = chosen_toks.tolist()
                    for i_ab in range(len(pos_l)):
                        s_i = surface_id(backend, int(tok_l[i_ab]))
                        if s_i < 0:
                            continue
                        for j_ab in range(i_ab + 1, len(pos_l)):
                            if abs(int(pos_l[i_ab]) - int(pos_l[j_ab])) <= 2:
                                if surface_id(backend, int(tok_l[j_ab])) == s_i:
                                    telemetry["adjacent_dup_commits"] += 1

                chosen_probs = p[all_content_sel, chosen_toks]
                x[0, P + all_content_sel] = chosen_toks
                unmask_step[all_content_sel] = round_num
                commit_conf[all_content_sel] = chosen_probs
                commit_margin[all_content_sel] = margin[all_content_sel]
                commit_entropy[all_content_sel] = H[all_content_sel]
                commit_round_idx[all_content_sel] = round_num

            if all_pad_sel.numel() > 0:
                pad_toks = top1[all_pad_sel] if horizon_mode == "linear_eos_guard" else stop_best[all_pad_sel]
                pad_probs = p[all_pad_sel, pad_toks]
                x[0, P + all_pad_sel] = pad_toks
                unmask_step[all_pad_sel] = round_num
                commit_conf[all_pad_sel] = pad_probs
                commit_margin[all_pad_sel] = margin[all_pad_sel]
                commit_entropy[all_pad_sel] = H[all_pad_sel]
                commit_round_idx[all_pad_sel] = round_num

            if record_history:
                combined_sel = torch.cat([all_content_sel, all_pad_sel], dim=0).tolist()
                step_history.append(
                    {
                        "step": round_num,
                        "selected_positions": combined_sel,
                        "selected_tokens": [
                            backend.tokenizer.decode([int(x[0, P + idx].item())]) for idx in combined_sel
                        ],
                    }
                )

            if event_sink is not None:
                n_prim = int(sel_content.numel())
                if n_prim > 0:
                    event_sink(_ledger_event("content", round_num, sel_content, chosen_toks[:n_prim]))
                if sel_extra_content.numel() > 0:
                    event_sink(
                        _ledger_event("backfill_content", round_num, sel_extra_content, chosen_toks[n_prim:])
                    )
                n_pad = int(sel_pad.numel())
                if n_pad > 0:
                    event_sink(_ledger_event("pad", round_num, sel_pad, pad_toks[:n_pad]))
                if sel_extra_stop.numel() > 0:
                    event_sink(_ledger_event("backfill_stop", round_num, sel_extra_stop, pad_toks[n_pad:]))
                event_sink(
                    _ledger_event(
                        "round",
                        round_num,
                        k_total=int(k_total),
                        k_select=int(k_select_c),
                        k_c_needed=int(k_c_needed),
                        n_cand=int(cand_pos.numel()) if (k_c_needed > 0 and num_content_avail > 0) else 0,
                        rem_masked=int(rem_masked),
                        rounds_left=int(rounds_left),
                        final_cut=False,
                    )
                )
        else:
            telemetry["kc_per_pass"].append(0)
            if event_sink is not None:
                event_sink(
                    _ledger_event(
                        "round",
                        round_num,
                        k_total=int(k_total),
                        k_select=0,
                        k_c_needed=0,
                        n_cand=0,
                        rem_masked=int(rem_masked),
                        rounds_left=int(rounds_left),
                        final_cut=False,
                    )
                )

        if calls_used >= B_NFE:
            break

        # ---------------------------------------------------------------------
        # End-of-Round In-Budget Boundary Revision (Section 3.1 & Appendix B)
        # ---------------------------------------------------------------------
        future_calls = B_NFE - calls_used
        did_release = False
        if future_calls >= 1:
            canvas_now = x[0, P : P + L]
            masked_now = canvas_now == mask_id
            rem_now = int(masked_now.sum().item())
            stop_now = (~masked_now) & torch.isin(canvas_now, stop_ids_t)
            content_now = (~masked_now) & (~stop_now)
            max_safe_reopen_cap = future_calls * max(4, int(math.ceil(2.0 * L / float(max(1, B_NFE)))))

            # 1. Elastic encroaching-stop release
            if stop_release_en and horizon_mode != "linear_eos_guard" and bool(stop_now.any().item()):
                content_idx_now = torch.nonzero(content_now, as_tuple=False).flatten()
                lc_now = int(content_idx_now[-1].item()) if content_idx_now.numel() > 0 else -1
                encroach_mask = (
                    stop_now
                    & (stop_release_count == 0)
                    & (
                        (idx_grid < lc_now)
                        | ((f_post < 0.65) & (~is_stop_top1))
                        | ((idx_grid <= min(L - 1, lc_now + 28)) & (f_post < 0.80))
                    )
                )
                encroach_pos = torch.nonzero(encroach_mask, as_tuple=False).flatten()
                if encroach_pos.numel() > 0 and (rem_now + 1 <= max_safe_reopen_cap):
                    n_rel = min(12, int(encroach_pos.numel()), max(1, max_safe_reopen_cap - rem_now))
                    rel_slots = encroach_pos[:n_rel]
                    if event_sink is not None:
                        event_sink(_ledger_event("stop_release", round_num, rel_slots, x[0, P + rel_slots]))
                    x[0, P + rel_slots] = mask_id
                    stop_release_count[rel_slots] += 1
                    did_release = True
                    masked_now = canvas_now == mask_id
                    rem_now = int(masked_now.sum().item())
                    stop_now = (~masked_now) & torch.isin(canvas_now, stop_ids_t)
                    content_now = (~masked_now) & (~stop_now)

            # 2. Surplus-step seam revision (when n_rem <= max(2.5, 0.40 * future_calls))
            if (
                revision_en
                and horizon_mode != "linear_eos_guard"
                and (not did_release)
                and future_calls >= 2
            ):
                n_rem_after = float(((1.0 - f_post) * masked_now.float()).sum().item())
                rev_n_rem_cap = max(2.5, 0.40 * float(future_calls))
                if (
                    int(content_now.sum().item()) >= 2
                    and (n_rem_after <= rev_n_rem_cap)
                    and (n_rem_after + 1.0 < float(future_calls))
                    and (rem_now + 1 <= max_safe_reopen_cap)
                ):
                    rev_elig = (
                        content_now
                        & (revision_count == 0)
                        & (commit_entropy >= cfg.revision_min_commit_entropy)
                    )
                    rev_pos = torch.nonzero(rev_elig, as_tuple=False).flatten()
                    if rev_pos.numel() > 0:
                        later_left = (
                            F.max_pool1d(
                                commit_round_idx.float().view(1, 1, L), kernel_size=5, stride=1, padding=2
                            ).view(L)
                            > commit_round_idx.float()
                        )
                        near_stop_or_mask = (
                            F.max_pool1d(
                                (masked_now | stop_now).float().view(1, 1, L),
                                kernel_size=5,
                                stride=1,
                                padding=2,
                            ).view(L)
                            > 0.0
                        )
                        seam_mult = torch.where(
                            later_left | near_stop_or_mask,
                            torch.full_like(commit_entropy, 1.5),
                            torch.ones_like(commit_entropy),
                        )
                        rev_scores = commit_entropy[rev_pos] * seam_mult[rev_pos]
                        n_reopen = (
                            min(cfg.revision_max_per_step, int(rev_pos.numel()))
                            if (
                                future_calls >= 6
                                and rem_now + 2 <= max_safe_reopen_cap
                                and n_rem_after < 0.25 * future_calls
                            )
                            else 1
                        )
                        r_idx = top_k_deterministic(rev_scores, n_reopen)
                        best_surp = rev_pos[r_idx]
                        if event_sink is not None:
                            event_sink(
                                _ledger_event("surplus_revision", round_num, best_surp, x[0, P + best_surp])
                            )
                        x[0, P + best_surp] = mask_id
                        commit_conf[best_surp] = 0.0
                        commit_margin[best_surp] = 0.0
                        commit_entropy[best_surp] = 0.0
                        commit_round_idx[best_surp] = 0
                        revision_count[best_surp] += 1
                        total_reopened += int(best_surp.numel())
                        telemetry["surplus_revisions"] += int(best_surp.numel())

    # -------------------------------------------------------------------------
    # Strict Post-Condition Invariants (`nfe == B_NFE` & Single-Cut Closure)
    # -------------------------------------------------------------------------
    nfe_used = int(backend.nfe_count - nfe_before)
    step_calls_used = int(backend.step_calls - calls_before)
    seq_tokens_used = int(backend.total_seq_tokens - toks_before)

    rem_masks_final = int((x[0, P : P + L] == mask_id).sum().item())
    if rem_masks_final != 0:
        raise RuntimeError(f"Incomplete unmasking in {spec.name}: {rem_masks_final}/{L} slots remained masked.")
    if not torch.equal(x[:, :P], p_tensor):
        raise RuntimeError(f"Prompt prefix tokens mutated during {spec.name}.")
    if (calls_used != B_NFE) or (nfe_used != B_NFE) or (step_calls_used != B_NFE):
        raise RuntimeError(
            f"Fixed-NFE violation in {spec.name}: calls={calls_used}, nfe={nfe_used}, expected={B_NFE}."
        )

    final_canvas = x[0, P : P + L]
    if horizon_mode != "linear_eos_guard":
        fin_stops = torch.nonzero(torch.isin(final_canvas, stop_ids_t), as_tuple=False).flatten()
        fin_conts = torch.nonzero(~torch.isin(final_canvas, stop_ids_t), as_tuple=False).flatten()
        if fin_stops.numel() > 0 and fin_conts.numel() > 0:
            if int(fin_stops[0].item()) < int(fin_conts[-1].item()):
                raise RuntimeError(
                    f"Single-cut violation in {spec.name}: stop at {int(fin_stops[0].item())} "
                    f"< content at {int(fin_conts[-1].item())}."
                )

    gen_ids_list: List[int] = final_canvas.detach().cpu().tolist()
    if ids_only:
        return {
            "variant": spec.name,
            "gen_ids": gen_ids_list,
            "nfe": nfe_used,
            "step_calls": step_calls_used,
            "total_seq_tokens": seq_tokens_used,
            "canvas_len": L,
            "prompt_len": P,
            "reopened_slots": int(total_reopened),
            "max_kc": int(max_kc_observed),
            "telemetry": telemetry,
        }

    gen_text = backend.decode_tokens(gen_ids_list, skip_special_tokens=True)
    raw_text = backend.tokenizer.decode(gen_ids_list, skip_special_tokens=False)
    return {
        "variant": spec.name,
        "gen_ids": gen_ids_list,
        "gen_text": gen_text,
        "raw_text": raw_text,
        "nfe": nfe_used,
        "step_calls": step_calls_used,
        "total_seq_tokens": seq_tokens_used,
        "canvas_len": L,
        "prompt_len": P,
        "reopened_slots": int(total_reopened),
        "max_kc": int(max_kc_observed),
        "unmask_step": unmask_step.detach().cpu().tolist(),
        "step_history": step_history,
        "telemetry": telemetry,
    }


def run_shore_ablation(
    backend: ModelBackend,
    prompt_ids: Union[Dict[str, Any], torch.Tensor, Sequence[int]],
    spec_or_name: Union[str, SHOREAblationSpec],
    *,
    canvas_len: int = 256,
    nfe_budget: int = 64,
    config: SHOREConfig = DEFAULT_SHORE_CONFIG,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Convenience wrapper for running any named `{H, O, R}` or sub-term ablation."""
    if isinstance(spec_or_name, SHOREAblationSpec):
        return decode_shore(
            backend,
            prompt_ids,
            canvas_len=canvas_len,
            nfe_budget=nfe_budget,
            config=config,
            ablation_spec=spec_or_name,
            **kwargs,
        )
    return decode_shore(
        backend,
        prompt_ids,
        canvas_len=canvas_len,
        nfe_budget=nfe_budget,
        variant=str(spec_or_name),
        config=config,
        **kwargs,
    )
