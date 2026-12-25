"""Macro scale (Section 3.1): Online change-point horizon posterior in O(L) time."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_open_boundary_posterior(
    z_raw: torch.Tensor,
    masked: torch.Tensor,
    committed_is_stop: torch.Tensor,
    committed_is_content: torch.Tensor,
    *,
    tau: float = 1.0 / 9.0,
) -> Tuple[torch.Tensor, float, int, int, torch.Tensor]:
    """Evaluate Equation (1) over all change-point cuts h in O(L) prefix sums.

    Returns:
        f_post: Stop CDF `F_j = Pr(h <= j)` of shape `[L]` in `[0, 1]`.
        n_rem: Expected remaining content slots `sum_{j in M} (1 - F_j)`.
        last_content: Rightmost committed content slot `ell_c` (`-1` if none).
        first_stop: Leftmost committed stop slot `s` (`L` if none).
        raw_log_pi: Unmasked unnormalized cut log-scores `log tilde{pi}(h)` of shape `[L + 1]`.
    """
    L = int(z_raw.shape[0])
    device = z_raw.device
    z_clamped = z_raw.clamp(1e-5, 1.0 - 1e-5)

    content_indices = torch.nonzero(committed_is_content, as_tuple=False).flatten()
    stop_indices = torch.nonzero(committed_is_stop, as_tuple=False).flatten()
    last_content = int(content_indices[-1].item()) if content_indices.numel() > 0 else -1
    first_stop = int(stop_indices[0].item()) if stop_indices.numel() > 0 else L

    h_min = max(0, min(L, last_content + 1))
    h_max = L
    obs_mask = masked | committed_is_stop

    log_not_z = torch.where(obs_mask, float(tau) * torch.log1p(-z_clamped), torch.zeros_like(z_clamped))
    log_z = torch.where(obs_mask, float(tau) * torch.log(z_clamped), torch.zeros_like(z_clamped))

    zero_one = torch.zeros(1, dtype=torch.float32, device=device)
    pref_content = torch.cat([zero_one, torch.cumsum(log_not_z, dim=0)], dim=0)
    total_pad = log_z.sum()
    pref_pad = torch.cat([zero_one, torch.cumsum(log_z, dim=0)], dim=0)
    suff_pad = total_pad - pref_pad

    raw_log_pi = pref_content + suff_pad
    h_grid = torch.arange(L + 1, device=device)
    invalid_h = (h_grid < h_min) | (h_grid > h_max)
    log_pi = raw_log_pi.masked_fill(invalid_h, -1e9)

    pi_h = F.softmax(log_pi, dim=0)
    f_post = torch.cumsum(pi_h, dim=0)[:-1].clamp(0.0, 1.0)
    n_rem = float(((1.0 - f_post) * masked.float()).sum().item())
    return f_post, n_rem, last_content, first_stop, raw_log_pi
