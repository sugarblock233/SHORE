"""Configuration and ablation specifications for SHORE."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import torch


@dataclass(frozen=True)
class SHOREConfig:
    """Universal frozen hyperparameters for SHORE (Table 7 in Appendix A; W = 9)."""

    # Spatial window radius w (sets unified spatial scale W = 2w + 1 = 9)
    window_radius: int = 4

    # Macro scale: Change-Point Horizon (Section 3.1)
    boundary_temp_tau: float = 1.0 / 9.0
    survival_thresh: float = 0.25
    pad_posterior_strict: float = 0.94
    pad_raw_z_strict: float = 0.85
    pad_min_offset_strict: int = 24
    pad_posterior_relaxed: float = 0.85
    pad_raw_z_relaxed: float = 0.50
    pace_g_min: float = 0.5625
    pace_g_max: float = 1.25
    pace_kappa: float = 0.55
    pace_h_clip: float = 1.25

    # In-budget boundary revision (Section 3.1 & Appendix B)
    revision_min_commit_entropy: float = 0.22
    revision_max_per_step: int = 2

    # Micro scale: Wavefront Ordering & Readout-Aligned Repulsion (Section 3.2)
    min_wavefront_slots: int = 24
    wavefront_mult_kc: int = 4
    free_certainty_entropy: float = 0.14
    free_certainty_p1: float = 0.95
    wavefront_bonus_alpha: float = 0.25
    wavefront_length_scale: float = 9.0
    repulsion_beta: float = 0.75
    dilation_decay_eta: float = 0.70
    attn_repulsion_gamma: float = 0.55
    attn_scale_factor: float = 15.0

    @classmethod
    def from_coupled_radius(cls, w: int) -> "SHOREConfig":
        """Construct a SHOREConfig with coupled spatial scale W = 2w + 1."""
        if int(w) < 1:
            raise ValueError(f"window_radius w must be >= 1, got {w}")
        w_int = int(w)
        scale_w = float(2 * w_int + 1)
        return cls(
            window_radius=w_int,
            boundary_temp_tau=1.0 / scale_w,
            wavefront_length_scale=scale_w,
        )


DEFAULT_SHORE_CONFIG = SHOREConfig()


@dataclass(frozen=True)
class SHOREAblationSpec:
    """Modular switch specification for SHORE variants and {H, O, R} factorial ablations."""

    name: str
    horizon_mode: str = "shore"  # "shore" | "linear_eos_guard" | "hard_map" | "naive_stop_top1" | "prior"
    entropy_pacing: bool = True
    strict_dual_pad_gate: bool = True
    stop_release_enabled: bool = True
    revision_enabled: bool = True
    use_deadline_kc: bool = True

    wavefront_enabled: bool = True
    certainty_escape_enabled: bool = True
    front_bonus_alpha: Optional[float] = None

    repulsion_beta: Optional[float] = None
    attn_repulsion_gamma: Optional[float] = None
    disable_lexical_filter: bool = False
    disable_local_kernel: bool = False
    disable_bc_overlap: bool = False

    footprint_win_radius: Optional[int] = None
    coupled_scale_w: Optional[int] = None
    survival_thresh: Optional[float] = None
    pace_g_min: Optional[float] = None
    pace_g_max: Optional[float] = None
    pace_kappa: Optional[float] = None
    prior_log_pi: Optional[torch.Tensor] = None


def resolve_effective_config(
    spec: Optional[SHOREAblationSpec],
    base_cfg: SHOREConfig = DEFAULT_SHORE_CONFIG,
) -> SHOREConfig:
    """Apply coupled scale W = 2w + 1 if specified in `spec`."""
    if spec is None or spec.coupled_scale_w is None:
        return base_cfg
    w = int(spec.coupled_scale_w)
    if w < 1:
        raise ValueError(f"coupled_scale_w must be >= 1, got {w}")
    scale = float(2 * w + 1)
    return replace(
        base_cfg,
        window_radius=w,
        wavefront_length_scale=scale,
        boundary_temp_tau=1.0 / scale,
    )


_H_OFF = dict(
    horizon_mode="linear_eos_guard",
    entropy_pacing=False,
    strict_dual_pad_gate=False,
    stop_release_enabled=False,
    revision_enabled=False,
)
_H_ON = dict(
    horizon_mode="shore",
    entropy_pacing=True,
    strict_dual_pad_gate=True,
    stop_release_enabled=True,
    revision_enabled=True,
)
_O_OFF = dict(
    wavefront_enabled=False,
    certainty_escape_enabled=False,
    front_bonus_alpha=0.0,
)
_O_ON = dict(
    wavefront_enabled=True,
    certainty_escape_enabled=True,
    front_bonus_alpha=None,
)
_R_OFF = dict(
    repulsion_beta=0.0,
    attn_repulsion_gamma=0.0,
    disable_lexical_filter=True,
)
_R_ON = dict(
    repulsion_beta=None,
    attn_repulsion_gamma=None,
    disable_lexical_filter=False,
)

_CORE_BASE = dict(
    horizon_mode="shore",
    entropy_pacing=False,
    strict_dual_pad_gate=False,
    stop_release_enabled=False,
    revision_enabled=False,
    use_deadline_kc=False,
    wavefront_enabled=True,
    certainty_escape_enabled=False,
    front_bonus_alpha=0.0,
    repulsion_beta=None,
    attn_repulsion_gamma=0.0,
    disable_lexical_filter=True,
    disable_local_kernel=True,
    disable_bc_overlap=False,
)

SHORE_ABLATION_SPECS: Dict[str, SHOREAblationSpec] = {
    # Primary named variants
    "shore": SHOREAblationSpec(name="shore"),
    "shore_fast": SHOREAblationSpec(name="shore_fast", attn_repulsion_gamma=0.0),
    "shore_core": SHOREAblationSpec(name="shore_core", **_CORE_BASE),
    # 2^3 {H, O, R} factorial lattice (Table 2)
    "lat_000": SHOREAblationSpec(name="lat_000", **_H_OFF, **_O_OFF, **_R_OFF),
    "lat_100": SHOREAblationSpec(name="lat_100", **_H_ON, **_O_OFF, **_R_OFF),
    "lat_010": SHOREAblationSpec(name="lat_010", **_H_OFF, **_O_ON, **_R_OFF),
    "lat_001": SHOREAblationSpec(name="lat_001", **_H_OFF, **_O_OFF, **_R_ON),
    "lat_110": SHOREAblationSpec(name="lat_110", **_H_ON, **_O_ON, **_R_OFF),
    "lat_101": SHOREAblationSpec(name="lat_101", **_H_ON, **_O_OFF, **_R_ON),
    "lat_011": SHOREAblationSpec(name="lat_011", **_H_OFF, **_O_ON, **_R_ON),
    "lat_111": SHOREAblationSpec(name="lat_111"),
    # Repulsion single-term additions onto H+O (Table 3)
    "sub_stutter_only": SHOREAblationSpec(
        name="sub_stutter_only",
        repulsion_beta=0.0,
        attn_repulsion_gamma=0.0,
        disable_lexical_filter=False,
    ),
    "sub_attn_only": SHOREAblationSpec(
        name="sub_attn_only",
        repulsion_beta=0.0,
        attn_repulsion_gamma=None,
        disable_lexical_filter=True,
    ),
    "sub_kernel_only": SHOREAblationSpec(
        name="sub_kernel_only",
        repulsion_beta=None,
        attn_repulsion_gamma=0.0,
        disable_lexical_filter=True,
        disable_local_kernel=False,
        disable_bc_overlap=True,
    ),
    "sub_bc_only": SHOREAblationSpec(
        name="sub_bc_only",
        repulsion_beta=None,
        attn_repulsion_gamma=0.0,
        disable_lexical_filter=True,
        disable_local_kernel=True,
        disable_bc_overlap=False,
    ),
    "sub_no_bc": SHOREAblationSpec(name="sub_no_bc", disable_bc_overlap=True),
    # Horizon counterfactuals & scale sensitivity
    "hard_map": SHOREAblationSpec(name="hard_map", horizon_mode="hard_map"),
    "naive_horizon": SHOREAblationSpec(name="naive_horizon", horizon_mode="naive_stop_top1"),
    "no_revision": SHOREAblationSpec(name="no_revision", stop_release_enabled=False, revision_enabled=False),
    "scale_w1": SHOREAblationSpec(name="scale_w1", coupled_scale_w=1),
    "scale_w2": SHOREAblationSpec(name="scale_w2", coupled_scale_w=2),
    "scale_w3": SHOREAblationSpec(name="scale_w3", coupled_scale_w=3),
    "scale_w5": SHOREAblationSpec(name="scale_w5", coupled_scale_w=5),
    "scale_w6": SHOREAblationSpec(name="scale_w6", coupled_scale_w=6),
}

SUPPORTED_VARIANTS: Tuple[str, ...] = tuple(SHORE_ABLATION_SPECS.keys())
