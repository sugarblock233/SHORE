"""SHORE: Parallel Decoding of Masked Diffusion LLMs under Spatial Uncertainty."""

from .base_horizon import BaseVocabStopTable, base_structural_stop_context
from .backend import (
    DREAM_Base_REPO_ID,
    DREAM_REPO_ID,
    LLADA_Base_REPO_ID,
    LLADA_REPO_ID,
    ModelBackend,
    create_mock_backend,
)
from .config import SHORE_ABLATION_SPECS, SHOREAblationSpec, SHOREConfig, DEFAULT_SHORE_CONFIG
from .kv_cache import (
    DreamKVEngine,
    HorizonDualCacheProvider,
    LLaDAKVEngine,
    PrefixCacheProvider,
    StockUncachedProvider,
    UncommitEventSink,
    make_kv_engine,
)
from .sampler import decode_shore, run_shore_ablation

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_SHORE_CONFIG",
    "DREAM_Base_REPO_ID",
    "DREAM_REPO_ID",
    "DreamKVEngine",
    "HorizonDualCacheProvider",
    "LLADA_Base_REPO_ID",
    "LLADA_REPO_ID",
    "LLaDAKVEngine",
    "ModelBackend",
    "PrefixCacheProvider",
    "SHOREAblationSpec",
    "SHOREConfig",
    "SHORE_ABLATION_SPECS",
    "StockUncachedProvider",
    "UncommitEventSink",
    "base_structural_stop_context",
    "BaseVocabStopTable",
    "create_mock_backend",
    "decode_shore",
    "make_kv_engine",
    "run_shore_ablation",
]
