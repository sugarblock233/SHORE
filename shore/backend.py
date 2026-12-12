"""Unified frozen BF16 model wrapper for LLaDA (delta=0) and Dream (delta=1)."""

from __future__ import annotations

import inspect
import math
import os
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default HuggingFace repository IDs and special token IDs
LLADA_REPO_ID = "GSAI-ML/LLaDA-8B-Instruct"
LLADA_Base_REPO_ID = "GSAI-ML/LLaDA-8B-Base"
LLADA_MASK_ID = 126336
LLADA_EOS_ID = 126081
LLADA_EOT_ID = 126348
LLADA_HASH4_ID = 2262
LLADA_NEWLINE_ID = 198

DREAM_REPO_ID = "Dream-org/Dream-v0-Instruct-7B"
DREAM_Base_REPO_ID = "Dream-org/Dream-v0-Base-7B"
DREAM_MASK_ID = 151666
DREAM_EOS_ID = 151643
DREAM_IM_END_ID = 151645

CHAT_END_TOKEN_STRINGS: Tuple[str, ...] = (
    "<|im_end|>",
    "<|eot_id|>",
    "<|endoftext|>",
    "<｜end▁of▁sentence｜>",
)


def resolve_model_path(
    model_family: str,
    model_path: Optional[str] = None,
    *,
    is_base: bool = False,
) -> str:
    """Resolve explicit checkpoint path, environment variable override, or HuggingFace Hub ID."""
    family = model_family.strip().lower()
    if family not in ("llada", "dream"):
        raise ValueError(f"Unsupported model_family={model_family!r}; expected 'llada' or 'dream'.")
    if model_path:
        return str(model_path)

    if family == "llada":
        env_key = "LLADA_BASE_MODEL_PATH" if is_base else "LLADA_MODEL_PATH"
        return os.environ.get(env_key) or (LLADA_Base_REPO_ID if is_base else LLADA_REPO_ID)

    env_key = "DREAM_BASE_MODEL_PATH" if is_base else "DREAM_MODEL_PATH"
    return os.environ.get(env_key) or (DREAM_Base_REPO_ID if is_base else DREAM_REPO_ID)


def _safe_convert_token_to_id(tokenizer: Any, token_str: str, vocab_limit: Optional[int] = None) -> Optional[int]:
    if tokenizer is None:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        try:
            tid = tokenizer.convert_tokens_to_ids(token_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                if vocab_limit is None or tid < vocab_limit:
                    return int(tid)
        except Exception:
            pass
    if hasattr(tokenizer, "encode"):
        try:
            ids = tokenizer.encode(token_str, add_special_tokens=False)
            if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], int) and ids[0] >= 0 and ids[0] != unk_id:
                if vocab_limit is None or ids[0] < vocab_limit:
                    return int(ids[0])
        except Exception:
            pass
    return None


def _resolve_special_token_id(tokenizer: Any, token_str: str, vocab_limit: Optional[int] = None) -> Optional[int]:
    """Resolve `token_str` strictly if registered as a special token in `tokenizer`."""
    if tokenizer is None or not hasattr(tokenizer, "convert_tokens_to_ids"):
        return None
    special_toks_attr = getattr(tokenizer, "all_special_tokens", None)
    if special_toks_attr is not None and token_str not in set(special_toks_attr):
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    try:
        tid = tokenizer.convert_tokens_to_ids(token_str)
    except Exception:
        return None
    if not isinstance(tid, int) or tid < 0 or tid == unk_id:
        return None
    if vocab_limit is not None and tid >= vocab_limit:
        return None
    added_dec = getattr(tokenizer, "added_tokens_decoder", None)
    if special_toks_attr is None and isinstance(added_dec, dict) and tid in added_dec:
        if getattr(added_dec[tid], "special", True) is False:
            return None
    return int(tid)


def locate_transformer_blocks(model: nn.Module) -> Optional[List[nn.Module]]:
    """Locate transformer decoder blocks on LLaDA (`blocks` / `block_groups`) or Dream (`layers`)."""
    unwrapped = model.module if hasattr(model, "module") else model
    inner = getattr(unwrapped, "model", unwrapped)
    transformer = getattr(inner, "transformer", inner)
    if hasattr(transformer, "blocks") and isinstance(transformer.blocks, (nn.ModuleList, list, tuple)):
        return list(transformer.blocks)
    if hasattr(transformer, "block_groups") and isinstance(
        transformer.block_groups, (nn.ModuleList, list, tuple)
    ):
        flat: List[nn.Module] = []
        for grp in transformer.block_groups:
            if isinstance(grp, (nn.ModuleList, list, tuple)):
                flat.extend(grp)
            else:
                flat.append(grp)
        return flat
    if hasattr(transformer, "layers") and isinstance(transformer.layers, (nn.ModuleList, list, tuple)):
        return list(transformer.layers)
    return None


class ModelBackend:
    """Unified frozen `torch.bfloat16` dLLM wrapper with forward pre-hook NFE & cache guard."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        model_family: str,
        *,
        device: Optional[Union[str, torch.device]] = None,
        strict_no_cache: bool = True,
        mask_id: Optional[int] = None,
        eos_id: Optional[int] = None,
        eot_id: Optional[int] = None,
        hash4_id: Optional[int] = None,
        newline_id: Optional[int] = None,
        model_path: str = "",
    ) -> None:
        family = model_family.strip().lower()
        if family not in ("llada", "dream"):
            raise ValueError(f"Unsupported model_family={model_family!r}; expected 'llada' or 'dream'.")

        self.model: nn.Module = model
        self.tokenizer: Any = tokenizer
        self.model_family: str = family
        self.delta: int = 0 if family == "llada" else 1
        self.model_path: str = model_path

        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        first_param = next(self.model.parameters(), None)
        if device is not None:
            self.device = torch.device(device)
        elif first_param is not None:
            self.device = first_param.device
        else:
            self.device = torch.device("cpu")
        self.dtype: torch.dtype = first_param.dtype if first_param is not None else torch.bfloat16

        cfg = getattr(self.model, "config", None)
        cfg_vocab = getattr(cfg, "vocab_size", None)
        tok_vocab = getattr(self.tokenizer, "vocab_size", None)
        if isinstance(cfg_vocab, int) and cfg_vocab > 0:
            self.vocab_size: int = int(cfg_vocab)
        elif isinstance(tok_vocab, int) and tok_vocab > 0:
            self.vocab_size = int(tok_vocab)
        else:
            self.vocab_size = 152064 if family == "dream" else 126464

        if family == "llada":
            self.mask_id: int = int(mask_id if mask_id is not None else LLADA_MASK_ID)
            self.eos_id: int = int(eos_id if eos_id is not None else LLADA_EOS_ID)
            default_eot = LLADA_EOT_ID if LLADA_EOT_ID < self.vocab_size else self.eos_id
            self.eot_id: int = int(eot_id if eot_id is not None else default_eot)
            self.im_end_id: Optional[int] = _resolve_special_token_id(
                self.tokenizer, "<|im_end|>", vocab_limit=self.vocab_size
            )
            default_hash4 = (
                LLADA_HASH4_ID
                if self.vocab_size > LLADA_HASH4_ID
                else _safe_convert_token_to_id(self.tokenizer, "####", vocab_limit=self.vocab_size)
            )
            default_nl = (
                LLADA_NEWLINE_ID
                if self.vocab_size > LLADA_NEWLINE_ID
                else _safe_convert_token_to_id(self.tokenizer, "\n", vocab_limit=self.vocab_size)
            )
            self.hash4_id: int = int(
                hash4_id if hash4_id is not None else (default_hash4 if default_hash4 is not None else -999)
            )
            self.newline_id: int = int(
                newline_id if newline_id is not None else (default_nl if default_nl is not None else -999)
            )
        else:
            self.mask_id = int(mask_id if mask_id is not None else DREAM_MASK_ID)
            self.eos_id = int(eos_id if eos_id is not None else DREAM_EOS_ID)
            resolved_im_end = _resolve_special_token_id(
                self.tokenizer, "<|im_end|>", vocab_limit=self.vocab_size
            )
            self.im_end_id = resolved_im_end
            if eot_id is not None:
                self.eot_id = int(eot_id)
            elif resolved_im_end is not None and resolved_im_end != self.mask_id:
                self.eot_id = int(resolved_im_end)
            else:
                self.eot_id = int(self.eos_id)
            resolved_hash4 = _safe_convert_token_to_id(self.tokenizer, "####", vocab_limit=self.vocab_size)
            resolved_nl = _safe_convert_token_to_id(self.tokenizer, "\n", vocab_limit=self.vocab_size)
            self.hash4_id = int(
                hash4_id if hash4_id is not None else (resolved_hash4 if resolved_hash4 is not None else -999)
            )
            self.newline_id = int(
                newline_id if newline_id is not None else (resolved_nl if resolved_nl is not None else -999)
            )

        stop_set = {self.eos_id, self.eot_id}
        if self.im_end_id is not None:
            stop_set.add(self.im_end_id)
        for tok_s in CHAT_END_TOKEN_STRINGS:
            tid = _resolve_special_token_id(self.tokenizer, tok_s, vocab_limit=self.vocab_size)
            if tid is not None:
                stop_set.add(tid)
        tok_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int) and 0 <= tok_eos < self.vocab_size:
            stop_set.add(int(tok_eos))
        elif isinstance(tok_eos, (list, tuple)):
            for t in tok_eos:
                if isinstance(t, int) and 0 <= t < self.vocab_size:
                    stop_set.add(int(t))
        gen_cfg = getattr(self.model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None)
        if isinstance(gen_eos, int) and 0 <= gen_eos < self.vocab_size:
            stop_set.add(int(gen_eos))
        elif isinstance(gen_eos, (list, tuple)):
            for t in gen_eos:
                if isinstance(t, int) and 0 <= t < self.vocab_size:
                    stop_set.add(int(t))
        stop_set.discard(self.mask_id)
        self.stop_token_ids: Tuple[int, ...] = tuple(sorted(t for t in stop_set if 0 <= t < self.vocab_size))

        self._accepts_var_kw = False
        self._accepted_kw_names = set()
        try:
            sig = inspect.signature(self.model.forward)
            for p_name, p_obj in sig.parameters.items():
                if p_obj.kind == inspect.Parameter.VAR_KEYWORD:
                    self._accepts_var_kw = True
                elif p_obj.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):
                    self._accepted_kw_names.add(p_name)
        except (TypeError, ValueError):
            self._accepts_var_kw = True

        self.nfe_count: int = 0
        self.step_calls: int = 0
        self.total_seq_tokens: int = 0
        self.max_seq_len_seen: int = 0

        self._strict_no_cache: bool = True
        self.strict_no_cache = bool(strict_no_cache)

        prev_handle = getattr(self.model, "_shore_pre_hook_handle", None)
        if prev_handle is not None:
            try:
                prev_handle.remove()
            except Exception:
                pass
        self._pre_hook_handle = self.model.register_forward_pre_hook(
            self._forward_pre_hook, with_kwargs=True
        )
        setattr(self.model, "_shore_pre_hook_handle", self._pre_hook_handle)

    @property
    def strict_no_cache(self) -> bool:
        return self._strict_no_cache

    @strict_no_cache.setter
    def strict_no_cache(self, value: bool) -> None:
        self._strict_no_cache = bool(value)
        cfg = getattr(self.model, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache") and self._strict_no_cache:
            cfg.use_cache = False

    def _forward_pre_hook(
        self, module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> None:
        if self._strict_no_cache:
            use_cache_val = kwargs.get("use_cache", False)
            past_kv = kwargs.get("past_key_values", None)
            kv_cache_val = kwargs.get("kv_cache", None)
            dual_cache_val = kwargs.get("dual_cache", False)
            if (
                bool(use_cache_val)
                or (past_kv is not None and past_kv is not False)
                or (kv_cache_val is not None and kv_cache_val is not False)
                or bool(dual_cache_val)
            ):
                raise RuntimeError(
                    "ModelBackend strict_no_cache guard: native KV-cache arguments are disabled "
                    "during uncached fixed-NFE evaluation."
                )

        batch_tensor: Optional[torch.Tensor] = kwargs.get("input_ids", None)
        if batch_tensor is None and len(args) > 0 and isinstance(args[0], torch.Tensor):
            batch_tensor = args[0]
        if batch_tensor is None:
            batch_tensor = kwargs.get("inputs_embeds", None)
        if batch_tensor is None:
            for item in args:
                if isinstance(item, torch.Tensor):
                    batch_tensor = item
                    break
        if batch_tensor is None:
            for item in kwargs.values():
                if isinstance(item, torch.Tensor):
                    batch_tensor = item
                    break

        if batch_tensor is not None:
            bsz = int(batch_tensor.shape[0]) if batch_tensor.ndim >= 1 else 1
            seq_len = int(batch_tensor.shape[1]) if batch_tensor.ndim >= 2 else int(batch_tensor.shape[0])
        else:
            bsz = 1
            seq_len = 0

        self.nfe_count += bsz
        self.step_calls += 1
        self.total_seq_tokens += bsz * seq_len
        if seq_len > self.max_seq_len_seen:
            self.max_seq_len_seen = seq_len

    def reset_counters(self) -> None:
        self.nfe_count = 0
        self.step_calls = 0
        self.total_seq_tokens = 0
        self.max_seq_len_seen = 0

    def remove_hooks(self) -> None:
        if self._pre_hook_handle is not None:
            self._pre_hook_handle.remove()
            self._pre_hook_handle = None
        if getattr(self.model, "_shore_pre_hook_handle", None) is not None:
            setattr(self.model, "_shore_pre_hook_handle", None)

    def align_raw_logits(self, raw_logits: torch.Tensor) -> torch.Tensor:
        """Align raw `[B, S, V]` logits so index `j` predicts token at slot `j` (shifts Dream by delta=1)."""
        if self.delta == 1:
            return torch.cat([raw_logits[:, :1], raw_logits[:, :-1]], dim=1).float()
        return raw_logits.float()

    @torch.inference_mode()
    def forward_aligned_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        **model_kwargs: Any,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        call_kwargs: Dict[str, Any] = dict(model_kwargs)
        if "use_cache" not in call_kwargs and self._strict_no_cache:
            if self._accepts_var_kw or "use_cache" in self._accepted_kw_names:
                call_kwargs["use_cache"] = False
        if attention_mask is not None:
            if self._accepts_var_kw or "attention_mask" in self._accepted_kw_names:
                call_kwargs["attention_mask"] = attention_mask
        if output_attentions:
            if self._accepts_var_kw or "output_attentions" in self._accepted_kw_names:
                call_kwargs["output_attentions"] = True

        raw_out = self.model(input_ids, **call_kwargs)
        if hasattr(raw_out, "logits"):
            raw_logits = raw_out.logits
        elif isinstance(raw_out, tuple):
            raw_logits = raw_out[0]
        else:
            raw_logits = raw_out

        aligned_fp32 = self.align_raw_logits(raw_logits)
        extra_dict: Dict[str, Any] = {
            "attentions": getattr(raw_out, "attentions", None) if output_attentions else None,
            "hidden_states": getattr(raw_out, "hidden_states", None),
        }
        return aligned_fp32, extra_dict

    @torch.inference_mode()
    def forward_canvas_logits(
        self,
        input_ids: torch.Tensor,
        prompt_len: int,
        canvas_len: Optional[int] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        aligned_fp32, _ = self.forward_aligned_logits(
            input_ids, attention_mask=attention_mask, output_attentions=False
        )
        if canvas_len is None:
            return aligned_fp32[:, prompt_len:]
        return aligned_fp32[:, prompt_len : prompt_len + canvas_len]

    def decode_tokens(
        self,
        token_ids: Union[torch.Tensor, Sequence[int]],
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(token_ids, torch.Tensor):
            ids_list = token_ids.detach().cpu().tolist()
        else:
            ids_list = [int(t) for t in token_ids]

        if skip_special_tokens:
            stop_set = set(self.stop_token_ids)
            trimmed: List[int] = []
            for tid in ids_list:
                if tid in stop_set:
                    break
                if tid == self.mask_id:
                    continue
                trimmed.append(tid)
            ids_list = trimmed

        text = self.tokenizer.decode(ids_list, skip_special_tokens=skip_special_tokens)
        if skip_special_tokens:
            for marker in CHAT_END_TOKEN_STRINGS:
                if marker in text:
                    text = text.split(marker)[0]
        return text

    @classmethod
    def from_pretrained(
        cls,
        model_family: str,
        model_path: Optional[str] = None,
        *,
        is_base: bool = False,
        device: Union[str, torch.device] = "cuda",
        strict_no_cache: bool = True,
        attn_implementation: Optional[str] = None,
        local_files_only: Optional[bool] = None,
    ) -> "ModelBackend":
        from transformers import AutoModel, AutoTokenizer

        family = model_family.strip().lower()
        resolved = resolve_model_path(family, model_path, is_base=is_base)
        if local_files_only is None:
            local_files_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1" or Path(resolved).is_dir()

        tok_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "local_files_only": bool(local_files_only),
        }
        model_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
            "local_files_only": bool(local_files_only),
        }
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        tokenizer = AutoTokenizer.from_pretrained(resolved, **tok_kwargs)
        model = AutoModel.from_pretrained(resolved, **model_kwargs).to(device)
        model.eval()
        for param in model.parameters():
            if param.is_floating_point() and param.dtype != torch.bfloat16:
                raise RuntimeError(
                    f"ModelBackend requires frozen torch.bfloat16 weights, got dtype {param.dtype}"
                )

        return cls(
            model=model,
            tokenizer=tokenizer,
            model_family=family,
            device=device,
            strict_no_cache=strict_no_cache,
            model_path=resolved,
        )


@torch.inference_mode()
def forward_canvas_logits_and_last_attn(
    backend: ModelBackend,
    input_ids: torch.Tensor,
    prompt_len: int,
    canvas_len: int,
    *,
    capture_attention: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run one frozen forward pass returning `(canvas_logits_fp32 [L, V], A_canvas [L, L])`.

    When `capture_attention=True`, captures only the final transformer block's head-averaged
    readout-aligned attention slice `A_canvas[j, i] = A_last[P + j - delta, P + i]`.
    """
    if not capture_attention:
        logits_c = backend.forward_canvas_logits(input_ids, prompt_len, canvas_len)[0]
        return logits_c, None

    P = int(prompt_len)
    L = int(canvas_len)
    delta = int(backend.delta)
    q_start = max(0, P - delta)
    q_end = q_start + L

    blocks = locate_transformer_blocks(backend.model)
    if blocks:
        last_block = blocks[-1]
        captured: List[Optional[torch.Tensor]] = [None]

        # Path A: LLaDA (`LLaDABlock._scaled_dot_product_attention`)
        if hasattr(last_block, "_scaled_dot_product_attention"):
            original_sdpa = last_block._scaled_dot_product_attention

            def _patched_llada_sdpa(
                self_blk: Any,
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                attn_mask: Optional[torch.Tensor] = None,
                dropout_p: float = 0.0,
                is_causal: bool = False,
            ) -> torch.Tensor:
                q_sub = q[:, :, q_start:q_end, :]
                k_all = k
                if q_sub.size(1) != k_all.size(1):
                    rep = q_sub.size(1) // k_all.size(1)
                    k_all = k_all.repeat_interleave(rep, dim=1, output_size=q_sub.size(1))
                scores = torch.matmul(
                    q_sub.float(), k_all.float().transpose(-1, -2)
                ) / math.sqrt(max(1, q_sub.size(-1)))
                if attn_mask is not None and isinstance(attn_mask, torch.Tensor):
                    sub_mask = attn_mask[..., q_start:q_end, :]
                    if sub_mask.dtype == torch.bool:
                        scores = scores.masked_fill(~sub_mask, float("-inf"))
                    else:
                        scores = scores + sub_mask.float()
                attn_probs = torch.softmax(scores, dim=-1)
                captured[0] = attn_probs[0, :, :, P : P + L].mean(dim=0).detach()
                return original_sdpa(
                    q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal
                )

            last_block._scaled_dot_product_attention = types.MethodType(_patched_llada_sdpa, last_block)
            try:
                aligned_full, _ = backend.forward_aligned_logits(input_ids, output_attentions=False)
            finally:
                last_block._scaled_dot_product_attention = original_sdpa

            return aligned_full[0, P : P + L], captured[0]

        # Path B: Dream (`DreamDecoderLayer.self_attn`)
        if hasattr(last_block, "self_attn") and hasattr(last_block.self_attn, "q_proj"):
            self_attn_mod = last_block.self_attn
            original_attn_fwd = self_attn_mod.forward

            def _patched_dream_attn(
                sa: Any,
                hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_value: Optional[Any] = None,
                output_attentions: bool = False,
                use_cache: bool = False,
                cache_position: Optional[torch.LongTensor] = None,
                position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                **extra_kw: Any,
            ) -> Any:
                bsz, seq_len, _ = hidden_states.size()
                q_states = sa.q_proj(hidden_states).view(bsz, seq_len, sa.num_heads, sa.head_dim).transpose(1, 2)
                k_states = (
                    sa.k_proj(hidden_states)
                    .view(bsz, seq_len, sa.num_key_value_heads, sa.head_dim)
                    .transpose(1, 2)
                )
                v_states = (
                    sa.v_proj(hidden_states)
                    .view(bsz, seq_len, sa.num_key_value_heads, sa.head_dim)
                    .transpose(1, 2)
                )

                fwd_globals = sa.__class__.forward.__globals__
                apply_rope = fwd_globals["apply_rotary_pos_emb"]
                rep_kv = fwd_globals["repeat_kv"]

                if position_embeddings is None:
                    cos, sin = sa.rotary_emb(v_states, position_ids)
                else:
                    cos, sin = position_embeddings
                q_states, k_states = apply_rope(q_states, k_states, cos, sin)
                k_states = rep_kv(k_states, sa.num_key_value_groups)
                v_states = rep_kv(v_states, sa.num_key_value_groups)

                q_sub = q_states[:, :, q_start:q_end, :].float()
                scores = torch.matmul(q_sub, k_states.float().transpose(2, 3)) / math.sqrt(max(1, sa.head_dim))
                if attention_mask is not None and isinstance(attention_mask, torch.Tensor):
                    sub_mask_d = attention_mask[..., q_start:q_end, : k_states.shape[-2]]
                    if sub_mask_d.dtype == torch.bool:
                        scores = scores.masked_fill(~sub_mask_d, float("-inf"))
                    else:
                        scores = scores + sub_mask_d.float()
                attn_probs = torch.softmax(scores, dim=-1)
                captured[0] = attn_probs[0, :, :, P : P + L].mean(dim=0).detach()

                if q_states.device.type == "cuda" and isinstance(attention_mask, torch.Tensor):
                    q_states = q_states.contiguous()
                    k_states = k_states.contiguous()
                    v_states = v_states.contiguous()
                attn_mask_t = (
                    (attention_mask if attention_mask.dtype == torch.bool else attention_mask.to(q_states.dtype))
                    if isinstance(attention_mask, torch.Tensor)
                    else None
                )
                attn_out = F.scaled_dot_product_attention(
                    q_states,
                    k_states,
                    v_states,
                    attn_mask=attn_mask_t,
                    dropout_p=sa.attention_dropout if sa.training else 0.0,
                    is_causal=False,
                )
                attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, sa.hidden_size)
                attn_out = sa.o_proj(attn_out)
                return attn_out, None, past_key_value

            self_attn_mod.forward = types.MethodType(_patched_dream_attn, self_attn_mod)
            try:
                aligned_full, _ = backend.forward_aligned_logits(input_ids, output_attentions=False)
            finally:
                self_attn_mod.forward = original_attn_fwd

            return aligned_full[0, P : P + L], captured[0]

    # Path C: Generic HuggingFace / MockDiffusionModel (`output_attentions=True` in 1 pass)
    aligned_full, extra = backend.forward_aligned_logits(input_ids, output_attentions=True)
    attns = extra.get("attentions")
    a_canvas: Optional[torch.Tensor] = None
    if attns:
        valid_layers = [lyr for lyr in attns if lyr is not None]
        if valid_layers:
            last_a = valid_layers[-1].float()
            if last_a.ndim == 4 and last_a.shape[-1] >= P + L and last_a.shape[-2] >= q_end:
                a_canvas = last_a[0, :, q_start:q_end, P : P + L].mean(dim=0).detach()
    return aligned_full[0, P : P + L], a_canvas


# -----------------------------------------------------------------------------
# Deterministic Lightweight Mock Backend for Fast Unit Tests
# -----------------------------------------------------------------------------


class MockTokenizer:
    """Deterministic lightweight tokenizer for offline unit testing."""

    def __init__(
        self,
        vocab_size: int = 512,
        mask_id: int = 500,
        eos_id: int = 501,
        eot_id: int = 502,
        im_end_id: Optional[int] = 503,
        hash4_id: int = 504,
        newline_id: int = 505,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.mask_token_id = int(mask_id)
        self.eos_token_id = int(eos_id)
        self.pad_token_id = int(eos_id)
        self.unk_token_id = 0

        self._id_to_tok: Dict[int, str] = {
            0: "<unk>",
            1: " ",
            2: "def",
            3: " return",
            4: " for",
            5: " if",
            6: " while",
            7: " range",
            8: " sorted",
            9: " len",
            10: " enumerate",
            11: " sum",
            12: " append",
            13: " items",
            14: " values",
            15: " nums",
            16: " target",
            17: " total",
            18: " minutes",
            19: " dollars",
            20: " apples",
            21: " hours",
            22: " speed",
            23: " distance",
            24: " profit",
            25: " result",
            26: " 24",
            27: " 12",
            28: " 8",
            29: " 6",
            30: " 4",
            31: " 3",
            32: " +",
            33: " -",
            34: " *",
            35: " /",
            36: " =",
            37: "(",
            38: ")",
            39: ":",
            40: "x",
            41: "arr",
            42: "\\boxed{",
            43: "}",
            int(mask_id): "<|mask|>",
            int(eos_id): "<|endoftext|>",
            int(eot_id): "<|eot_id|>",
            int(hash4_id): "####",
            int(newline_id): "\n",
        }
        if im_end_id is not None:
            self._id_to_tok[int(im_end_id)] = "<|im_end|>"

        special_list = ["<unk>", "<|mask|>", "<|endoftext|>"]
        if int(eot_id) in self._id_to_tok and self._id_to_tok[int(eot_id)] == "<|eot_id|>":
            special_list.append("<|eot_id|>")
        if im_end_id is not None:
            special_list.append("<|im_end|>")
        self.all_special_tokens: List[str] = special_list

        for tid in range(44, min(self.vocab_size, 490)):
            if tid not in self._id_to_tok:
                self._id_to_tok[tid] = f" tok{tid}"
        self._tok_to_id: Dict[str, int] = {v: k for k, v in self._id_to_tok.items()}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._tok_to_id.get(token, self.unk_token_id)

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> Union[str, List[int]]:
        joined = "\n".join(f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}" for m in messages)
        if add_generation_prompt:
            joined += "\n<|assistant|>\n"
        return self.encode(joined, add_special_tokens=False) if tokenize else joined

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return []
        if text in self._tok_to_id:
            return [self._tok_to_id[text]]
        ids: List[int] = []
        for word in text.replace("\n", " \n ").split(" "):
            if not word:
                continue
            if word == "\n" and "\n" in self._tok_to_id:
                ids.append(self._tok_to_id["\n"])
            elif (" " + word) in self._tok_to_id:
                ids.append(self._tok_to_id[" " + word])
            elif word in self._tok_to_id:
                ids.append(self._tok_to_id[word])
            else:
                hi = max(45, min(self.vocab_size - 20, 480))
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(word))
                ids.append(44 + (h % (hi - 44)))
        return ids or [1]

    def decode(
        self,
        token_ids: Union[int, Sequence[int], torch.Tensor],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        if isinstance(token_ids, int):
            ids = [token_ids]
        elif isinstance(token_ids, torch.Tensor):
            ids = token_ids.detach().cpu().tolist()
            if isinstance(ids, int):
                ids = [ids]
        else:
            ids = [int(t) for t in token_ids]
        specials = {self.mask_token_id, self.eos_token_id}
        for tok_s in CHAT_END_TOKEN_STRINGS:
            if tok_s in self._tok_to_id:
                specials.add(self._tok_to_id[tok_s])
        pieces: List[str] = []
        for tid in ids:
            if skip_special_tokens and tid in specials:
                continue
            pieces.append(self._id_to_tok.get(int(tid), f" tok{int(tid) % 100}"))
        return "".join(pieces)


class MockDiffusionModel(nn.Module):
    """Tiny `torch.bfloat16` bidirectional self-attention model for unit testing."""

    def __init__(
        self,
        vocab_size: int = 512,
        hidden_size: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        eos_token_id: int = 501,
        seed: int = 42,
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            use_cache=False,
            eos_token_id=eos_token_id,
            pad_token_id=eos_token_id,
        )
        self.generation_config = SimpleNamespace(eos_token_id=[eos_token_id])
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.08, generator=g)
        self.pos_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.normal_(self.pos_proj.weight, mean=0.0, std=0.08, generator=g)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        for layer in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.normal_(layer.weight, mean=0.0, std=0.08, generator=g)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.12, generator=g)
        self.model = SimpleNamespace(embed_tokens=self.embed_tokens, transformer=SimpleNamespace(wte=self.embed_tokens))
        self.to(torch.bfloat16)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Either input_ids or inputs_embeds must be provided.")
            h = self.embed_tokens(input_ids)
        else:
            h = inputs_embeds.to(self.embed_tokens.weight.dtype)

        bsz, seq_len, dim = h.shape
        pos_idx = torch.arange(seq_len, device=h.device, dtype=torch.float32).unsqueeze(-1)
        freq = torch.arange(dim, device=h.device, dtype=torch.float32).unsqueeze(0) + 1.0
        pos_emb = (0.05 * torch.sin(pos_idx / (4.0 + freq))).to(h.dtype).unsqueeze(0)
        h = h + self.pos_proj(pos_emb)

        n_heads = self.config.num_attention_heads
        head_dim = dim // n_heads
        q = self.q_proj(h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(max(1, head_dim))
        if attention_mask is not None and attention_mask.ndim == 2:
            mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask, -1e4)
        attn_probs = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_probs.to(h.dtype), v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        h_out = h + ctx
        logits = self.lm_head(h_out)

        attentions = (
            tuple(attn_probs.to(h.dtype) for _ in range(self.config.num_hidden_layers))
            if output_attentions
            else None
        )
        hidden_states = (h, h_out) if output_hidden_states else None
        return SimpleNamespace(
            logits=logits,
            attentions=attentions,
            hidden_states=hidden_states,
            past_key_values=None,
        )


def create_mock_backend(
    model_family: str = "llada",
    *,
    vocab_size: int = 512,
    hidden_size: int = 32,
    device: Union[str, torch.device] = "cpu",
    strict_no_cache: bool = True,
    seed: int = 42,
) -> ModelBackend:
    family = model_family.strip().lower()
    vocab_size = max(vocab_size, 512)
    mask_id = vocab_size - 12
    eos_id = vocab_size - 11
    eot_id = vocab_size - 10 if family == "llada" else vocab_size - 9
    im_end_id = vocab_size - 9 if family == "dream" else None
    hash4_id = vocab_size - 8
    newline_id = vocab_size - 7

    tok = MockTokenizer(
        vocab_size=vocab_size,
        mask_id=mask_id,
        eos_id=eos_id,
        eot_id=eot_id,
        im_end_id=im_end_id,
        hash4_id=hash4_id,
        newline_id=newline_id,
    )
    mock_model = MockDiffusionModel(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        eos_token_id=eos_id,
        seed=seed,
    ).to(device)

    return ModelBackend(
        model=mock_model,
        tokenizer=tok,
        model_family=family,
        device=device,
        strict_no_cache=strict_no_cache,
        mask_id=mask_id,
        eos_id=eos_id,
        eot_id=eot_id,
        hash4_id=hash4_id,
        newline_id=newline_id,
        model_path=f"mock://{family}",
    )
