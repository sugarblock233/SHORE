"""Offline JSONL benchmark loader and Instruct / Base / Chinese prompt builders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from ..backend import DREAM_MASK_ID, LLADA_MASK_ID

DATA_DIR: Path = Path(__file__).resolve().parent.parent.parent / "data"

DEFAULT_CANVAS_LEN: Dict[str, int] = {
    "gsm8k": 256,
    "math500": 512,
    "humaneval": 512,
    "mbpp": 512,
    "mgsm_zh": 256,
    "cmath": 256,
}

BENCHMARK_FILES: Dict[Tuple[str, str], str] = {
    ("gsm8k", "test"): "gsm8k_test_1319.jsonl",
    ("gsm8k", "dev"): "gsm8k_dev_32.jsonl",
    ("math500", "test"): "math500_test_500.jsonl",
    ("humaneval", "test"): "humaneval_test_164.jsonl",
    ("humaneval", "plus"): "humaneval_plus_test_164.jsonl",
    ("mbpp", "sanitized"): "mbpp_sanitized.jsonl",
    ("mbpp", "plus"): "mbpp_plus_378.jsonl",
    ("mgsm_zh", "test"): "chinese_heldout/mgsm_zh_test_250.jsonl",
    ("cmath", "test"): "chinese_heldout/cmath_test_300.jsonl",
}

STOP_MARKERS: Tuple[str, ...] = (
    "<|eot_id|>",
    "<|endoftext|>",
    "<|im_end|>",
    "<|end_of_text|>",
    "</s>",
    "<｜end▁of▁sentence｜>",
)

_MATH500_4SHOT_DEMOS: Tuple[Tuple[str, str], ...] = (
    (
        "Solve for $x$: $3x + 7 = 22$.",
        "Subtracting $7$ from both sides gives $3x = 15$, so $x = \\boxed{5}$.",
    ),
    (
        "Compute $2^5 + 3^3$.",
        "We have $2^5 = 32$ and $3^3 = 27$, so $32 + 27 = \\boxed{59}$.",
    ),
    (
        "If $f(x) = 2x^2 - 3x + 1$, what is $f(4)$?",
        "Substituting $x = 4$ gives $2(16) - 3(4) + 1 = 32 - 12 + 1 = \\boxed{21}$.",
    ),
    (
        "Simplify $\\frac{18}{24} + \\frac{1}{4}$.",
        "Since $\\frac{18}{24} = \\frac{3}{4}$, the sum is $\\frac{3}{4} + \\frac{1}{4} = \\boxed{1}$.",
    ),
)

_MBPP_3SHOT_DEMOS: Tuple[Tuple[str, str, str], ...] = (
    (
        "Write a python function `sum_list` to find the sum of all numbers in a list.",
        "assert sum_list([1, 2, 3]) == 6\nassert sum_list([-1, 5]) == 4\nassert sum_list([]) == 0",
        "def sum_list(nums):\n    return sum(nums)",
    ),
    (
        "Write a python function `count_vowels` to count the number of vowels in a string.",
        "assert count_vowels('hello') == 2\nassert count_vowels('AEIOU') == 5\nassert count_vowels('xyz') == 0",
        "def count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')",
    ),
    (
        "Write a python function `factorial` to compute the factorial of a non-negative integer n.",
        "assert factorial(0) == 1\nassert factorial(4) == 24\nassert factorial(5) == 120",
        "def factorial(n):\n    res = 1\n    for k in range(2, n + 1):\n        res *= k\n    return res",
    ),
)

_GSM8K_4SHOT_CACHE: Dict[str, List[Tuple[str, str]]] = {}


class PromptSpec(dict):
    """Dict-and-attribute compatible prompt specification."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"PromptSpec has no attribute {name!r}") from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def normalize_task_and_split(task: str, split: str = "test") -> Tuple[str, str]:
    t = task.strip().lower().replace("-", "_")
    s = (split or "test").strip().lower().replace("-", "_")
    if t in ("math_500", "math"):
        t = "math500"
    elif t == "humaneval_plus":
        t = "humaneval"
        if s == "test":
            s = "plus"
    elif t == "mbpp_sanitized":
        t = "mbpp"
        if s == "test":
            s = "sanitized"
    elif t == "mbpp_plus":
        t = "mbpp"
        if s == "test":
            s = "plus"
    if t == "mbpp" and s == "test":
        s = "sanitized"
    return t, s


def get_default_canvas_len(task: str, split: str = "test") -> int:
    t, _ = normalize_task_and_split(task, split)
    if t not in DEFAULT_CANVAS_LEN:
        raise ValueError(f"Unknown task={task!r}; supported: {sorted(DEFAULT_CANVAS_LEN.keys())}")
    return DEFAULT_CANVAS_LEN[t]


def resolve_benchmark_path(
    task: str,
    split: str = "test",
    data_dir: Optional[Union[str, Path]] = None,
) -> Path:
    t, s = normalize_task_and_split(task, split)
    key = (t, s)
    if key not in BENCHMARK_FILES:
        valid = sorted(f"{tk}:{sp}" for tk, sp in BENCHMARK_FILES)
        raise ValueError(f"Unsupported (task={task!r}, split={split!r}). Valid pairs: {valid}")
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    path = root / BENCHMARK_FILES[key]
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark file not found: {path}")
    return path


def load_subset_indices(
    subset: Union[str, Path],
    *,
    data_dir: Optional[Union[str, Path]] = None,
) -> List[int]:
    """Read a fixed subset (list of 0-based row indices) by name or by JSON path."""
    path = Path(subset)
    if not path.is_file():
        root = Path(data_dir) if data_dir is not None else DATA_DIR
        path = root / "subsets" / f"{subset}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Subset not found: {subset}")
    indices = [int(i) for i in json.loads(path.read_text(encoding="utf-8"))]
    if len(set(indices)) != len(indices):
        raise ValueError(f"Duplicate indices in subset {path}")
    return indices


def load_benchmark(
    task: str,
    split: str = "test",
    *,
    data_dir: Optional[Union[str, Path]] = None,
    limit: Optional[int] = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    subset: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Load materialized JSONL benchmark items with deterministic optional `limit` and sharding.

    `subset` keeps only the listed 0-based row indices, in file order, before limiting or
    sharding. Pass a name from `data/subsets/` (e.g. `math500_compl_400`) or a JSON file path.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if not (0 <= shard_idx < num_shards):
        raise ValueError(f"shard_idx={shard_idx} out of range for num_shards={num_shards}")

    t, s = normalize_task_and_split(task, split)
    path = resolve_benchmark_path(t, s, data_dir=data_dir)
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            item = dict(json.loads(line))
            item.setdefault("benchmark_index", idx)
            item["task"] = t
            item["split"] = s
            if "question_id" not in item:
                item["question_id"] = str(item.get("task_id", item.get("unique_id", f"{t}-{s}-{idx}")))
            rows.append(item)

    if t in ("mbpp", "humaneval") and s == "plus":
        # Preserve the original prompt, tests, and row order before limiting or sharding.
        base = load_benchmark(t, "sanitized" if t == "mbpp" else "test", data_dir=data_dir)
        extended = {row["question_id"]: row for row in rows}
        if len(extended) != len(rows):
            raise ValueError(f"Duplicate question ID in {path}")
        checks = ("prompt", "entry_point", "test_list" if t == "mbpp" else "test")
        rows = []
        for item in base:
            qid = item["question_id"]
            extra = extended.get(qid)
            if extra is None:
                continue
            if any(item[k] != extra[k] for k in checks) or not extra.get("test_plus"):
                raise ValueError(f"Invalid EvalPlus match for {qid}")
            rows.append(dict(item, split="plus", test_plus=extra["test_plus"]))
        if not rows:
            raise ValueError(f"No matching EvalPlus tasks in {path}")

    if subset is not None:
        if t in ("mbpp", "humaneval") and s == "plus":
            raise ValueError("subset is not supported for EvalPlus splits")
        keep = set(load_subset_indices(subset, data_dir=data_dir))
        missing = keep - {int(r["benchmark_index"]) for r in rows}
        if missing:
            raise ValueError(f"subset has {len(missing)} indices outside {path.name}")
        rows = [r for r in rows if int(r["benchmark_index"]) in keep]

    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        rows = rows[:limit]
    if num_shards > 1:
        rows = rows[shard_idx::num_shards]
    return rows


def _encode_no_special(tokenizer: Any, text: str) -> List[int]:
    if not text:
        return []
    if hasattr(tokenizer, "encode"):
        try:
            return list(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            return list(tokenizer.encode(text))
    out = tokenizer(text, add_special_tokens=False)
    ids = out["input_ids"] if isinstance(out, dict) else out.input_ids
    if ids and isinstance(ids[0], list):
        return list(ids[0])
    return list(ids)


def _apply_user_chat_template(tokenizer: Any, user_content: str) -> str:
    messages = [{"role": "user", "content": user_content}]
    if hasattr(tokenizer, "apply_chat_template"):
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        if isinstance(rendered, str):
            return rendered
    return f"<|user|>\n{user_content}\n<|assistant|>\n"


def _resolve_mask_id(tokenizer: Any, model_family: str, mask_id: Optional[int]) -> int:
    if mask_id is not None:
        return int(mask_id)
    tok_mask = getattr(tokenizer, "mask_token_id", None)
    if isinstance(tok_mask, int) and tok_mask >= 0:
        return int(tok_mask)
    return DREAM_MASK_ID if model_family.strip().lower() == "dream" else LLADA_MASK_ID


def _tokenize_prompt_preserving_span(
    tokenizer: Any,
    full_prompt_str: str,
    content_substr: str,
    *,
    prefer_last: bool = False,
) -> List[int]:
    """Tokenize `full_prompt_str` matching the exact canonical segmented BPE boundaries."""
    if content_substr and content_substr in full_prompt_str:
        idx = full_prompt_str.rfind(content_substr) if prefer_last else full_prompt_str.find(content_substr)
        prefix_s = full_prompt_str[:idx]
        suffix_s = full_prompt_str[idx + len(content_substr) :]
        ids_pre = _encode_no_special(tokenizer, prefix_s)
        ids_q = _encode_no_special(tokenizer, content_substr)
        ids_suf = _encode_no_special(tokenizer, suffix_s)
        if ids_q:
            return ids_pre + ids_q + ids_suf
    return _encode_no_special(tokenizer, full_prompt_str)


def build_prompt(
    task: str,
    item: Dict[str, Any],
    tokenizer: Any,
    model_family: str = "llada",
    *,
    mask_id: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> PromptSpec:
    """Build 0-shot Instruct prompt token IDs for English and Chinese benchmarks."""
    family = model_family.strip().lower()
    if family not in ("llada", "dream"):
        raise ValueError(f"Unsupported model_family={model_family!r}; expected 'llada' or 'dream'.")

    t, s = normalize_task_and_split(task, str(item.get("split", "test")))
    resolved_mask_id = _resolve_mask_id(tokenizer, family, mask_id)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    entry_point: Optional[str] = item.get("entry_point")

    if t == "gsm8k":
        q_text = str(item["question"]).strip()
        if family == "dream":
            user_content = f"Question: {q_text}\nAnswer: Let's think step by step."
        else:
            user_content = (
                f"{q_text}\n"
                "Solve step by step. End with a line containing #### followed by the numerical answer."
            )
        prompt_text = _apply_user_chat_template(tokenizer, user_content)
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, q_text, prefer_last=False)

    elif t == "math500":
        problem_text = str(item.get("problem", item.get("question", ""))).strip()
        if family == "dream":
            user_content = (
                f"Question: {problem_text}\n"
                "Solve the problem step by step and put your final answer inside \\boxed{}."
            )
        else:
            user_content = (
                f"{problem_text}\n"
                "Solve the problem step by step and put your final answer inside \\boxed{}."
            )
        prompt_text = _apply_user_chat_template(tokenizer, user_content)
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, problem_text, prefer_last=False)

    elif t == "humaneval":
        raw_prompt = str(item["prompt"])
        entry_point = str(item["entry_point"])
        user_content = (
            "Complete the following Python function. Do NOT repeat the docstring or add explanations; "
            "return only the concise Python function implementation inside a ```python code block:\n"
            + raw_prompt
        )
        prompt_text = _apply_user_chat_template(tokenizer, user_content)
        doc_matches = list(re.finditer(r'("""|\'\'\')(.*?)\1', raw_prompt, flags=re.DOTALL))
        doc_body = doc_matches[-1].group(2) if doc_matches else raw_prompt
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, doc_body, prefer_last=True)

    elif t == "mbpp":
        problem_desc = str(item.get("text", item.get("prompt", ""))).strip()
        entry_point = str(item["entry_point"])
        tests_block = "\n".join(list(item.get("test_list", []))[:3])
        task_body = f"Problem:\n{problem_desc}\n\nTest Cases:\n{tests_block}"
        user_content = (
            f"Write a Python function `{entry_point}` to solve the following problem and pass all test cases. "
            "Do NOT add explanations; return only the concise Python implementation inside a ```python code block.\n\n"
            f"{task_body}"
        )
        prompt_text = _apply_user_chat_template(tokenizer, user_content)
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, task_body, prefer_last=True)

    elif t in ("mgsm_zh", "cmath"):
        q_text = str(item["question"]).strip()
        user_content = f"问题：{q_text}\n请逐步推理，并将最终数字答案写在 \\boxed{{}} 中。"
        prompt_text = _apply_user_chat_template(tokenizer, user_content)
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, q_text, prefer_last=False)

    else:
        raise ValueError(f"Unsupported task={task!r}")

    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    return PromptSpec(
        task=t,
        split=s,
        model_family=family,
        mask_id=resolved_mask_id,
        prompt_ids=prompt_ids,
        prompt_tensor=prompt_tensor,
        prompt_text=prompt_text,
        prompt_style="instruct_0shot",
        num_shots=0,
        entry_point=entry_point,
    )


def _load_gsm8k_4shot_demos(data_dir: Optional[Union[str, Path]] = None) -> List[Tuple[str, str]]:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    cache_key = str(root.resolve())
    if cache_key in _GSM8K_4SHOT_CACHE:
        return _GSM8K_4SHOT_CACHE[cache_key]
    dev_path = root / "gsm8k_dev_32.jsonl"
    demos: List[Tuple[str, str]] = []
    with dev_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            q = str(row["question"]).strip()
            sol = re.sub(r"<<[^>\n]+>>", "", str(row["gold_solution"])).strip()
            demos.append((q, sol))
            if len(demos) >= 4:
                break
    _GSM8K_4SHOT_CACHE[cache_key] = demos
    return demos


def build_base_fewshot_prompt(
    task: str,
    item: Dict[str, Any],
    tokenizer: Any,
    model_family: str = "llada",
    *,
    mask_id: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    data_dir: Optional[Union[str, Path]] = None,
) -> PromptSpec:
    """Build standard few-shot / code-completion prompt for unaligned Base checkpoints (Section 5.2 & Appendix E.3)."""
    family = model_family.strip().lower()
    if family not in ("llada", "dream"):
        raise ValueError(f"Unsupported model_family={model_family!r}")
    t, s = normalize_task_and_split(task, str(item.get("split", "test")))
    if t not in ("gsm8k", "math500", "humaneval", "mbpp"):
        raise ValueError(f"Base few-shot prompt unsupported for task={t!r}")

    resolved_mask_id = _resolve_mask_id(tokenizer, family, mask_id)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    entry_point: Optional[str] = item.get("entry_point")
    num_shots = 0

    if t == "gsm8k":
        q_text = str(item["question"]).strip()
        num_shots = 4
        demos_str = "\n\n".join(
            f"Question: {dq}\nAnswer: {ds}" for dq, ds in _load_gsm8k_4shot_demos(data_dir=data_dir)
        )
        prompt_text = f"{demos_str}\n\nQuestion: {q_text}\nAnswer:"
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, q_text, prefer_last=True)
    elif t == "math500":
        problem_text = str(item.get("problem", item.get("question", ""))).strip()
        num_shots = 4
        demos_str = "\n\n".join(f"Problem: {dp}\nSolution: {ds}" for dp, ds in _MATH500_4SHOT_DEMOS)
        prompt_text = f"{demos_str}\n\nProblem: {problem_text}\nSolution:"
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, problem_text, prefer_last=True)
    elif t == "humaneval":
        raw_prompt = str(item["prompt"])
        prompt_text = raw_prompt
        doc_matches = list(re.finditer(r'("""|\'\'\')(.*?)\1', raw_prompt, flags=re.DOTALL))
        doc_body = doc_matches[-1].group(2) if doc_matches else raw_prompt
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, doc_body, prefer_last=True)
    else:  # mbpp
        problem_desc = str(item.get("text", item.get("prompt", ""))).strip()
        tests_block = "\n".join(list(item.get("test_list", []))[:3])
        num_shots = 3
        demos_str = "\n\n".join(
            f"You are an expert Python programmer, and here is your task: {desc}\n"
            f"Your code should pass these tests:\n{dtests}\n[BEGIN]\n{dcode}\n[DONE]"
            for desc, dtests, dcode in _MBPP_3SHOT_DEMOS
        )
        task_body = f"{problem_desc}\nYour code should pass these tests:\n{tests_block}"
        prompt_text = (
            f"{demos_str}\n\n"
            f"You are an expert Python programmer, and here is your task: {task_body}\n[BEGIN]\n"
        )
        prompt_ids = _tokenize_prompt_preserving_span(tokenizer, prompt_text, task_body, prefer_last=True)

    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    return PromptSpec(
        task=t,
        split=s,
        model_family=family,
        mask_id=resolved_mask_id,
        prompt_ids=prompt_ids,
        prompt_tensor=prompt_tensor,
        prompt_text=prompt_text,
        prompt_style="base_fewshot",
        num_shots=num_shots,
        entry_point=entry_point,
    )


def truncate_base_fewshot(task: str, text: str, item: Dict[str, Any]) -> str:
    """Symmetric few-shot rollover truncation applied uniformly across Base evaluation."""
    out = text or ""
    for tok in STOP_MARKERS:
        if tok in out:
            out = out.split(tok, 1)[0]
    if not out:
        return ""
    t, _ = normalize_task_and_split(task, str(item.get("split", "test")))
    if t == "gsm8k":
        out = re.split(r"\n+\s*(?:Question|Q)\s*:", out, maxsplit=1)[0]
    elif t == "math500":
        out = re.split(r"\n+\s*(?:Problem|Question)\s*:", out, maxsplit=1)[0]
    elif t == "mbpp":
        out = re.split(r"\[DONE\]|\n+\s*(?:You are an expert|Task\s*:)", out, maxsplit=1)[0]
    elif t == "humaneval":
        entry = str(item.get("entry_point", ""))
        redefined = bool(entry and re.search(rf"^\s*def\s+{re.escape(entry)}\b", out, flags=re.MULTILINE))
        if not redefined:
            out = re.split(r"\n(?=def |class |if __name__|print\(|assert |```)", out, maxsplit=1)[0]
    return out
