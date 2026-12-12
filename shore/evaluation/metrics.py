"""Benchmark evaluators for GSM8K, MATH-500, MGSM-zh, CMATH, HumanEval(+), and MBPP(+).

Security & Integrity:
  - Never calls Python `eval()` on generated text (`math500` uses a strict `ast.parse` node
    whitelist converted into SymPy expressions).
  - Code scoring uses resource-limited children. Run it in a disposable environment.
"""

from __future__ import annotations

import ast
import fractions
import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from .datasets import STOP_MARKERS, normalize_task_and_split, truncate_base_fewshot
from .runner import run_script_sandboxed as _run_python_script_isolated

GSM_NUMBER_RE = re.compile(r"[$]?\s*-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")

_LATEX_FRAC_RE = re.compile(r"\\d?frac\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}\s*\{\s*([+-]?\d+(?:\.\d+)?)\s*\}")
_MIXED_FRAC_RE = re.compile(r"([+-]?\d+)\s*\\d?frac\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}")
_NUM_TOKEN_RE = re.compile(
    r"[+-]?(?:\d+(?:,\d{3})+|\d+)(?:\.\d+)?(?:/[+-]?\d+(?:\.\d+)?)?%?|[+-]?\.\d+%?"
)
_ZH_CUE_RE = re.compile(
    r"(?:最终答案|最后答案|答案|结果|所以一共|一共|共计|因此|所以|故|答)\s*(?:是|为|等于|：|:|=)?\s*"
    r"([^\n。；;！!？?]{1,48})"
)
_UNIT_STRIP_RE = re.compile(
    r"(?:\\text\{[^}]*\}|\\mathrm\{[^}]*\}|[＄$￥¥元角分个只颗人名位天日年岁米厘米千米公里克千克吨斤两小时分钟秒页本辆朵棵盒包杯张块件次倍度])+"
)


def _strip_after_first_stop(text: str) -> str:
    if not text:
        return ""
    out = text
    for tok in STOP_MARKERS:
        if tok in out:
            out = out.split(tok, 1)[0]
    return out


# ==============================================================================
# 1. GSM8K & MATH-500 Evaluators
# ==============================================================================


def extract_boxed_answers(text: str) -> List[str]:
    """Extract balanced `\\boxed{...}` / `\\fbox{...}` contents in order."""
    if not text:
        return []
    results: List[str] = []
    for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        start = match.end()
        depth = 1
        for pos in range(start, len(text)):
            if text[pos] == "{" and (pos == 0 or text[pos - 1] != "\\"):
                depth += 1
            elif text[pos] == "}" and (pos == 0 or text[pos - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    results.append(text[start:pos].strip())
                    break
    if not results:
        for match in re.finditer(r"\\boxed\s+([^\s$.,;]+)", text):
            results.append(match.group(1).strip())
    return results


def extract_gsm8k_answer(text: str) -> Optional[str]:
    cleaned = _strip_after_first_stop(text or "")
    if not cleaned:
        return None

    if "####" in cleaned:
        after = cleaned.rsplit("####", 1)[-1]
        m = GSM_NUMBER_RE.search(after)
        if m:
            return m.group(0).replace("$", "").replace(",", "").strip()

    boxed = extract_boxed_answers(cleaned)
    if boxed:
        cand = boxed[-1].replace("$", "").replace(",", "").replace("\\!", "").strip()
        m = GSM_NUMBER_RE.fullmatch(cand) or GSM_NUMBER_RE.search(cand)
        if m:
            return m.group(0).replace("$", "").replace(",", "").strip()

    ans_matches = list(
        re.finditer(
            r"(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*:?|:|=)\s*([$]?\s*-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?)",
            cleaned,
            flags=re.IGNORECASE,
        )
    )
    if ans_matches:
        return ans_matches[-1].group(1).replace("$", "").replace(",", "").strip()

    nums = GSM_NUMBER_RE.findall(cleaned)
    if nums:
        return nums[-1].replace("$", "").replace(",", "").strip()
    return None


def _parse_decimal_or_fraction(val_str: str) -> Optional[fractions.Fraction]:
    s = val_str.strip().replace("$", "").replace(",", "").rstrip(".")
    if not s:
        return None
    try:
        if "/" in s:
            num_s, den_s = s.split("/", 1)
            return fractions.Fraction(int(num_s.strip()), int(den_s.strip()))
        return fractions.Fraction(Decimal(s))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def check_gsm8k_equal(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    gold_extracted = extract_gsm8k_answer(gold) if "####" in gold else gold
    gold_clean = (gold_extracted or gold).replace("$", "").replace(",", "").strip()
    p_frac = _parse_decimal_or_fraction(pred)
    g_frac = _parse_decimal_or_fraction(gold_clean)
    if p_frac is not None and g_frac is not None:
        return p_frac == g_frac
    return pred.strip() == gold_clean.strip()


def extract_math_answer(text: str) -> Optional[str]:
    cleaned = _strip_after_first_stop(text or "")
    if not cleaned:
        return None
    boxed = extract_boxed_answers(cleaned)
    if boxed:
        return boxed[-1]
    tag_matches = list(re.finditer(r"<answer>(.*?)</answer>", cleaned, flags=re.DOTALL | re.IGNORECASE))
    if tag_matches:
        inner = tag_matches[-1].group(1).strip()
        inner_boxed = extract_boxed_answers(inner)
        if inner_boxed:
            return inner_boxed[-1]
        if inner:
            return inner
    if "####" in cleaned:
        tail = cleaned.rsplit("####", 1)[1].strip().lstrip(": ")
        if tail:
            return tail.splitlines()[0].strip()
    matches = list(
        re.finditer(
            r"(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*:?|:|=)\s*([^\n]+)",
            cleaned,
            flags=re.IGNORECASE,
        )
    )
    if matches:
        cand = matches[-1].group(1).strip()
        cand = re.sub(r"\s*I hope it is correct\.?\s*$", "", cand, flags=re.IGNORECASE).strip()
        cand = cand.strip("$").rstrip(".")
        if cand:
            return cand
    numbers = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/[-+]?\d+)?", cleaned)
    return numbers[-1] if numbers else None


def _fix_unbraced_fracs(string: str) -> str:
    if "\\frac" not in string:
        return string
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if not substr:
            continue
        if substr[0] == "{":
            new_str += substr
        elif len(substr) >= 2:
            a, b, rest = substr[0], substr[1], substr[2:]
            if b != "{":
                new_str += "{" + a + "}{" + b + "}" + rest
            else:
                new_str += "{" + a + "}" + b + rest
        else:
            new_str += substr
    return new_str


def normalize_math(value: Any) -> str:
    s = str(value).strip().strip("`")
    s = s.replace("−", "-").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"\\(?:text|mathrm|mbox|textbf|textit)\s*\{([^{}]*)\}", lambda m: m.group(1).strip(), s)
    s = re.sub(r"\\overline\s*\{([^{}]*)\}", r"\1", s)
    for token in ("\\(", "\\)", "\\[", "\\]", "$", "\\!", "\\,", "\\;", "\\:", "\\ ", "{,}"):
        s = s.replace(token, "")
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "", s)
    s = s.replace("\\circ", "").replace("\\$", "")
    s = s.replace("\\{", "{").replace("\\}", "}")
    s = _fix_unbraced_fracs(s)
    s = re.sub(r"\s+", "", s).rstrip(".")
    s = re.sub(r"\\begin\{[pbvBV]?matrix\}(.*?)\\end\{[pbvBV]?matrix\}", r"[\1]", s)
    if s.count("=") == 1 and re.match(r"^[A-Za-z](?:_[0-9A-Za-z]+)?=", s):
        s = s.split("=", 1)[1]
    if s.startswith(".") and len(s) > 1 and s[1].isdigit():
        s = "0" + s
    return s


def _split_math_list(value: str) -> List[str]:
    if len(value) >= 2 and value[0] in "([{" and value[-1] in ")]}":
        value = value[1:-1]
    parts: List[str] = []
    start = 0
    depth = 0
    for idx, ch in enumerate(value):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(value[start:idx])
            start = idx + 1
    parts.append(value[start:])
    return parts


def _math_ast_to_sympy(value: str) -> Any:
    import sympy as sp

    if len(value) > 500:
        raise ValueError("expression too long")
    base_match = re.fullmatch(r"([0-9A-Fa-f]+)_\{?(\d+)\}?", value)
    if base_match:
        return sp.Integer(int(base_match.group(1), int(base_match.group(2))))

    expr = (
        value.replace("\\pi", "pi")
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("\\pm", "+")
    )
    for _ in range(10):
        prev = expr
        expr = re.sub(r"\\sqrt\[([^{}\[\]]+)\]\{([^{}]*)\}", r"((\2)**(1/(\1)))", expr)
        if expr == prev:
            break
    for _ in range(20):
        prev = expr
        expr = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", expr)
        expr = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", expr)
        expr = re.sub(r"\\sqrt([0-9A-Za-z])", r"sqrt(\1)", expr)
        if expr == prev:
            break

    expr = expr.replace("{", "(").replace("}", ")").replace("^", "**")
    if re.search(r"[^0-9A-Za-z.+*/()\-]", expr):
        raise ValueError("unsupported math syntax")
    tokens = re.findall(r"\d+(?:\.\d*)?|\.\d+|sqrt|sin|cos|tan|log|ln|pi|[A-Za-z]|\*\*|[()+*/\-]", expr)
    if "".join(tokens) != expr:
        raise ValueError("unsupported token")

    fn_names = {"sqrt", "sin", "cos", "tan", "log", "ln"}
    explicit: List[str] = []
    for idx, tok in enumerate(tokens):
        if idx > 0:
            prev_tok = tokens[idx - 1]
            prev_atom = prev_tok == ")" or prev_tok[0].isalnum() or prev_tok[0] == "."
            next_atom = tok == "(" or tok[0].isalnum() or tok[0] == "."
            if prev_atom and next_atom and not (prev_tok in fn_names and tok == "("):
                explicit.append("*")
        explicit.append(tok)

    tree = ast.parse("".join(explicit), mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise ValueError("expression too complex")

    def visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return sp.pi
            if node.id == "e":
                return sp.E
            if node.id == "i":
                return sp.I
            if len(node.id) == 1:
                return sp.Symbol(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = visit(node.operand)
            return -val if isinstance(node.op, ast.USub) else val
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.Pow) and right.is_number and abs(float(right)) <= 200:
                return left**right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if len(node.args) == 1 and not node.keywords:
                arg_val = visit(node.args[0])
                fn = node.func.id
                if fn == "sqrt":
                    return sp.sqrt(arg_val)
                if fn == "sin":
                    return sp.sin(arg_val)
                if fn == "cos":
                    return sp.cos(arg_val)
                if fn == "tan":
                    return sp.tan(arg_val)
                if fn in ("log", "ln"):
                    return sp.log(arg_val)
        raise ValueError("unsupported AST node")

    return visit(tree)


def check_math_equal(prediction: Optional[str], gold: str) -> bool:
    if prediction is None:
        return False
    pred = normalize_math(prediction)
    target = normalize_math(gold)
    if not pred or not target:
        return False
    if pred == target:
        return True

    if not (target.startswith(("(", "[")) and target.endswith((")", "]"))):
        if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", pred):
            pred = pred.replace(",", "")
    if not (pred.startswith(("(", "[")) and pred.endswith((")", "]"))):
        if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", target):
            target = target.replace(",", "")
    if pred == target:
        return True

    pp = _split_math_list(pred)
    gg = _split_math_list(target)
    if len(pp) > 1 or len(gg) > 1:
        if len(pp) != len(gg):
            return False
        if target.startswith(("(", "[")):
            if target[0] in "([" and pred[0] in "([" and target[-1] in ")]" and pred[-1] in ")]":
                if (target[0] != target[-1] or pred[0] != pred[-1]) and (
                    pred[0] != target[0] or pred[-1] != target[-1]
                ):
                    return False
            return all(check_math_equal(a, b) for a, b in zip(pp, gg))
        remaining = list(gg)
        for item in pp:
            match_idx = next((j for j, cand in enumerate(remaining) if check_math_equal(item, cand)), None)
            if match_idx is None:
                return False
            remaining.pop(match_idx)
        return True

    try:
        import sympy as sp

        p_expr = _math_ast_to_sympy(pred)
        g_expr = _math_ast_to_sympy(target)
        if sp.simplify(p_expr - g_expr) == 0:
            return True
        if not p_expr.free_symbols and not g_expr.free_symbols:
            p_val = complex(p_expr.evalf())
            g_val = complex(g_expr.evalf())
            return (
                math.isfinite(abs(p_val))
                and math.isfinite(abs(g_val))
                and abs(p_val - g_val) <= 1e-5 * max(1.0, abs(g_val))
            )
    except Exception:
        pass
    return False


# ==============================================================================
# 2. Chinese Math Evaluators (`mgsm_zh` & `cmath`)
# ==============================================================================


def _normalize_zh_math_candidate(raw: str) -> Optional[str]:
    if not raw:
        return None
    s = raw.strip()
    s = s.replace("，", ",").replace("：", ":").replace("／", "/").replace("－", "-").replace("−", "-")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\ ", "").replace("$", "")

    def _repl_mixed(m: re.Match[str]) -> str:
        whole, num, den = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if den == 0:
            return m.group(0)
        sign = -1 if whole < 0 else 1
        return f"{sign * (abs(whole) * den + num)}/{den}"

    s = _MIXED_FRAC_RE.sub(_repl_mixed, s)
    s = _LATEX_FRAC_RE.sub(r"\1/\2", s)
    s = _UNIT_STRIP_RE.sub(" ", s).strip()
    if "=" in s:
        s = s.rsplit("=", 1)[-1].strip()
    matches = _NUM_TOKEN_RE.findall(s)
    if not matches:
        return None
    tok = matches[-1].replace(",", "").strip()
    return tok if tok else None


def extract_chinese_math_answer(text: str) -> Optional[str]:
    cleaned = _strip_after_first_stop(text or "")
    if not cleaned:
        return None

    boxed = extract_boxed_answers(cleaned)
    if boxed:
        for cand in reversed(boxed):
            norm = _normalize_zh_math_candidate(cand)
            if norm is not None:
                return norm

    if "####" in cleaned:
        after = cleaned.rsplit("####", 1)[-1]
        norm = _normalize_zh_math_candidate(after.splitlines()[0] if after.splitlines() else after)
        if norm is not None:
            return norm

    for cm in reversed(list(_ZH_CUE_RE.finditer(cleaned))):
        norm = _normalize_zh_math_candidate(cm.group(1))
        if norm is not None:
            return norm

    s_lat = _MIXED_FRAC_RE.sub(
        lambda m: f"{(-1 if int(m.group(1)) < 0 else 1) * (abs(int(m.group(1))) * int(m.group(3)) + int(m.group(2)))}/{m.group(3)}"
        if int(m.group(3)) != 0
        else m.group(0),
        cleaned,
    )
    s_lat = _LATEX_FRAC_RE.sub(r"\1/\2", s_lat)
    s_lat = s_lat.replace("，", ",").replace("−", "-")
    all_nums = _NUM_TOKEN_RE.findall(s_lat)
    if all_nums:
        return all_nums[-1].replace(",", "").strip()
    return None


def _to_exact_fraction(val_str: Optional[str]) -> Tuple[Optional[fractions.Fraction], bool]:
    if val_str is None:
        return None, False
    s = val_str.strip().replace(",", "")
    has_pct = s.endswith("%")
    if has_pct:
        s = s[:-1].strip()
    if not s:
        return None, has_pct
    try:
        if "/" in s:
            num_s, den_s = s.split("/", 1)
            den_d = Decimal(den_s)
            if den_d == 0:
                return None, has_pct
            return fractions.Fraction(Decimal(num_s)) / fractions.Fraction(den_d), has_pct
        return fractions.Fraction(Decimal(s)), has_pct
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None, has_pct


def chinese_math_answers_match(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    f_pred, pct_pred = _to_exact_fraction(pred)
    f_gold, pct_gold = _to_exact_fraction(str(gold))
    if f_pred is None or f_gold is None:
        return pred.strip() == str(gold).strip()
    if pct_gold and not pct_pred:
        if f_pred == f_gold or f_pred * 100 == f_gold:
            return True
    elif pct_pred and not pct_gold:
        if f_pred == f_gold or f_pred == f_gold * 100:
            return True
    if f_pred == f_gold:
        return True
    return math.isclose(float(f_pred), float(f_gold), rel_tol=1e-6, abs_tol=1e-6)


# ==============================================================================
# 3. Code Generation Evaluators (`humaneval` & `mbpp`, Base & EvalPlus)
# ==============================================================================




def extract_humaneval_code(prompt: str, text: str, entry_point: str) -> str:
    cleaned = _strip_after_first_stop(text or "")

    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        body = fenced[0]
        for blk in fenced:
            if f"def {entry_point}" in blk or "return " in blk:
                body = blk
                break
    else:
        body = cleaned
        if "```" in body:
            parts = body.split("```")
            if len(parts) >= 2:
                cand = re.sub(r"^python\s*\n", "", parts[1], flags=re.IGNORECASE)
                if cand.strip():
                    body = cand

    lines = body.splitlines()
    cleaned_lines: List[str] = []
    started_code = False
    for line in lines:
        stripped = line.strip()
        if not started_code:
            if not stripped:
                continue
            if stripped.startswith(("Here ", "The ", "Below ", "Sure", "To ", "Explanation", "Note:")):
                continue
            started_code = True
        if started_code and (
            line == line.lstrip()
            and stripped.startswith(("if __name__", "# Test", "# Example", "print(", "assert ", "Explanation:", "### "))
        ):
            break
        cleaned_lines.append(line)
    body = "\n".join(cleaned_lines).rstrip() + "\n"

    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", body, flags=re.MULTILINE):
        prefix_idx = prompt.find(f"def {entry_point}")
        prefix = prompt[:prefix_idx] if prefix_idx > 0 else ""
        m_def = re.search(rf"^(\s*)def\s+{re.escape(entry_point)}\b", body, flags=re.MULTILINE)
        if m_def and len(m_def.group(1)) > 0:
            pad = len(m_def.group(1))
            body = "\n".join(l[pad:] if l.startswith(" " * pad) else l for l in body.splitlines()) + "\n"
        return prefix + body

    non_empty = [l for l in body.splitlines() if l.strip()]
    if non_empty:
        first_line = non_empty[0]
        lead = len(first_line) - len(first_line.lstrip(" "))
        if lead == 0:
            body = "\n".join(("    " + l if l.strip() else "") for l in body.splitlines()) + "\n"
    return prompt + body


def extract_mbpp_code(text: str, entry_point: str) -> str:
    cleaned = _strip_after_first_stop(text or "")

    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        body = fenced[0]
        for blk in fenced:
            if re.search(rf"\b(?:def|class)\s+{re.escape(entry_point)}\b", blk):
                body = blk
                break
    elif "```" in cleaned:
        parts = cleaned.split("```")
        body = cleaned
        for part in parts[1:]:
            cand = re.sub(r"^python\s*\n", "", part, flags=re.IGNORECASE)
            if re.search(rf"\b(?:def|class)\s+{re.escape(entry_point)}\b", cand) or cand.strip():
                body = cand
                break
    else:
        body = cleaned

    code_start_prefixes = ("import ", "from ", "def ", "class ", "@", "async def ")
    lines = body.splitlines()
    kept: List[str] = []
    started = False
    seen_entry = False
    for line in lines:
        stripped = line.strip()
        if not started:
            if not stripped:
                continue
            if stripped.startswith(code_start_prefixes) or re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*=", stripped):
                started = True
            else:
                continue
        if re.match(rf"^\s*(?:def|class)\s+{re.escape(entry_point)}\b", line):
            seen_entry = True
        if seen_entry and line == line.lstrip() and stripped:
            if stripped.startswith(("assert ", "print(", "if __name__", "# Test", ">>>", "Explanation:", "### ", "Test ")):
                break
            if not stripped.startswith(code_start_prefixes + ("#",)) and not re.match(
                r"^[A-Za-z_][A-Za-z0-9_]*\s*=", stripped
            ):
                break
        kept.append(line)

    if not kept:
        return body.strip() + "\n"
    return "\n".join(kept).rstrip() + "\n"


def evaluate_humaneval(item: Dict[str, Any], text: str, *, timeout: float = 10.0) -> Dict[str, Any]:
    full_code = extract_humaneval_code(str(item["prompt"]), text, str(item["entry_point"]))
    try:
        ast.parse(full_code)
    except Exception:
        return {
            "correct": False,
            "score": 0.0,
            "pass_at_1": False,
            "base_pass": False,
            "plus_pass": False if "test_plus" in item else None,
            "syntax_ok": False,
            "extracted_answer": full_code,
            "gold_answer": str(item["entry_point"]),
            "status": "SYNTAX_ERR",
        }

    entry = str(item["entry_point"])
    base_script = f"{full_code}\n\n{item['test']}\ncheck({entry})\n"
    base_ok, base_status = _run_python_script_isolated(base_script, timeout=timeout)

    plus_ok: Optional[bool] = None
    final_status = base_status
    if "test_plus" in item and item["test_plus"]:
        if not base_ok:
            plus_ok = False
        else:
            plus_script = f"{full_code}\n\n{item['test_plus']}\ncheck({entry})\n"
            plus_ok, plus_status = _run_python_script_isolated(plus_script, timeout=max(timeout, 25.0))
            if not plus_ok:
                final_status = f"PLUS_{plus_status}"

    is_plus_split = str(item.get("split", "test")) == "plus"
    correct = bool(base_ok and plus_ok) if (is_plus_split and plus_ok is not None) else bool(base_ok)
    return {
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "pass_at_1": correct,
        "base_pass": base_ok,
        "plus_pass": plus_ok,
        "syntax_ok": True,
        "extracted_answer": full_code,
        "gold_answer": entry,
        "status": "PASS" if correct else final_status,
    }


def evaluate_mbpp(item: Dict[str, Any], text: str, *, timeout: float = 10.0) -> Dict[str, Any]:
    entry = str(item["entry_point"])
    extracted_code = extract_mbpp_code(text, entry)
    import_parts = [str(x) for x in (item.get("test_imports") or []) if str(x).strip()]
    imports_block = "\n".join(import_parts)
    post_setup = str(item.get("test_setup_code", "") or "").strip()
    candidate_module = (
        (imports_block + "\n\n" if imports_block else "")
        + extracted_code.strip()
        + ("\n\n" + post_setup if post_setup else "")
        + "\n"
    )

    try:
        ast.parse(candidate_module)
    except Exception:
        return {
            "correct": False,
            "score": 0.0,
            "pass_at_1": False,
            "base_pass": False,
            "plus_pass": False if "test_plus" in item else None,
            "syntax_ok": False,
            "extracted_answer": extracted_code,
            "gold_answer": entry,
            "status": "SYNTAX_ERR",
        }

    stdlib_prelude = "import math, re, sys, heapq, itertools, collections, functools, bisect\n"
    assertions = "\n".join(str(t) for t in item["test_list"])
    base_script = f"{stdlib_prelude}\n{candidate_module}\n\n{assertions}\n"
    base_ok, base_status = _run_python_script_isolated(base_script, timeout=timeout)

    plus_ok: Optional[bool] = None
    final_status = base_status
    if "test_plus" in item and item["test_plus"]:
        if not base_ok:
            plus_ok = False
        else:
            plus_script = f"{stdlib_prelude}\n{candidate_module}\n\n{item['test_plus']}\n"
            plus_ok, plus_status = _run_python_script_isolated(plus_script, timeout=max(timeout, 25.0))
            if not plus_ok:
                final_status = f"PLUS_{plus_status}"

    is_plus_split = str(item.get("split", "test")) == "plus"
    correct = bool(base_ok and plus_ok) if (is_plus_split and plus_ok is not None) else bool(base_ok)
    return {
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "pass_at_1": correct,
        "base_pass": base_ok,
        "plus_pass": plus_ok,
        "syntax_ok": True,
        "extracted_answer": extracted_code,
        "gold_answer": entry,
        "status": "PASS" if correct else final_status,
    }


def evaluate_prediction(
    task: str,
    item: Dict[str, Any],
    gen_text: str,
    raw_text: Optional[str] = None,
    *,
    is_base: bool = False,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Unified benchmark evaluator returning `{"correct": bool, "score": float, ...}`."""
    t, _ = normalize_task_and_split(task, str(item.get("split", "test")))
    source_text = gen_text if (gen_text is not None and gen_text != "") else (raw_text or "")
    if is_base:
        source_text = truncate_base_fewshot(t, source_text, item)

    if t == "gsm8k":
        gold = str(item["answer"])
        pred = extract_gsm8k_answer(source_text)
        ok = check_gsm8k_equal(pred, gold)
        return {
            "correct": ok,
            "score": 1.0 if ok else 0.0,
            "extracted_answer": pred,
            "gold_answer": gold,
            "status": "PASS" if ok else ("NO_ANSWER" if pred is None else "FAIL"),
        }

    if t == "math500":
        gold = str(item["answer"])
        pred = extract_math_answer(source_text)
        ok = check_math_equal(pred, gold)
        return {
            "correct": ok,
            "score": 1.0 if ok else 0.0,
            "extracted_answer": pred,
            "gold_answer": gold,
            "status": "PASS" if ok else ("NO_ANSWER" if pred is None else "FAIL"),
        }

    if t in ("mgsm_zh", "cmath"):
        gold = str(item.get("answer", item.get("gold", "")))
        pred = extract_chinese_math_answer(source_text)
        ok = chinese_math_answers_match(pred, gold)
        return {
            "correct": ok,
            "score": 1.0 if ok else 0.0,
            "extracted_answer": pred,
            "gold_answer": gold,
            "status": "PASS" if ok else ("NO_ANSWER" if pred is None else "FAIL"),
        }

    if t == "humaneval":
        return evaluate_humaneval(item, source_text, timeout=timeout)

    if t == "mbpp":
        return evaluate_mbpp(item, source_text, timeout=timeout)

    raise ValueError(f"Unsupported task={task!r}")
