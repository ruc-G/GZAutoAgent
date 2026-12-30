"""FlowBank / AFlow MATH Benchmark Loader & Exact Symbolic Equivalence Grader.

Follows FlowBank's exact MATH setup:
  - Source: Hendrycks MATH (`EleutherAI/hendrycks_math` test split)
  - Filter: Level 5 problems across 4 categories:
      1. counting_and_probability (Combinatorics & Probability)
      2. number_theory            (Number Theory)
      3. prealgebra               (Pre-algebra)
      4. precalculus              (Pre-calculus)
  - Split: 1:4 stratified train/test split (~119 train / ~486 test, total ~605 problems)
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

FLOWBANK_MATH_SUBSETS = (
    "counting_and_probability",
    "number_theory",
    "prealgebra",
    "precalculus",
)


@dataclass
class MathItem:
    query_id: str
    problem: str
    solution: str
    gold_answer: str
    category: str
    level: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_boxed(text: str) -> str:
    """Extract the last \\boxed{...} or \\fbox{...} content handling arbitrary nested braces."""
    if not text:
        return ""
    s = str(text)
    idx = max(s.rfind("\\boxed{"), s.rfind("\\fbox{"))
    if idx != -1:
        brace_start = s.find("{", idx)
        if brace_start != -1:
            depth = 0
            for i in range(brace_start, len(s)):
                ch = s[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return s[brace_start + 1 : i].strip()
    # Handle `\boxed x` single-token shorthand
    m_short = re.findall(r"\\boxed\s+([^\s$,.;]+)", s)
    if m_short:
        return m_short[-1].strip()
    # Fallback: "Final Answer: ..." or "The answer is ..."
    for pat in (
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?([^\n$]+?)\$?(?:\.|\s*$)",
        r"=\s*\$?([^\n$=]+?)\$?(?:\.|\s*$)",
    ):
        matches = re.findall(pat, s, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            cand = matches[-1].strip().rstrip(".")
            if cand and len(cand) <= 120:
                return cand
    # Last non-empty line fallback (useful for raw programmer stdout)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return lines[-1][:120] if lines else ""


def _fix_fracs(s: str) -> str:
    # Convert \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}, \frac{1}2 -> \frac{1}{2}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\s*\{([^}]+)\}\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    return s


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)


def normalize_math_str(expr: str) -> str:
    """Standard Hendrycks / AFlow LaTeX answer normalization."""
    s = str(expr or "").strip()
    s = s.replace("\n", " ").replace("\r", " ")
    # Strip outer $...$ or \(...\)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    # Normalize fraction commands & sizing commands
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\$", "").replace("$", "")
    # Remove \text{...} units or words at the end (e.g. "12 \text{ inches}")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = _fix_fracs(s)
    s = _fix_sqrt(s)
    # Remove trailing period
    s = s.strip().rstrip(".")
    # Remove thousands commas inside integers like 1,000 -> 1000 (but keep tuple commas like (1, 2))
    if not (s.startswith("(") or s.startswith("[") or s.startswith("\\{")):
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Strip "x = " prefix if gold is just a value (handled conditionally in math_equal)
    s = re.sub(r"\s+", "", s)
    return s


def _latex_to_sympy_str(s: str) -> str:
    """Convert normalized LaTeX math string to a SymPy-parsable Python math expression."""
    out = s
    # Replace \frac{a}{b} iteratively (handles nested fractions)
    for _ in range(6):
        idx = out.find("\\frac{")
        if idx == -1:
            break
        # Parse first {...}
        i = idx + 5
        depth, num_end = 0, -1
        for k in range(i, len(out)):
            if out[k] == "{":
                depth += 1
            elif out[k] == "}":
                depth -= 1
                if depth == 0:
                    num_end = k
                    break
        if num_end == -1 or num_end + 1 >= len(out) or out[num_end + 1] != "{":
            break
        num = out[i + 1 : num_end]
        j = num_end + 1
        depth, den_end = 0, -1
        for k in range(j, len(out)):
            if out[k] == "{":
                depth += 1
            elif out[k] == "}":
                depth -= 1
                if depth == 0:
                    den_end = k
                    break
        if den_end == -1:
            break
        den = out[j + 1 : den_end]
        out = out[:idx] + f"(({num})/({den}))" + out[den_end + 1 :]

    # Replace \sqrt[n]{x} and \sqrt{x}
    out = re.sub(r"\\sqrt\[([^\]]+)\]\{([^}]+)\}", r"((\2)**(1/(\1)))", out)
    for _ in range(5):
        idx = out.find("\\sqrt{")
        if idx == -1:
            break
        i = idx + 5
        depth, end = 0, -1
        for k in range(i, len(out)):
            if out[k] == "{":
                depth += 1
            elif out[k] == "}":
                depth -= 1
                if depth == 0:
                    end = k
                    break
        if end == -1:
            break
        inner = out[i + 1 : end]
        out = out[:idx] + f"sqrt({inner})" + out[end + 1 :]

    out = out.replace("\\pi", "pi").replace("\\infty", "oo")
    out = out.replace("\\sin", "sin").replace("\\cos", "cos").replace("\\tan", "tan")
    out = out.replace("\\cot", "cot").replace("\\sec", "sec").replace("\\csc", "csc")
    out = out.replace("\\log", "log").replace("\\ln", "log")
    out = out.replace("^", "**")
    out = out.replace("{", "(").replace("}", ")")
    # Handle implicit multiplication: 2pi -> 2*pi, 3sqrt(2) -> 3*sqrt(2), 2(x) -> 2*(x), )( -> )*(
    out = re.sub(r"(\d)(pi|sqrt|sin|cos|tan|log|[a-zA-Z]|\()", r"\1*\2", out)
    out = re.sub(r"(\))(\d|[a-zA-Z]|\()", r"\1*\2", out)
    out = re.sub(r"(pi)(\d|\()", r"\1*\2", out)
    return out


def _sympy_parse(expr_norm: str):
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    py_str = _latex_to_sympy_str(expr_norm)
    local_dict = {
        "pi": sp.pi,
        "e": sp.E,
        "i": sp.I,
        "oo": sp.oo,
        "sqrt": sp.sqrt,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "cot": sp.cot,
        "sec": sp.sec,
        "csc": sp.csc,
        "log": sp.log,
    }
    transforms = standard_transformations + (implicit_multiplication_application,)
    return parse_expr(py_str, local_dict=local_dict, transformations=transforms, evaluate=True)


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def math_equal(pred: str, gold: str, tol: float = 1e-3) -> bool:
    """Check mathematical equivalence between predicted and gold answer strings."""
    if not pred or not gold:
        return False
    p = normalize_math_str(pred)
    g = normalize_math_str(gold)
    if not p or not g:
        return False
    if p == g or p.lower() == g.lower():
        return True

    # Strip leading variable assignment like "x=5" when gold is "5"
    if "=" in p and "=" not in g:
        p = p.split("=")[-1].strip()
        if p == g:
            return True

    # Tuple / coordinate / interval comparison: (a,b) vs (a,b)
    if (p.startswith("(") and p.endswith(")") and g.startswith("(") and g.endswith(")")) or (
        p.startswith("[") and p.endswith("]") and g.startswith("[") and g.endswith("]")
    ):
        p_parts = _split_top_level_commas(p[1:-1])
        g_parts = _split_top_level_commas(g[1:-1])
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(math_equal(pp, gp, tol=tol) for pp, gp in zip(p_parts, g_parts))

    # Comma-separated multi-value answers (order-insensitive if plain list)
    if "," in p and "," in g and not (p.startswith("(") or p.startswith("[")):
        p_parts = _split_top_level_commas(p)
        g_parts = _split_top_level_commas(g)
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            used = [False] * len(g_parts)
            for pp in p_parts:
                matched = False
                for j, gp in enumerate(g_parts):
                    if not used[j] and math_equal(pp, gp, tol=tol):
                        used[j] = True
                        matched = True
                        break
                if not matched:
                    return False
            return True

    # SymPy numeric & symbolic check
    try:
        import sympy as sp

        sp_p = _sympy_parse(p)
        sp_g = _sympy_parse(g)
        if sp_p == sp_g:
            return True
        # Numeric check first (fast & avoids slow simplify hangs)
        try:
            fp = complex(sp_p.evalf())
            fg = complex(sp_g.evalf())
            if math.isfinite(fp.real) and math.isfinite(fg.real) and math.isfinite(fp.imag) and math.isfinite(fg.imag):
                scale = max(1.0, abs(fg))
                if abs(fp - fg) <= tol * scale:
                    return True
        except Exception:
            pass
        # Symbolic difference check
        diff = sp.simplify(sp_p - sp_g)
        if diff == 0:
            return True
    except Exception:
        pass
    return False


def grade_math(raw_prediction: str, gold_answer: str) -> tuple[float, str]:
    """Extract final answer from raw workflow output and grade against gold answer."""
    pred_ans = extract_boxed(raw_prediction)
    score = 1.0 if math_equal(pred_ans, gold_answer) else 0.0
    return score, pred_ans


def prepare_flowbank_math(
    out_dir: str | Path,
    *,
    train_size: int = 119,
    seed: int = 42,
    subsets: tuple[str, ...] = FLOWBANK_MATH_SUBSETS,
) -> dict[str, Any]:
    """Download Hendrycks MATH Level-5 4-category subset and write FlowBank 1:4 train/test JSONL."""
    from datasets import load_dataset

    out_path = Path(out_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    train_file = out_path / "math_train.jsonl"
    test_file = out_path / "math_test.jsonl"
    meta_file = out_path / "dataset_meta.json"

    by_cat: dict[str, list[MathItem]] = {}
    for sub in subsets:
        ds = load_dataset("EleutherAI/hendrycks_math", sub, split="test")
        items: list[MathItem] = []
        for idx, row in enumerate(ds):
            lvl = str(row.get("level") or "").strip()
            if lvl != "Level 5":
                continue
            sol = str(row.get("solution") or "")
            gold = extract_boxed(sol)
            items.append(
                MathItem(
                    query_id=f"math_{sub}_{idx:04d}",
                    problem=str(row.get("problem") or "").strip(),
                    solution=sol,
                    gold_answer=gold,
                    category=sub,
                    level=lvl,
                )
            )
        by_cat[sub] = items

    total = sum(len(v) for v in by_cat.values())
    rng = random.Random(seed)
    train_items: list[MathItem] = []
    test_items: list[MathItem] = []

    # Stratified 1:4 split targeting exact `train_size` (default 119 out of ~605)
    raw_alloc = {sub: len(items) * (train_size / max(1, total)) for sub, items in by_cat.items()}
    int_alloc = {sub: int(math.floor(val)) for sub, val in raw_alloc.items()}
    rem = train_size - sum(int_alloc.values())
    for sub in sorted(by_cat.keys(), key=lambda s: raw_alloc[s] - int_alloc[s], reverse=True):
        if rem <= 0:
            break
        int_alloc[sub] += 1
        rem -= 1

    for sub in subsets:
        items = list(by_cat[sub])
        rng.shuffle(items)
        n_tr = min(len(items), int_alloc[sub])
        train_items.extend(items[:n_tr])
        test_items.extend(items[n_tr:])

    rng.shuffle(train_items)
    rng.shuffle(test_items)

    with train_file.open("w", encoding="utf-8") as f:
        for it in train_items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    with test_file.open("w", encoding="utf-8") as f:
        for it in test_items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")

    meta = {
        "benchmark": "MATH",
        "source": "EleutherAI/hendrycks_math (test split, Level 5)",
        "subsets": list(subsets),
        "seed": seed,
        "total": total,
        "train_count": len(train_items),
        "test_count": len(test_items),
        "per_category_total": {k: len(v) for k, v in by_cat.items()},
        "per_category_train": {sub: sum(1 for x in train_items if x.category == sub) for sub in subsets},
        "per_category_test": {sub: sum(1 for x in test_items if x.category == sub) for sub in subsets},
    }
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def load_split(path: str | Path) -> list[MathItem]:
    p = Path(path).expanduser().resolve()
    items: list[MathItem] = []
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                d = json.loads(ln)
                items.append(MathItem(**d))
    return items
