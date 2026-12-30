"""0-Token AST Static Gate, Anti-Memorization Leakage Detector, Canonical Hash Dedup & Structure Extractor."""
from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from o2flow.tools import DEFAULT_MATH_TOOLS

BANNED_MODULES = {
    "subprocess",
    "shutil",
    "socket",
    "urllib",
    "http",
    "requests",
    "aiohttp",
    "ctypes",
    "multiprocessing",
    "pathlib",
    "os",
    "sys",
}

BANNED_CALLS = {"eval", "exec", "compile", "__import__", "open"}

# Universal math/benchmark boilerplate shingles allowed in prompts
_BOILERPLATE_PHRASES = {
    "find all possible values of",
    "what is the value of",
    "find the sum of all",
    "what is the probability that",
    "what is the number of",
    "how many ways are there",
    "express your answer as a",
    "in simplest radical form",
    "separated by commas",
    "all possible values",
}

# Universal mathematical constants allowed inside workflow prompt strings
_SAFE_COORD_PAIRS = {
    "(0,0)", "(0,1)", "(1,0)", "(1,1)", "(-1,0)", "(0,-1)",
    "(0,2pi)", "(0,pi)", "(0,90)", "(0,180)", "(0,360)", "(-1,1)",
}
_SAFE_FRACTIONS = {"1/2", "1/3", "2/3", "1/4", "3/4", "1/6", "1/8", "1/12"}


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    code_hash: str = ""
    lint_score: int = 100
    tool_signature: dict[str, int] = field(default_factory=dict)
    structure_metrics: dict[str, float] = field(default_factory=dict)
    memorization_flags: list[str] = field(default_factory=list)


def canonical_ast_hash(code: str) -> str:
    """Compute a whitespace/comment-invariant AST structural hash for deduplication."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    dumped = ast.dump(tree, include_attributes=False)
    return "sha256:" + hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:24]


def _ast_max_depth(node: ast.AST, depth: int = 0) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return depth
    return max(_ast_max_depth(c, depth + 1) for c in children)


def extract_workflow_structure(
    code: str,
    known_tools: tuple[str, ...] = DEFAULT_MATH_TOOLS,
) -> tuple[dict[str, int], dict[str, float]]:
    """Extract tool call counts and structural control-flow metrics from workflow AST."""
    tree = ast.parse(code)
    tool_counts: dict[str, int] = {t: 0 for t in known_tools}
    num_branches = 0
    num_loops = 0
    num_awaits = 0
    uses_gather = 0
    num_methods = 0
    total_prompt_chars = 0

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            num_branches += 1
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            num_loops += 1
        elif isinstance(node, ast.Await):
            num_awaits += 1
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            num_methods += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) >= 20:
            total_prompt_chars += len(node.value)
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute):
                if fn.attr == "gather":
                    uses_gather += 1
                if (
                    isinstance(fn.value, ast.Attribute)
                    and fn.value.attr == "tools"
                    and isinstance(fn.value.value, ast.Name)
                    and fn.value.value.id == "self"
                ):
                    tname = fn.attr
                    tool_counts[tname] = tool_counts.get(tname, 0) + 1

    lines = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    metrics = {
        "num_lines": float(len(lines)),
        "ast_depth": float(_ast_max_depth(tree)),
        "num_branches": float(num_branches),
        "num_loops": float(num_loops),
        "num_awaits": float(num_awaits),
        "uses_gather": float(1 if uses_gather > 0 else 0),
        "num_methods": float(num_methods),
        "total_tool_refs": float(sum(tool_counts.values())),
        "unique_tools": float(sum(1 for v in tool_counts.values() if v > 0)),
        "prompt_chars_k": round(total_prompt_chars / 1000.0, 4),
    }
    return tool_counts, metrics


def _extract_math_signatures(text: str) -> set[str]:
    """Extract specific problem-identifying equations/expressions containing concrete numbers."""
    s = re.sub(r"\s+", "", (text or "").lower())
    s = s.replace("\\", "").replace("{", "").replace("}", "").replace("$", "")
    sigs: set[str] = set()
    # Specific trig/inv-trig with numeric multiplier e.g. tan(7x), sin(6x), cos(4x), arccos2x, arccos3x
    for m in re.findall(r"(?:sin|cos|tan|cot|sec|csc|arcsin|arccos|arctan)\(?[2-9]\d*[a-z]\)?", s):
        sigs.add(m)
    # Specific numeric coordinate tuples like (7,-2), (-2,3), (4,3), (5,0)
    for m in re.findall(r"\(-?\d+,-?\d+\)", s):
        if m not in _SAFE_COORD_PAIRS:
            sigs.add(m)
    # Specific linear/poly expressions with numeric coefficients >= 2 like -12x+74, 3x-5
    # Exclude scientific notation tolerances like 1e-8, 1e-12
    for m in re.findall(r"-?\d+[a-z][+-]\d+", s):
        if re.fullmatch(r"\d+e[+-]\d+", m):
            continue
        if not re.fullmatch(r"1?[a-z][+-]1", m):
            sigs.add(m)
    return sigs


def _word_shingles(text: str, n: int = 5) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < n:
        return set()
    out: set[str] = set()
    for i in range(len(toks) - n + 1):
        sh = " ".join(toks[i : i + n])
        if sh not in _BOILERPLATE_PHRASES:
            out.add(sh)
    return out


def check_anti_memorization(
    tree: ast.AST,
    train_problems: list[str] | None = None,
) -> list[str]:
    """0-Token detector catching hardcoded training-instance equations, coordinates, and n-gram leakage."""
    flags: list[str] = []

    # Collect prompt/logic string literals (skip very short strings & pure regex calls)
    regex_str_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("search", "match", "findall", "finditer", "sub", "fullmatch", "split", "compile"):
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    regex_str_ids.add(id(node.args[0]))

    literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in regex_str_ids:
                continue
            val = node.value.strip()
            if len(val) >= 12:
                literals.append(val)

    combined = "\n".join(literals)
    if not combined:
        return flags

    # Check 1: Suspicious problem-specific numeric literals in workflow prompts/briefs
    wf_sigs = _extract_math_signatures(combined)
    if wf_sigs:
        sample = sorted(wf_sigs)[:4]
        flags.append(
            f"Hardcoded problem-specific math expressions/coordinates detected in workflow strings: {sample}. "
            "Workflows must use general mathematical rules, NEVER constants from specific training problems."
        )

    # Check 2: Suspicious hardcoded non-trivial concrete answers/fractions like -5/13, radius 5
    bad_concrete = re.findall(r"(?:\bradius\s+[2-9]\d*\b|(?<!\d)-?\d{1,3}/(?:[5-9]|[1-9]\d)\b)", combined, flags=re.I)
    bad_concrete = [x for x in bad_concrete if x.strip() not in _SAFE_FRACTIONS]
    if bad_concrete:
        flags.append(
            f"Hardcoded problem-specific numeric constants/fractions detected: {sorted(set(bad_concrete))[:4]}."
        )

    # Check 3: Direct n-gram / equation overlap against training problems (if provided)
    if train_problems:
        train_shingles: set[str] = set()
        train_sigs: set[str] = set()
        for prob in train_problems:
            train_shingles |= _word_shingles(prob, n=6)
            train_sigs |= _extract_math_signatures(prob)

        wf_shingles = _word_shingles(combined, n=6)
        leaked_shingles = wf_shingles & train_shingles
        if len(leaked_shingles) >= 2:
            flags.append(
                f"Training text leakage detected ({len(leaked_shingles)} matching 6-grams, e.g. "
                f"{sorted(leaked_shingles)[:2]}). Do not copy training problem phrasing into workflow prompts."
            )

        leaked_sigs = wf_sigs & train_sigs
        if leaked_sigs and not flags:
            flags.append(f"Training equation/coordinate leakage detected: {sorted(leaked_sigs)[:4]}.")

    return flags


def validate_workflow_code(
    code: str,
    allowed_tools: tuple[str, ...] | list[str] = DEFAULT_MATH_TOOLS,
    *,
    anti_memorization: bool = False,
    train_problems: list[str] | None = None,
) -> ValidationReport:
    """0-Token deterministic AST gate checking safety, interface contract, tool usage, and anti-memorization."""
    errors: list[str] = []
    warnings: list[str] = []
    memorization_flags: list[str] = []
    lint_score = 100

    if not code or not code.strip():
        return ValidationReport(ok=False, errors=["Workflow code is empty."], lint_score=0)

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationReport(ok=False, errors=[f"SyntaxError: {exc}"], lint_score=0)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_MODULES:
                    errors.append(f"Disallowed import inside workflow: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BANNED_MODULES:
                errors.append(f"Disallowed import-from inside workflow: '{node.module}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                errors.append(f"Disallowed builtin call inside workflow: '{node.func.id}()'")

    wf_cls = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Workflow":
            wf_cls = node
            break
    if wf_cls is None:
        errors.append("Missing required `class Workflow` definition.")
    else:
        call_fn = None
        for item in wf_cls.body:
            if isinstance(item, ast.AsyncFunctionDef) and item.name == "__call__":
                call_fn = item
                break
        if call_fn is None:
            errors.append("`class Workflow` must define `async def __call__(self, problem: str)`.")
        elif len(call_fn.args.args) < 2:
            errors.append("`Workflow.__call__` must accept `(self, problem: str)`.")

    tool_counts, struct_metrics = extract_workflow_structure(code, tuple(allowed_tools))
    allowed_set = set(allowed_tools)
    for tname, cnt in tool_counts.items():
        if cnt > 0 and tname not in allowed_set:
            errors.append(f"Workflow calls unknown or disabled tool `self.tools.{tname}`.")

    if sum(tool_counts.values()) == 0:
        errors.append("Workflow must invoke at least one tool via `self.tools.<tool_name>(...)`.")

    if struct_metrics["num_lines"] > 180:
        warnings.append(f"Workflow is verbose ({int(struct_metrics['num_lines'])} LOC > 180).")
        lint_score -= 10
    if struct_metrics["num_awaits"] == 0:
        errors.append("Workflow never awaits any async tool call.")

    if anti_memorization:
        memorization_flags = check_anti_memorization(tree, train_problems=train_problems)
        if memorization_flags:
            errors.extend(memorization_flags)

    code_hash = canonical_ast_hash(code)
    ok = len(errors) == 0
    if not ok:
        lint_score = 0
    return ValidationReport(
        ok=ok,
        errors=errors,
        warnings=warnings,
        code_hash=code_hash,
        lint_score=max(0, lint_score),
        tool_signature=tool_counts,
        structure_metrics=struct_metrics,
        memorization_flags=memorization_flags,
    )
