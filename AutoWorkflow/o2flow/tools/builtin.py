"""Built-in O2Flow Tools (unified naming for all workflow reasoning & execution primitives).

Draws on proven AFlow / FlowBank building blocks while adding clean sandboxing,
structured outputs, and automatic per-query cost & tool-call telemetry:
  - custom        : General LLM reasoning step with custom instruction
  - programmer    : Generates Python (sympy/math/numpy) code and executes it in a timeout sandbox
  - sc_ensemble   : Self-consistency consensus selector over multiple candidate solutions
  - review        : Independent verification checking algebra, edge cases, and constraints
  - revise        : Targeted revision of a candidate solution given review feedback
  - format_answer : Concise final answer extractor (e.g., LaTeX \\boxed{...})
  - run_bash      : Safe timeout-guarded shell command execution (optional for general tasks)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from o2flow.llm import LLMClient
from o2flow.tools.base import ExecutionStats, ToolCallRecord, ToolSpec

TOOL_SPECS: dict[str, ToolSpec] = {
    "custom": ToolSpec(
        name="custom",
        signature="await self.tools.custom(input: str, instruction: str, temperature: float | None = None) -> dict",
        description=(
            "Invoke the executor LLM with a tailored `instruction` applied to `input` "
            "(e.g., step-by-step solving, problem decomposition, case analysis, or strategy planning)."
        ),
        returns='{"response": str}',
    ),
    "programmer": ToolSpec(
        name="programmer",
        signature="await self.tools.programmer(problem: str, analysis: str = '') -> dict",
        description=(
            "Write a self-contained Python script (may use math, fractions, itertools, sympy, numpy) "
            "to solve or verify `problem` (optionally guided by `analysis`), execute it in a sandboxed "
            "Python subprocess, and return both the code and its stdout output."
        ),
        returns='{"code": str, "output": str, "ok": bool, "error": str}',
    ),
    "sc_ensemble": ToolSpec(
        name="sc_ensemble",
        signature="await self.tools.sc_ensemble(solutions: list[str], problem: str) -> dict",
        description=(
            "Compare multiple candidate solutions using self-consistency voting and mathematical "
            "cross-checking to pick the most reliable solution."
        ),
        returns='{"response": str, "selected_index": int}',
    ),
    "review": ToolSpec(
        name="review",
        signature="await self.tools.review(problem: str, solution: str) -> dict",
        description=(
            "Critically verify a candidate solution for arithmetic errors, invalid algebraic steps, "
            "missed edge cases, or misread conditions."
        ),
        returns='{"review_result": bool, "feedback": str}',
    ),
    "revise": ToolSpec(
        name="revise",
        signature="await self.tools.revise(problem: str, solution: str, feedback: str) -> dict",
        description=(
            "Fix errors identified in `feedback` and produce a corrected, complete solution "
            "ending with the final answer in \\boxed{...}."
        ),
        returns='{"response": str}',
    ),
    "format_answer": ToolSpec(
        name="format_answer",
        signature="await self.tools.format_answer(problem: str, solution: str) -> dict",
        description=(
            "Extract and cleanly format the final answer from `solution` as a concise \\boxed{...} expression."
        ),
        returns='{"response": str}',
    ),
    "run_bash": ToolSpec(
        name="run_bash",
        signature="await self.tools.run_bash(command: str, timeout_s: float = 15.0) -> dict",
        description="Run a short deterministic shell command with timeout and capture stdout/stderr.",
        returns='{"ok": bool, "stdout": str, "stderr": str, "exit_code": int}',
    ),
}

DEFAULT_MATH_TOOLS = ("custom", "programmer", "sc_ensemble", "review", "revise", "format_answer")


def render_tools_prompt(allowed_tools: tuple[str, ...] | list[str] = DEFAULT_MATH_TOOLS) -> str:
    """Render concise tool API reference for the Offline Optimizer LLM."""
    lines = ["Available tools on `self.tools` (all are async; call with `await self.tools.<name>(...)`):"]
    for name in allowed_tools:
        spec = TOOL_SPECS.get(name)
        if spec:
            lines.append(f"- `{spec.signature}`")
            lines.append(f"  Purpose: {spec.description}")
            lines.append(f"  Returns: `{spec.returns}`")
    return "\n".join(lines)


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _parse_json_loose(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, flags=re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: locate outermost {...}
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


def _run_python_sandbox_sync(code: str, timeout_s: float = 12.0) -> tuple[bool, str, str]:
    """Execute generated Python code in an isolated subprocess with strict timeout."""
    if not code.strip():
        return False, "", "Empty Python code"

    # Guardrail against obviously destructive calls inside generated math scripts
    banned = ("os.system", "subprocess.", "shutil.rmtree", "open('/etc", "socket.")
    for b in banned:
        if b in code:
            return False, "", f"Blocked unsafe token in generated code: {b}"

    # Support both scripts that define `solve()` and scripts that directly `print(...)`
    wrapper = (
        "import math, fractions, itertools, collections\n"
        + code
        + "\n\n"
        + "if 'solve' in globals() and callable(globals()['solve']):\n"
        + "    _res = solve()\n"
        + "    if _res is not None:\n"
        + "        print(_res)\n"
    )
    with tempfile.TemporaryDirectory(prefix="o2flow_py_") as tmpdir:
        script_path = Path(tmpdir) / "prog.py"
        script_path.write_text(wrapper, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={
                    "PATH": os.environ.get("PATH", ""),
                    "PYTHONIOENCODING": "utf-8",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                },
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode == 0 and out:
                return True, out[:4000], err[:1000]
            if proc.returncode == 0:
                return False, "", "Code ran cleanly but printed no output."
            return False, out[:2000], err[:2000]
        except subprocess.TimeoutExpired:
            return False, "", f"Execution timed out after {timeout_s}s"
        except Exception as exc:
            return False, "", f"Execution exception: {exc}"


class ToolBox:
    """Unified tool facade injected into every O2Flow workflow execution."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        allowed_tools: tuple[str, ...] | list[str] = DEFAULT_MATH_TOOLS,
        max_calls: int = 24,
        py_timeout_s: float = 12.0,
    ) -> None:
        self.llm = llm
        self.allowed_tools = set(allowed_tools)
        self.max_calls = int(max_calls)
        self.py_timeout_s = float(py_timeout_s)
        self.stats = ExecutionStats()

    def _check_allowed(self, tool_name: str) -> None:
        if tool_name not in self.allowed_tools:
            raise PermissionError(f"Tool '{tool_name}' is not enabled. Allowed: {sorted(self.allowed_tools)}")
        if self.stats.total_calls >= self.max_calls:
            raise RuntimeError(f"Exceeded max tool call budget ({self.max_calls}) for a single query.")

    async def custom(
        self,
        input: str,
        instruction: str,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        self._check_allowed("custom")
        prompt = f"{instruction.strip()}\n\n{input}".strip()
        resp = await self.llm.complete(prompt, temperature=temperature)
        self.stats.add(
            ToolCallRecord(
                tool_name="custom",
                input_tokens=resp.input_tokens,
                cached_tokens=resp.cached_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_s=resp.latency_s,
                ok=bool(resp.text),
            )
        )
        return {"response": resp.text}

    async def programmer(
        self,
        problem: str,
        analysis: str = "",
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        self._check_allowed("programmer")
        prompt = (
            "You are an expert mathematical programmer. Write a clean, self-contained Python 3 script "
            "to solve or verify the problem below.\n"
            "Rules:\n"
            "1. You may import `math`, `fractions`, `decimal`, `itertools`, `collections`, `sympy`, `numpy`.\n"
            "2. Either define `def solve():` returning the exact final answer, OR `print(...)` the exact final answer.\n"
            "3. Prefer exact arithmetic (`fractions.Fraction`, `sympy.Rational`, `sympy.simplify`) over floats whenever possible.\n"
            "4. Output ONLY one ```python ... ``` code block with no extra prose.\n\n"
            f"Problem:\n{problem}\n"
        )
        if analysis:
            prompt += f"\nPrior Analysis / Hints:\n{analysis}\n"

        t0 = time.monotonic()
        resp = await self.llm.complete(prompt, temperature=temperature)
        code = _extract_python_code(resp.text)
        ok, out, err = await asyncio.to_thread(_run_python_sandbox_sync, code, self.py_timeout_s)
        dur = round(time.monotonic() - t0, 3)

        self.stats.add(
            ToolCallRecord(
                tool_name="programmer",
                input_tokens=resp.input_tokens,
                cached_tokens=resp.cached_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_s=dur,
                ok=ok,
                error=err[:300] if not ok else "",
            )
        )
        return {"code": code, "output": out, "ok": ok, "error": err}

    async def sc_ensemble(
        self,
        solutions: list[str],
        problem: str,
    ) -> dict[str, Any]:
        self._check_allowed("sc_ensemble")
        clean_sols = [str(s) for s in solutions if str(s or "").strip()]
        if not clean_sols:
            return {"response": "", "selected_index": -1}
        if len(clean_sols) == 1:
            return {"response": clean_sols[0], "selected_index": 0}

        labels = [chr(65 + i) for i in range(len(clean_sols))]
        blocks = "\n\n".join(f"### Candidate {lbl}\n{sol}" for lbl, sol in zip(labels, clean_sols))
        prompt = (
            "Given the math problem and multiple candidate solutions below, compare their reasoning and "
            "final answers carefully. Select the candidate that is most mathematically sound and consistent.\n"
            'Return strict JSON: {"thought": "...", "solution_letter": "A"}\n\n'
            f"Problem:\n{problem}\n\n{blocks}"
        )
        resp = await self.llm.complete(prompt, temperature=0.0, json_mode=True)
        parsed = _parse_json_loose(resp.text)
        letter = str(parsed.get("solution_letter") or "").strip().upper()
        idx = 0
        if letter and letter[0] in labels:
            idx = labels.index(letter[0])
        else:
            m = re.search(r"\b([A-Z])\b", resp.text.upper())
            if m and m.group(1) in labels:
                idx = labels.index(m.group(1))

        self.stats.add(
            ToolCallRecord(
                tool_name="sc_ensemble",
                input_tokens=resp.input_tokens,
                cached_tokens=resp.cached_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_s=resp.latency_s,
                ok=True,
            )
        )
        return {"response": clean_sols[idx], "selected_index": idx}

    async def review(
        self,
        problem: str,
        solution: str,
    ) -> dict[str, Any]:
        self._check_allowed("review")
        prompt = (
            "You are a strict mathematical reviewer. Check the candidate solution for any logical gap, "
            "arithmetic/algebraic mistake, wrong boundary condition, or misread question.\n"
            'Return strict JSON: {"review_result": true/false, "feedback": "concise diagnosis and exact fix if false"}\n\n'
            f"Problem:\n{problem}\n\nCandidate Solution:\n{solution}"
        )
        resp = await self.llm.complete(prompt, temperature=0.0, json_mode=True)
        parsed = _parse_json_loose(resp.text)
        res_flag = bool(parsed.get("review_result", False))
        feedback = str(parsed.get("feedback") or resp.text).strip()
        self.stats.add(
            ToolCallRecord(
                tool_name="review",
                input_tokens=resp.input_tokens,
                cached_tokens=resp.cached_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_s=resp.latency_s,
                ok=True,
            )
        )
        return {"review_result": res_flag, "feedback": feedback}

    async def revise(
        self,
        problem: str,
        solution: str,
        feedback: str,
    ) -> dict[str, Any]:
        self._check_allowed("revise")
        prompt = (
            "Revise the previous solution to fix every issue pointed out in the reviewer feedback. "
            "Verify every step carefully and put the final answer inside \\boxed{...}.\n\n"
            f"Problem:\n{problem}\n\nPrevious Solution:\n{solution}\n\nReviewer Feedback:\n{feedback}"
        )
        resp = await self.llm.complete(prompt, temperature=0.0)
        self.stats.add(
            ToolCallRecord(
                tool_name="revise",
                input_tokens=resp.input_tokens,
                cached_tokens=resp.cached_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_s=resp.latency_s,
                ok=bool(resp.text),
            )
        )
        return {"response": resp.text}

    async def format_answer(
        self,
        problem: str,
        solution: str,
    ) -> dict[str, Any]:
        self._check_allowed("format_answer")
        prompt = (
            "Extract the single final mathematical answer from the solution below and output ONLY "
            "\\boxed{FINAL_ANSWER} in clean standard LaTeX without extra explanation.\n\n"
            f"Problem:\n{problem}\n\nSolution:\n{solution}"
        )
        resp = await self.llm.complete(prompt, temperature=0.0, max_tokens=256)
        self.stats.add(
            ToolCallRecord(
                tool_name="format_answer",
                input_tokens=resp.input_tokens,
                cached_tokens=resp.cached_tokens,
                output_tokens=resp.output_tokens,
                cost_usd=resp.cost_usd,
                latency_s=resp.latency_s,
                ok=bool(resp.text),
            )
        )
        return {"response": resp.text}

    async def run_bash(
        self,
        command: str,
        *,
        timeout_s: float = 15.0,
    ) -> dict[str, Any]:
        self._check_allowed("run_bash")
        t0 = time.monotonic()

        def _exec() -> tuple[bool, str, str, int]:
            try:
                p = subprocess.run(
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                return p.returncode == 0, (p.stdout or "")[:4000], (p.stderr or "")[:2000], int(p.returncode)
            except subprocess.TimeoutExpired:
                return False, "", f"Timed out after {timeout_s}s", -9

        ok, out, err, rc = await asyncio.to_thread(_exec)
        dur = round(time.monotonic() - t0, 3)
        self.stats.add(
            ToolCallRecord(tool_name="run_bash", latency_s=dur, ok=ok, error=err[:300] if not ok else "")
        )
        return {"ok": ok, "stdout": out, "stderr": err, "exit_code": rc}
