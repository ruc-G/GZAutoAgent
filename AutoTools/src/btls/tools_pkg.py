"""Plain `tools/` Python package analyzer, zero-overhead telemetry hook, and commit gate.

Allows the Librarian Maintainer Agent to write, refactor, freely compose (`C` importing
`A` and `B`), and delete ordinary Python modules under `<store>/tools/`, while enforcing:
  1. Automatic zero-serialization call telemetry via `sitecustomize.py` (distinguishes
     direct calls by the solver vs nested calls `tools.C -> tools.A`, with zero `mark_used`).
  2. Static AST dependency graph (`imports` & reverse `used_by` protection against deleting
     active dependencies), `uses_llm` detection, and composition depth calculation.
  3. Constitutional Commit Gate before promoting a Librarian staging edit into live `tools/`:
     - No broken intra-package imports (`used_by` protection).
     - Strict no `llm()`-in-`llm()` nesting (deterministic glue only above LLM leaf tools).
     - Max composition depth <= 3.
     - Per-batch creation/refactor budget & active tool cap.
     - Concise `tools/INDEX.md`.
     - Full regression + real-workspace replay test execution (`tools/tests/test_*.py`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


IGNORED_MOD_PREFIXES = ("_", ".")


def list_tool_modules(tools_dir: Path) -> list[Path]:
    """Return sorted top-level active `.py` tool modules in `tools/` (excluding `__init__.py` & `_*.py`)."""
    if not tools_dir.is_dir():
        return []
    return sorted(
        p
        for p in tools_dir.iterdir()
        if p.is_file() and p.suffix == ".py" and not p.name.startswith(IGNORED_MOD_PREFIXES)
    )


def module_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def ensure_tools_package_skeleton(tools_dir: Path) -> None:
    """Initialize an empty valid `tools/` Python package with `INDEX.md` and `tests/`."""
    tools_dir.mkdir(parents=True, exist_ok=True)
    (tools_dir / "tests").mkdir(exist_ok=True)
    (tools_dir / "archive").mkdir(exist_ok=True)
    init_p = tools_dir / "__init__.py"
    if not init_p.is_file():
        init_p.write_text(
            '"""Agent-maintained helper toolkit package."""\n',
            encoding="utf-8",
        )
    idx_p = tools_dir / "INDEX.md"
    if not idx_p.is_file():
        idx_p.write_text("# Tools Index\n\n(No active tools yet.)\n", encoding="utf-8")


def read_tools_index(tools_dir: Path, *, max_chars: int = 4500) -> str:
    """Read concise `tools/INDEX.md` only when at least one active tool module exists."""
    if not list_tool_modules(tools_dir):
        return ""
    idx_p = tools_dir / "INDEX.md"
    if not idx_p.is_file():
        # Auto-fallback minimal list if INDEX.md wasn't written yet
        mods = [p.stem for p in list_tool_modules(tools_dir)]
        return "\n".join(f"- `tools.{m}`" for m in mods)
    text = idx_p.read_text(encoding="utf-8", errors="replace").strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n... (truncated)"
    return text


def detect_uses_llm_ast(tree: ast.Module) -> bool:
    """Statically detect whether a module imports/calls `btls_sdk.llm` or external LLM API clients."""
    imported_llm = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in ("btls_sdk", "btls.sdk"):
                for alias in node.names:
                    if alias.name == "llm":
                        imported_llm = True
            elif mod in ("openai", "anthropic") or mod.startswith(("openai.", "anthropic.")):
                return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in ("openai", "anthropic") or alias.name.startswith(("openai.", "anthropic.")):
                    return True
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "llm":
                if isinstance(fn.value, ast.Name) and fn.value.id in ("btls_sdk", "sdk"):
                    return True
            if imported_llm and isinstance(fn, ast.Name) and fn.id == "llm":
                return True
    return imported_llm


def detect_uses_agent_ast(tree: ast.Module) -> bool:
    """Statically detect whether a module imports/calls `btls_sdk.agent` or spawns child `btls run`."""
    imported_agent = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "") in ("btls_sdk", "btls.sdk"):
            for alias in node.names:
                if alias.name == "agent":
                    imported_agent = True
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "agent":
                if isinstance(fn.value, ast.Name) and fn.value.id in ("btls_sdk", "sdk"):
                    return True
            if imported_agent and isinstance(fn, ast.Name) and fn.id == "agent":
                return True
    return imported_agent


def _extract_internal_imports(tree: ast.Module, self_mod: str) -> tuple[list[str], list[str]]:
    """Return `(imported_tools_modules, missing_hint_names)` for intra-package `tools.*` imports."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("tools."):
                    sub = alias.name.split(".")[1]
                    if sub != self_mod and not sub.startswith("_"):
                        found.add(sub)
        elif isinstance(node, ast.ImportFrom):
            if node.level >= 1:
                if node.module:
                    sub = node.module.split(".")[0]
                    if sub != self_mod and not sub.startswith("_"):
                        found.add(sub)
                else:
                    for alias in node.names:
                        if alias.name != self_mod and not alias.name.startswith("_"):
                            found.add(alias.name)
            elif node.module == "tools":
                for alias in node.names:
                    if alias.name != self_mod and not alias.name.startswith("_"):
                        found.add(alias.name)
            elif node.module and node.module.startswith("tools."):
                sub = node.module.split(".")[1]
                if sub != self_mod and not sub.startswith("_"):
                    found.add(sub)
    return sorted(found), []


@dataclass
class ToolModuleInfo:
    name: str
    path: str
    sha256: str
    functions: list[str]
    imports: list[str]
    lines: int = 0
    used_by: list[str] = field(default_factory=list)
    uses_llm: bool = False
    uses_agent: bool = False
    llm_depth: int = 0
    composition_depth: int = 0
    docstring: str = ""
    syntax_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "sha256": self.sha256,
            "lines": self.lines,
            "functions": self.functions,
            "imports": self.imports,
            "used_by": self.used_by,
            "uses_llm": self.uses_llm,
            "uses_agent": self.uses_agent,
            "llm_depth": self.llm_depth,
            "composition_depth": self.composition_depth,
            "docstring": self.docstring[:200],
            "syntax_error": self.syntax_error,
        }


@dataclass
class PackageAnalysis:
    modules: dict[str, ToolModuleInfo]
    broken_imports: list[str]
    syntax_errors: list[str]
    llm_nesting_violations: list[str]
    depth_violations: list[str]
    cycles: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "modules": {k: v.to_dict() for k, v in self.modules.items()},
            "broken_imports": self.broken_imports,
            "syntax_errors": self.syntax_errors,
            "llm_nesting_violations": self.llm_nesting_violations,
            "depth_violations": self.depth_violations,
            "cycles": self.cycles,
        }


def analyze_tools_package(
    tools_dir: Path,
    *,
    max_depth: int = 3,
    max_llm_nesting_depth: int = 0,
) -> PackageAnalysis:
    """Statically scan `tools/*.py` to build `used_by`, `uses_llm`, `llm_depth`, depth, and safety checks.

    `max_llm_nesting_depth`:
      - `0`: forbid LLM-in-LLM nesting (only leaf LLM tools + deterministic wrappers allowed).
      - `k > 0`: allow up to `k` levels of LLM nesting (i.e. `llm_depth <= k + 1`; e.g., `k=2`
        permits a 3-layer chain `outer_llm -> mid_llm -> leaf_llm`).
    """
    files = list_tool_modules(tools_dir)
    mods: dict[str, ToolModuleInfo] = {}
    syntax_errors: list[str] = []

    for f in files:
        name = f.stem
        code = f.read_text(encoding="utf-8", errors="replace")
        line_count = len(code.splitlines())
        sha = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        try:
            tree = ast.parse(code, filename=str(f))
        except SyntaxError as exc:
            err = f"{name}.py: SyntaxError line {exc.lineno}: {exc.msg}"
            syntax_errors.append(err)
            mods[name] = ToolModuleInfo(
                name=name,
                path=str(f),
                sha256=sha,
                functions=[],
                imports=[],
                lines=line_count,
                syntax_error=err,
            )
            continue

        funcs = [
            n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")
        ]
        imports, _ = _extract_internal_imports(tree, name)
        uses_llm = detect_uses_llm_ast(tree)
        uses_agent = detect_uses_agent_ast(tree)
        doc = (ast.get_docstring(tree) or "").strip()
        mods[name] = ToolModuleInfo(
            name=name,
            path=str(f),
            sha256=sha,
            functions=funcs,
            imports=imports,
            lines=line_count,
            uses_llm=uses_llm,
            uses_agent=uses_agent,
            docstring=doc,
        )

    broken_imports: list[str] = []
    for name, info in mods.items():
        for dep in info.imports:
            if dep not in mods:
                broken_imports.append(f"{name} imports missing module 'tools.{dep}'")
            else:
                mods[dep].used_by.append(name)

    for info in mods.values():
        info.used_by.sort()

    # Compute transitive depth, llm_depth, cycles, and LLM-in-LLM nesting violations
    cycles: list[str] = []
    depth_memo: dict[str, int] = {}
    llm_depth_memo: dict[str, int] = {}

    def _depth(m: str, stack: list[str]) -> int:
        if m in stack:
            cycles.append(" -> ".join([*stack, m]))
            return 0
        if m in depth_memo:
            return depth_memo[m]
        deps = [d for d in mods[m].imports if d in mods]
        if not deps:
            depth_memo[m] = 0
            return 0
        best = 0
        for d in deps:
            best = max(best, 1 + _depth(d, [*stack, m]))
        depth_memo[m] = best
        return best

    def _llm_depth(m: str, stack: list[str]) -> int:
        if m in stack:
            return 0
        if m in llm_depth_memo:
            return llm_depth_memo[m]
        deps = [d for d in mods[m].imports if d in mods]
        child_max = max((_llm_depth(d, [*stack, m]) for d in deps), default=0)
        self_llm = 1 if (mods[m].uses_llm or mods[m].uses_agent) else 0
        val = child_max + self_llm
        llm_depth_memo[m] = val
        return val

    def _transitive_deps(m: str) -> set[str]:
        seen: set[str] = set()
        queue = [d for d in mods[m].imports if d in mods]
        while queue:
            cur = queue.pop()
            if cur in seen or cur == m:
                continue
            seen.add(cur)
            queue.extend(d for d in mods[cur].imports if d in mods and d not in seen)
        return seen

    depth_violations: list[str] = []
    llm_nesting_violations: list[str] = []
    eff_max_llm_depth = max(0, int(max_llm_nesting_depth)) + 1

    for name, info in mods.items():
        d = _depth(name, [])
        info.composition_depth = d
        if d > max_depth:
            depth_violations.append(f"{name} has composition depth {d} > {max_depth}")
        ld = _llm_depth(name, [])
        info.llm_depth = ld
        if info.uses_llm or info.uses_agent:
            tdeps = _transitive_deps(name)
            llm_deps = sorted(x for x in tdeps if mods[x].uses_llm or mods[x].uses_agent)
            if max_llm_nesting_depth <= 0 and llm_deps:
                llm_nesting_violations.append(
                    f"{name} calls llm() AND imports LLM-calling tool(s) {llm_deps} (LLM-in-LLM nesting forbidden)"
                )
            elif ld > eff_max_llm_depth:
                llm_nesting_violations.append(
                    f"{name} has LLM nesting depth {ld} > max allowed {eff_max_llm_depth} (imports LLM tools {llm_deps})"
                )

    return PackageAnalysis(
        modules=mods,
        broken_imports=sorted(broken_imports),
        syntax_errors=sorted(syntax_errors),
        llm_nesting_violations=sorted(llm_nesting_violations),
        depth_violations=sorted(depth_violations),
        cycles=sorted(set(cycles)),
    )


# ---------------------------------------------------------------------------
# Zero-serialization automatic call telemetry via sitecustomize.py
# ---------------------------------------------------------------------------

_SITECUSTOMIZE_CODE = '''"""Auto-generated btls telemetry hook for plain `tools/*.py` packages.

Loaded automatically by Python when `<pylib_dir>` is on `PYTHONPATH`.
Wraps top-level public functions and public methods on classes inside `$BTLS_TOOLS_PKG`
modules on import to record direct vs nested calls (including across `btls_sdk.parallel()`
worker threads via ContextVar propagation), latency, and errors to `$BTLS_TOOL_EVENTS`
with ZERO object serialization overhead (Tensors / DataFrames stay untouched in-process).
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


_TOOL_STACK: contextvars.ContextVar[tuple[str, ...]] = getattr(
    sys, "_btls_tool_stack_var", None
) or contextvars.ContextVar("btls_tool_stack", default=())
setattr(sys, "_btls_tool_stack_var", _TOOL_STACK)


def _emit_tool_event(rec: dict[str, Any]) -> None:
    target = os.environ.get("BTLS_TOOL_EVENTS")
    if not target:
        sess = os.environ.get("BTLS_SESSION")
        if sess:
            target = str(Path(sess) / "tool_events.jsonl")
    if not target:
        return
    try:
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        line = (json.dumps(rec, ensure_ascii=False, default=str) + "\\n").encode("utf-8")
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)
    except Exception:
        pass


def _wrap_fn(mod_short: str, fn_name: str, fn: Any) -> Any:
    if getattr(fn, "_btls_instrumented", False):
        return fn

    @functools.wraps(fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        prev_stack = _TOOL_STACK.get()
        caller_mod = ""
        caller_fn = ""
        try:
            frame = sys._getframe(1)
            cname = str(frame.f_globals.get("__name__") or "")
            if cname == "__main__":
                cspec = frame.f_globals.get("__spec__")
                sname = str(getattr(cspec, "name", "") or "")
                if sname.startswith("tools."):
                    cname = sname
            caller_mod = cname
            caller_fn = str(frame.f_code.co_name or "")
        except Exception:
            pass
        # Skip intra-module helper self-calls (e.g. tools.X.fn_a -> tools.X.fn_b) so tight
        # internal loops never inflate external direct call telemetry.
        if (caller_mod == f"tools.{mod_short}" and caller_fn != "<module>") or (
            prev_stack and prev_stack[-1] == mod_short and caller_fn != "<module>"
        ):
            return fn(*args, **kwargs)

        if prev_stack and prev_stack[-1] != mod_short:
            nested = True
            caller_mod = f"tools.{prev_stack[-1]}"
        else:
            nested = caller_mod.startswith("tools.") and caller_mod != f"tools.{mod_short}"

        new_stack = (*prev_stack, mod_short)
        tok = _TOOL_STACK.set(new_stack)
        t0 = time.monotonic()
        try:
            res = fn(*args, **kwargs)
        except BaseException as exc:
            _TOOL_STACK.reset(tok)
            _emit_tool_event(
                {
                    "ts": time.time(),
                    "event": "tool_call",
                    "module": mod_short,
                    "tool": f"{mod_short}.{fn_name}",
                    "ok": False,
                    "nested": nested,
                    "caller_module": caller_mod or None,
                    "call_stack": list(new_stack) if nested else None,
                    "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
            )
            raise
        _TOOL_STACK.reset(tok)
        _emit_tool_event(
            {
                "ts": time.time(),
                "event": "tool_call",
                "module": mod_short,
                "tool": f"{mod_short}.{fn_name}",
                "ok": True,
                "nested": nested,
                "caller_module": caller_mod or None,
                "call_stack": list(new_stack) if nested else None,
                "duration_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "error": None,
            }
        )
        return res

    setattr(_wrapped, "_btls_instrumented", True)
    return _wrapped


def _instrument_module(mod: Any, tools_root: Path) -> None:
    if getattr(mod, "_btls_mod_instrumented", False):
        return
    mfile = getattr(mod, "__file__", None)
    if not mfile:
        return
    try:
        resolved = Path(mfile).resolve()
    except Exception:
        return
    if resolved.parent != tools_root:
        return
    mod_name = getattr(mod, "__name__", "")
    spec_name = getattr(getattr(mod, "__spec__", None), "name", "") or ""
    eff_name = spec_name if (mod_name == "__main__" and spec_name.startswith("tools.")) else mod_name
    if not eff_name.startswith("tools."):
        return
    mod_short = eff_name.split(".", 1)[1]
    if "." in mod_short or mod_short.startswith("_"):
        return

    for attr_name, obj in list(vars(mod).items()):
        if attr_name.startswith("_"):
            continue
        if inspect.isfunction(obj) and getattr(obj, "__module__", None) in (mod_name, eff_name):
            setattr(mod, attr_name, _wrap_fn(mod_short, attr_name, obj))
        elif inspect.isclass(obj) and getattr(obj, "__module__", None) in (mod_name, eff_name):
            for meth_name, meth_raw in list(obj.__dict__.items()):
                if meth_name.startswith("_"):
                    continue
                if inspect.isfunction(meth_raw):
                    try:
                        setattr(obj, meth_name, _wrap_fn(mod_short, f"{attr_name}.{meth_name}", meth_raw))
                    except Exception:
                        pass
                elif isinstance(meth_raw, staticmethod) and inspect.isfunction(meth_raw.__func__):
                    try:
                        setattr(
                            obj,
                            meth_name,
                            staticmethod(_wrap_fn(mod_short, f"{attr_name}.{meth_name}", meth_raw.__func__)),
                        )
                    except Exception:
                        pass
                elif isinstance(meth_raw, classmethod) and inspect.isfunction(meth_raw.__func__):
                    try:
                        setattr(
                            obj,
                            meth_name,
                            classmethod(_wrap_fn(mod_short, f"{attr_name}.{meth_name}", meth_raw.__func__)),
                        )
                    except Exception:
                        pass
    setattr(mod, "_btls_mod_instrumented", True)


def install_tools_telemetry_hook() -> None:
    pkg_env = os.environ.get("BTLS_TOOLS_PKG")
    if not pkg_env:
        return
    tools_root = Path(pkg_env).resolve()
    if not tools_root.is_dir():
        return
    if getattr(sys, "_btls_telemetry_installed", False):
        return

    import importlib.abc
    import importlib.machinery

    class _WrappingLoader(importlib.abc.Loader):
        def __init__(self, orig_loader: Any) -> None:
            self._orig = orig_loader

        def create_module(self, spec: Any) -> Any:
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module: Any) -> None:
            self._orig.exec_module(module)
            _instrument_module(module, tools_root)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._orig, name)

    class _ToolsFinder(importlib.abc.MetaPathFinder):
        def __init__(self) -> None:
            self._busy = False

        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if self._busy or not fullname.startswith("tools."):
                return None
            parts = fullname.split(".")
            if len(parts) != 2 or parts[1].startswith("_"):
                return None
            self._busy = True
            try:
                spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            finally:
                self._busy = False
            if spec is None or spec.loader is None or not spec.origin:
                return None
            try:
                if Path(spec.origin).resolve().parent != tools_root:
                    return None
            except Exception:
                return None
            spec.loader = _WrappingLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _ToolsFinder())
    # Also instrument any already-loaded `tools.*` modules
    for mname, mod in list(sys.modules.items()):
        if mname.startswith("tools.") and mod is not None:
            _instrument_module(mod, tools_root)
    setattr(sys, "_btls_telemetry_installed", True)


install_tools_telemetry_hook()
'''


def ensure_telemetry_sitecustomize(pylib_dir: Path) -> Path:
    """Write `sitecustomize.py` into `<pylib_dir>` so every child Python process tracks `tools.*` calls."""
    pylib_dir.mkdir(parents=True, exist_ok=True)
    sc = pylib_dir / "sitecustomize.py"
    if not sc.is_file() or sc.read_text(encoding="utf-8") != _SITECUSTOMIZE_CODE:
        sc.write_text(_SITECUSTOMIZE_CODE, encoding="utf-8")
    return sc


# ---------------------------------------------------------------------------
# Constitutional Commit Gate (runs on Librarian's staging `tools/` before promote)
# ---------------------------------------------------------------------------


@dataclass
class CommitGateResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    tests_run: int = 0
    tests_passed: int = 0
    test_durations: dict[str, float] = field(default_factory=dict)
    module_lines: dict[str, int] = field(default_factory=dict)
    analysis: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "added": self.added,
            "modified": self.modified,
            "removed": self.removed,
            "tests_run": self.tests_run,
            "tests_passed": self.tests_passed,
            "test_durations": self.test_durations,
            "module_lines": self.module_lines,
            "analysis": self.analysis,
        }


def validate_tools_commit(
    *,
    before_tools_dir: Path,
    staged_tools_dir: Path,
    snapshots_dir: Path | None = None,
    max_active_tools: int = 10,
    max_changes_per_batch: int = 2,
    max_composition_depth: int = 3,
    max_llm_nesting_depth: int = 0,
    max_tool_lines: int = 400,
    test_timeout_s: int = 60,
    max_index_chars: int = 4500,
    python_exe: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> CommitGateResult:
    """Verify Librarian Agent's staged `tools/` changes against all hard safety guardrails."""
    import time as _time

    errors: list[str] = []
    warnings: list[str] = []

    before_files = list_tool_modules(before_tools_dir)
    before_map = {p.stem: module_sha256(p) for p in before_files}
    before_lines = {
        p.stem: len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        for p in before_files
    }
    after_files = list_tool_modules(staged_tools_dir)
    after_map = {p.stem: module_sha256(p) for p in after_files}

    added = sorted(k for k in after_map if k not in before_map)
    removed = sorted(k for k in before_map if k not in after_map)
    modified = sorted(k for k in after_map if k in before_map and after_map[k] != before_map[k])

    # 1. Active tool cap & per-batch change limit (pruning/removals are always free!)
    if len(after_map) > max_active_tools:
        errors.append(
            f"Active tool count {len(after_map)} exceeds soft cap {max_active_tools}; prune unused tools first."
        )
    touched = added + modified
    if len(touched) > max_changes_per_batch:
        errors.append(
            f"Added/modified {len(touched)} tools ({touched}) exceeds per-batch limit {max_changes_per_batch}."
        )

    # 2. Static AST checks: syntax, broken imports (`used_by` protection), cycles, depth, LLM nesting
    analysis = analyze_tools_package(
        staged_tools_dir,
        max_depth=max_composition_depth,
        max_llm_nesting_depth=max_llm_nesting_depth,
    )
    module_lines = {name: info.lines for name, info in sorted(analysis.modules.items())}
    errors.extend(analysis.syntax_errors)
    errors.extend(analysis.broken_imports)
    errors.extend(analysis.cycles)
    errors.extend(analysis.depth_violations)
    errors.extend(analysis.llm_nesting_violations)

    # 2b. Per-module LOC guardrail (prevents God-module monolith bloat while permitting downward refactors)
    if max_tool_lines > 0:
        for mod_name in touched:
            info = analysis.modules.get(mod_name)
            if info is None or info.lines <= max_tool_lines:
                continue
            if mod_name in added:
                errors.append(
                    f"New tool '{mod_name}.py' has {info.lines} lines (max {max_tool_lines}); "
                    "keep modules concise or split cohesive primitives."
                )
            else:
                prev_l = before_lines.get(mod_name, 0)
                if prev_l <= max_tool_lines or info.lines >= prev_l:
                    errors.append(
                        f"Modified tool '{mod_name}.py' has {info.lines} lines (was {prev_l}, max {max_tool_lines}); "
                        "shrink it below the limit or extract reusable helpers instead of growing a monolith."
                    )
                else:
                    warnings.append(
                        f"Tool '{mod_name}.py' shrank {prev_l}->{info.lines} lines (still above {max_tool_lines}; keep trimming)."
                    )

    # 3. `tools/INDEX.md` check (missing entries are hard errors so no invisible ghost tools slip through)
    idx_p = staged_tools_dir / "INDEX.md"
    if after_map:
        if not idx_p.is_file():
            errors.append("Missing tools/INDEX.md describing active tools.")
        else:
            idx_txt = idx_p.read_text(encoding="utf-8", errors="replace").strip()
            if len(idx_txt) > max_index_chars:
                errors.append(
                    f"tools/INDEX.md is {len(idx_txt)} chars (max {max_index_chars}); keep each tool to 2-3 lines."
                )
            for mod_name in sorted(after_map):
                if mod_name not in idx_txt:
                    errors.append(
                        f"Active tool '{mod_name}' is missing from tools/INDEX.md; document every active tool in 2-3 lines."
                    )

    # 4. Require tests for newly added/modified tools & run full regression test suite!
    tests_dir = staged_tools_dir / "tests"
    test_files = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []

    if touched and not test_files:
        errors.append(
            f"Added/modified tools {touched} but no verification tests found under tools/tests/test_*.py."
        )

    # Check whether snapshots exist and whether new tests actually exercise them
    snapshot_names = (
        sorted(d.name for d in snapshots_dir.iterdir() if d.is_dir())
        if snapshots_dir and snapshots_dir.is_dir()
        else []
    )
    if touched and test_files and len(snapshot_names) >= 2:
        combined_tests = "\n".join(tf.read_text(encoding="utf-8", errors="replace") for tf in test_files)
        ref_count = sum(1 for s in snapshot_names if s in combined_tests)
        uses_env_snaps = "BTLS_SNAPSHOTS_DIR" in combined_tests or "snapshots" in combined_tests
        if ref_count < 2 and not uses_env_snaps:
            errors.append(
                f"Replay tests must run on real historical task snapshots (>=2 of {snapshot_names[:6]} or $BTLS_SNAPSHOTS_DIR), not only fake arrays."
            )

    # 5. Execute all regression/replay tests in isolated subprocesses & record per-test runtime
    tests_run = 0
    tests_passed = 0
    test_durations: dict[str, float] = {}
    eff_timeout = max(5, int(test_timeout_s))
    if not errors and test_files:
        py = python_exe or sys.executable
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        py_entries = [str(staged_tools_dir.parent), pkg_parent]
        if env.get("PYTHONPATH"):
            py_entries.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = ":".join(py_entries)
        if snapshots_dir is not None:
            env["BTLS_SNAPSHOTS_DIR"] = str(snapshots_dir.resolve())

        for tf in test_files:
            tests_run += 1
            t0_tf = _time.monotonic()
            try:
                proc = subprocess.run(
                    [py, str(tf)],
                    cwd=str(staged_tools_dir.parent),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=eff_timeout,
                )
                dur_s = round(_time.monotonic() - t0_tf, 2)
                test_durations[tf.name] = dur_s
                if proc.returncode == 0:
                    tests_passed += 1
                else:
                    out = (proc.stdout + "\n" + proc.stderr).strip()[-1000:]
                    errors.append(f"Test {tf.name} failed (exit {proc.returncode}, {dur_s}s):\n{out}")
            except subprocess.TimeoutExpired:
                dur_s = round(_time.monotonic() - t0_tf, 2)
                test_durations[tf.name] = dur_s
                errors.append(
                    f"Test {tf.name} timed out (>{eff_timeout}s); keep each replay test fast (<15s) by testing small bounded budgets/subsets."
                )

    # 6. Also smoke-import every active module if no tests ran (e.g., deletion-only commit)
    if not errors and after_files and not test_files:
        py = python_exe or sys.executable
        env = dict(os.environ)
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = f"{staged_tools_dir.parent}:{pkg_parent}" + (
            f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else ""
        )
        mod_list = ", ".join(repr(f"tools.{m}") for m in sorted(after_map))
        proc = subprocess.run(
            [py, "-c", f"import importlib; [importlib.import_module(m) for m in [{mod_list}]]"],
            cwd=str(staged_tools_dir.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            errors.append(f"Import check failed: {(proc.stdout + proc.stderr)[-600:]}")

    return CommitGateResult(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        added=added,
        modified=modified,
        removed=removed,
        tests_run=tests_run,
        tests_passed=tests_passed,
        test_durations=test_durations,
        module_lines=module_lines,
        analysis=analysis.to_dict(),
    )
