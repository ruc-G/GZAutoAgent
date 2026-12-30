"""File-locked hierarchical tree ledger for self-orchestrated workflows & programmatic ops.

Tracks agent runs, stateless `btls_sdk.llm()` operator calls, and bridged `btls_tools`
invocations under a single shared cost/time/depth boundary.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass
class TreeSummary:
    tree_cost_usd: float
    total_runs: int
    running_children: int
    done_children: int
    failed_children: int
    llm_ops_count: int = 0
    llm_ops_input_tokens: int = 0
    llm_ops_cached_input_tokens: int = 0
    llm_ops_output_tokens: int = 0
    llm_ops_cost_usd: float = 0.0
    tool_calls_count: int = 0


def _empty_ledger() -> dict[str, Any]:
    return {
        "version": 2,
        "created_at": time.time(),
        "runs": {},
        "llm_ops": {
            "count": 0,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "cache_write_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "by_caller": {},
            "by_tool": {},
        },
        "tool_calls": {
            "count": 0,
            "errors": 0,
            "by_tool": {},
        },
    }


def _normalize_ledger(data: Any) -> dict[str, Any]:
    base = _empty_ledger()
    if not isinstance(data, dict):
        return base
    if isinstance(data.get("runs"), dict):
        base["runs"] = data["runs"]
    if isinstance(data.get("llm_ops"), dict):
        base["llm_ops"].update(data["llm_ops"])
        if not isinstance(base["llm_ops"].get("by_caller"), dict):
            base["llm_ops"]["by_caller"] = {}
        if not isinstance(base["llm_ops"].get("by_tool"), dict):
            base["llm_ops"]["by_tool"] = {}
    if isinstance(data.get("tool_calls"), dict):
        base["tool_calls"].update(data["tool_calls"])
        if not isinstance(base["tool_calls"].get("by_tool"), dict):
            base["tool_calls"]["by_tool"] = {}
    if "created_at" in data:
        base["created_at"] = data["created_at"]
    return base


class TreeLedger:
    """Concurrency-safe JSON ledger shared across a root run, child runs, and programmatic ops."""

    def __init__(self, tree_dir: Path) -> None:
        self.tree_dir = tree_dir
        self.ledger_path = tree_dir / "ledger.json"
        self.lock_path = tree_dir / ".ledger.lock"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        self.tree_dir.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                yield data
                self._write_unlocked(data)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.ledger_path.is_file():
            return _empty_ledger()
        try:
            parsed = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            return _normalize_ledger(parsed)
        except Exception:
            return _empty_ledger()

    def _write_unlocked(self, data: dict[str, Any]) -> None:
        raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".ledger.", dir=str(self.tree_dir))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
            os.replace(tmp_name, self.ledger_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def snapshot(self) -> dict[str, Any]:
        self.tree_dir.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_SH)
            try:
                return self._read_unlocked()
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def allocate_run_id(self, *, parent_run_id: str | None, name: str | None) -> str:
        """Atomically allocate a unique readable run_id inside the tree."""
        with self._locked() as data:
            runs = data["runs"]
            if parent_run_id is None and not runs:
                base = name or "root"
                candidate = base
            else:
                base = name or f"{parent_run_id or 'run'}.c"
                candidate = base
            if candidate not in runs:
                runs[candidate] = {"run_id": candidate, "status": "initializing"}
                return candidate
            suffix = 1
            while f"{base}-{suffix}" in runs:
                suffix += 1
            candidate = f"{base}-{suffix}"
            runs[candidate] = {"run_id": candidate, "status": "initializing"}
            return candidate

    def register_run(
        self,
        *,
        run_id: str,
        parent_run_id: str | None,
        name: str | None,
        depth: int,
        model: str,
        provider: str,
        workdir: str,
        session_dir: str,
        prompt_preview: str,
        out_path: str | None = None,
    ) -> None:
        now = time.time()
        with self._locked() as data:
            data["runs"][run_id] = {
                "run_id": run_id,
                "parent_run_id": parent_run_id,
                "name": name,
                "depth": depth,
                "model": model,
                "provider": provider,
                "workdir": workdir,
                "session_dir": session_dir,
                "out_path": out_path,
                "prompt_preview": prompt_preview[:240],
                "pid": os.getpid(),
                "status": "running",
                "started_at": now,
                "finished_at": None,
                "updated_at": now,
                "turns": 0,
                "transcript_edits": 0,
                "context_tokens": 0,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "error": None,
                "result_preview": None,
            }

    def record_turn(
        self,
        *,
        run_id: str,
        turns: int,
        transcript_edits: int,
        context_tokens: int,
        input_tokens: int,
        cached_input_tokens: int,
        cache_write_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ) -> None:
        with self._locked() as data:
            entry = data["runs"].get(run_id)
            if not entry:
                return
            entry["turns"] = turns
            entry["transcript_edits"] = transcript_edits
            entry["context_tokens"] = context_tokens
            entry["input_tokens"] = input_tokens
            entry["cached_input_tokens"] = cached_input_tokens
            entry["cache_write_tokens"] = cache_write_tokens
            entry["output_tokens"] = output_tokens
            entry["cost_usd"] = round(cost_usd, 8)
            entry["updated_at"] = time.time()

    def record_llm_op(
        self,
        *,
        caller_run_id: str,
        model: str,
        input_tokens: int,
        cached_input_tokens: int,
        cache_write_tokens: int,
        output_tokens: int,
        cost_usd: float,
        caller_tool: str | None = None,
        caller_tool_stack: list[str] | None = None,
    ) -> None:
        """Record a stateless `btls_sdk.llm()` operator call into the shared tree budget."""
        with self._locked() as data:
            ops = data["llm_ops"]
            ops["count"] = int(ops.get("count") or 0) + 1
            ops["input_tokens"] = int(ops.get("input_tokens") or 0) + input_tokens
            ops["cached_input_tokens"] = int(ops.get("cached_input_tokens") or 0) + cached_input_tokens
            ops["cache_write_tokens"] = int(ops.get("cache_write_tokens") or 0) + cache_write_tokens
            ops["output_tokens"] = int(ops.get("output_tokens") or 0) + output_tokens
            ops["cost_usd"] = round(float(ops.get("cost_usd") or 0.0) + cost_usd, 8)
            by_caller = ops.setdefault("by_caller", {})
            c = by_caller.setdefault(
                caller_run_id,
                {"count": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "models": {}},
            )
            c["count"] += 1
            c["input_tokens"] += input_tokens
            c["output_tokens"] += output_tokens
            c["cost_usd"] = round(float(c["cost_usd"]) + cost_usd, 8)
            c["models"][model] = int(c["models"].get(model, 0)) + 1

            stack = [str(s) for s in (caller_tool_stack or []) if s]
            tool_mod = str(caller_tool or (stack[-1] if stack else "")).strip()
            if tool_mod:
                unique_chain = list(dict.fromkeys(stack)) if stack else [tool_mod]
                depth = len(unique_chain)
                by_tool = ops.setdefault("by_tool", {})
                t = by_tool.setdefault(
                    tool_mod,
                    {
                        "count": 0,
                        "nested_count": 0,
                        "max_stack_depth": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_usd": 0.0,
                        "stacks": [],
                    },
                )
                t["count"] += 1
                if depth >= 2:
                    t["nested_count"] += 1
                if depth > int(t.get("max_stack_depth") or 0):
                    t["max_stack_depth"] = depth
                t["input_tokens"] += input_tokens
                t["output_tokens"] += output_tokens
                t["cost_usd"] = round(float(t["cost_usd"]) + cost_usd, 8)
                chain_str = " -> ".join(unique_chain)
                stacks_list = t.setdefault("stacks", [])
                if chain_str not in stacks_list and len(stacks_list) < 12:
                    stacks_list.append(chain_str)

    def record_tool_call(self, *, full_name: str, ok: bool) -> None:
        """Record a bridged `btls_tools` invocation."""
        with self._locked() as data:
            tc = data["tool_calls"]
            tc["count"] = int(tc.get("count") or 0) + 1
            if not ok:
                tc["errors"] = int(tc.get("errors") or 0) + 1
            by_tool = tc.setdefault("by_tool", {})
            by_tool[full_name] = int(by_tool.get(full_name, 0)) + 1

    def finish_run(
        self,
        *,
        run_id: str,
        status: str,
        result_preview: str | None = None,
        error: str | None = None,
    ) -> None:
        now = time.time()
        with self._locked() as data:
            entry = data["runs"].get(run_id)
            if not entry:
                return
            entry["status"] = status
            entry["finished_at"] = now
            entry["updated_at"] = now
            if result_preview is not None:
                entry["result_preview"] = result_preview[:300]
            if error is not None:
                entry["error"] = error[:500]

    @staticmethod
    def _total_tree_cost(data: dict[str, Any]) -> float:
        runs_cost = sum(float(r.get("cost_usd", 0.0)) for r in (data.get("runs") or {}).values())
        ops_cost = float((data.get("llm_ops") or {}).get("cost_usd", 0.0))
        return runs_cost + ops_cost

    def check_boundaries(
        self,
        *,
        run_id: str,
        max_cost_usd: float | None,
        tree_max_cost_usd: float | None,
        deadline_ts: float | None,
    ) -> tuple[str | None, str | None]:
        """Return (status_code, reason) if any host budget boundary is reached."""
        if deadline_ts is not None and time.time() >= deadline_ts:
            return "time_exceeded", "wall-clock deadline reached"
        data = self.snapshot()
        runs = data.get("runs", {})
        self_cost = float(runs.get(run_id, {}).get("cost_usd", 0.0))
        tree_cost = self._total_tree_cost(data)
        if max_cost_usd is not None and self_cost >= max_cost_usd:
            return (
                "budget_exceeded",
                f"run cost ${self_cost:.4f} reached --max-cost ${max_cost_usd:.4f}",
            )
        if tree_max_cost_usd is not None and tree_cost >= tree_max_cost_usd:
            return (
                "budget_exceeded",
                f"tree cost ${tree_cost:.4f} reached tree budget ${tree_max_cost_usd:.4f}",
            )
        return None, None

    def summary_for(self, run_id: str) -> TreeSummary:
        data = self.snapshot()
        runs = data.get("runs", {})
        ops = data.get("llm_ops") or {}
        tc = data.get("tool_calls") or {}
        tree_cost = self._total_tree_cost(data)
        running = done = failed = 0
        for rid, rec in runs.items():
            if rid == run_id:
                continue
            st = rec.get("status")
            if st in ("running", "initializing"):
                running += 1
            elif st == "completed":
                done += 1
            else:
                failed += 1
        return TreeSummary(
            tree_cost_usd=tree_cost,
            total_runs=len(runs),
            running_children=running,
            done_children=done,
            failed_children=failed,
            llm_ops_count=int(ops.get("count") or 0),
            llm_ops_input_tokens=int(ops.get("input_tokens") or 0),
            llm_ops_cached_input_tokens=int(ops.get("cached_input_tokens") or 0),
            llm_ops_output_tokens=int(ops.get("output_tokens") or 0),
            llm_ops_cost_usd=float(ops.get("cost_usd") or 0.0),
            tool_calls_count=int(tc.get("count") or 0),
        )


class EventJournal:
    """Append-only JSONL event log per run for observability and replay."""

    def __init__(self, session_dir: Path) -> None:
        self.path = session_dir / "events.jsonl"

    def emit(self, event_type: str, **fields: Any) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.time(), "event": event_type, **fields}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
