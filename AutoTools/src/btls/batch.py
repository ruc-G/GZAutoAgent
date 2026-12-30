"""Parallel batch runner with periodic offline tool maintenance and leak-free OOD evaluation (`btls batch`).

Runs hundreds or thousands of JSONL-defined tasks concurrently via `AgentRunner`:
  - Each task runs in an isolated workspace with optional host-side `setup_cmd` and `verify_cmd`
    (supporting `{ws}`, `{ws_q}`, `{hidden_dir}`, `{hidden_dir_q}`, `{task_id}` placeholders).
  - After every batch of `batch_size` tasks, automatically invokes `maintain_tools()` on `--store`.
  - Optionally evaluates strictly held-out OOD tasks every `eval_every` batches using ONLY
    `tools_dir` (never recording held-out tasks into `snapshots/`, `state.json`, or `traces/`),
    appending generalization curve points to `<store>/eval_curve.jsonl`.
  - Supports `--resume` (skips tasks already recorded in `<store>/state.json`) and bounded
    snapshot retention (`max_snapshots`).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import RunConfig, infer_provider, resolve_api_base, resolve_api_key
from .providers import ProviderAdapter
from .store import ToolStore, _read_jsonl, _safe_rmtree, maintain_tools


@dataclass
class BatchTask:
    """One self-contained task specification ingested by `BatchRunner`."""

    task_id: str
    prompt: str
    verify_cmd: str | None = None
    setup_cmd: str | None = None
    workdir: str | None = None
    family: str = "default"
    tier: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, default_index: int = 0) -> "BatchTask":
        tid = str(data.get("task_id") or data.get("id") or f"task_{default_index + 1:04d}").strip()
        prompt = str(data.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"Task '{tid}' is missing a non-empty 'prompt'")
        verify = data.get("verify_cmd") if data.get("verify_cmd") is not None else data.get("verify")
        setup = data.get("setup_cmd") if data.get("setup_cmd") is not None else data.get("setup")
        workdir = data.get("workdir") or data.get("cwd")
        known = {
            "task_id",
            "id",
            "prompt",
            "verify_cmd",
            "verify",
            "setup_cmd",
            "setup",
            "workdir",
            "cwd",
            "family",
            "tier",
            "metadata",
        }
        extra = dict(data.get("metadata") or {})
        for k, v in data.items():
            if k not in known:
                extra[k] = v
        return cls(
            task_id=tid,
            prompt=prompt,
            verify_cmd=str(verify) if verify else None,
            setup_cmd=str(setup) if setup else None,
            workdir=str(workdir) if workdir else None,
            family=str(data.get("family") or "default"),
            tier=int(data.get("tier") or 0),
            metadata=extra,
        )

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "task_id": self.task_id,
            "prompt": self.prompt,
            "family": self.family,
            "tier": self.tier,
        }
        if self.verify_cmd:
            d["verify_cmd"] = self.verify_cmd
        if self.setup_cmd:
            d["setup_cmd"] = self.setup_cmd
        if self.workdir:
            d["workdir"] = self.workdir
        if self.metadata:
            d["metadata"] = self.metadata
        return d


def load_tasks_jsonl(path: Path, *, limit: int | None = None) -> list[BatchTask]:
    """Load `BatchTask` items from a JSONL file (or JSON array file)."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    tasks: list[BatchTask] = []
    if raw.startswith("["):
        arr = json.loads(raw)
        if not isinstance(arr, list):
            raise ValueError(f"Expected JSON list in {path}")
        for idx, item in enumerate(arr):
            if isinstance(item, dict):
                tasks.append(BatchTask.from_dict(item, default_index=idx))
    else:
        for idx, line in enumerate(raw.splitlines()):
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                tasks.append(BatchTask.from_dict(obj, default_index=idx))
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    return tasks


def _expand_task_cmd(cmd: str, *, ws: Path, hidden_dir: Path, task_id: str) -> str:
    """Substitute `{ws}`, `{hidden_dir}`, `{task_id}` (and `*_q` shell-quoted variants) safely."""
    ws_s = str(ws)
    hd_s = str(hidden_dir)
    return (
        cmd.replace("{ws_q}", shlex.quote(ws_s))
        .replace("{hidden_dir_q}", shlex.quote(hd_s))
        .replace("{task_id_q}", shlex.quote(task_id))
        .replace("{ws}", ws_s)
        .replace("{hidden_dir}", hd_s)
        .replace("{task_id}", task_id)
    )


def _read_tool_usage_from_tree(tree_dir: Path, *, active_mods: set[str] | None = None) -> dict[str, dict[str, int]]:
    """Summarize direct vs nested `tools.*` calls from `tool_events.jsonl` (+ CLI fallback from `events.jsonl`)."""
    usage: dict[str, dict[str, int]] = {}
    runs_dir = tree_dir / "runs"
    sdirs = sorted(d for d in runs_dir.iterdir() if d.is_dir()) if runs_dir.is_dir() else [tree_dir]
    cli_hits: dict[str, dict[str, int]] = {}
    for sdir in sdirs:
        for ev in _read_jsonl(sdir / "tool_events.jsonl"):
            if ev.get("event") == "tool_call" and (ev.get("module") or ev.get("tool")):
                m = str(ev.get("module") or str(ev["tool"]).split(".")[0])
                ent = usage.setdefault(m, {"direct": 0, "nested": 0, "failures": 0})
                ent["nested" if ev.get("nested") else "direct"] += 1
                if not ev.get("ok", True):
                    ent["failures"] += 1
        if active_mods:
            for ev in _read_jsonl(sdir / "events.jsonl"):
                if ev.get("event") != "bash":
                    continue
                cmd = str(ev.get("command") or "")
                rc = int(ev.get("exit_code", 0))
                for mod_name in active_mods:
                    if re.search(rf"(?:tools/{re.escape(mod_name)}\.py|python\S*\s+-m\s+tools\.{re.escape(mod_name)}\b)", cmd):
                        st = cli_hits.setdefault(mod_name, {"direct": 0, "nested": 0, "failures": 0})
                        st["direct"] += 1
                        if rc != 0:
                            st["failures"] += 1
    for m, counts in cli_hits.items():
        if m not in usage:
            usage[m] = counts
    return usage


@dataclass
class BatchConfig:
    """Configuration for `BatchRunner` (`btls batch`)."""

    store_dir: Path
    model: str
    provider: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    reasoning_effort: str | None = None
    librarian_model: str | None = None
    librarian_provider: str | None = None
    librarian_api_base: str | None = None
    librarian_api_key: str | None = None
    batch_size: int = 5
    concurrency: int = 4
    max_turns: int = 200
    max_time_s: float | None = 240.0
    heldout_max_time_s: float | None = None
    max_cost_usd: float | None = None
    max_depth: int = 2
    cmd_timeout_s: int = 120
    verify_timeout_s: int = 180
    setup_timeout_s: int = 120
    max_active_tools: int = 16
    max_changes_per_batch: int = 5
    max_composition_depth: int = 4
    max_llm_nesting_depth: int = 3
    max_tool_lines: int = 500
    test_timeout_s: int = 60
    max_snapshots: int = 32
    librarian_max_turns: int = 40
    librarian_max_time_s: float = 300.0
    librarian_max_cost_usd: float | None = None
    eval_every: int = 0
    eval_final: bool = True
    resume: bool = True
    fresh: bool = False
    python_exe: str | None = None
    gpu_ids: list[str] = field(default_factory=list)
    extra_env: dict[str, str] = field(default_factory=dict)
    stream: bool = True
    quiet: bool = False


@dataclass
class BatchSummary:
    store_dir: str
    batches_executed: int
    tasks_executed: int
    tasks_skipped: int
    passed: int
    pass_rate: float
    mean_score: float
    mean_turns: float
    solver_cost_usd: float
    librarian_cost_usd: float
    active_tools: int
    eval_curve: list[dict[str, Any]] = field(default_factory=list)
    maintenance_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "store_dir": self.store_dir,
            "batches_executed": self.batches_executed,
            "tasks_executed": self.tasks_executed,
            "tasks_skipped": self.tasks_skipped,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "mean_score": round(self.mean_score, 4),
            "mean_turns": round(self.mean_turns, 2),
            "solver_cost_usd": round(self.solver_cost_usd, 6),
            "librarian_cost_usd": round(self.librarian_cost_usd, 6),
            "active_tools": self.active_tools,
            "eval_curve": self.eval_curve,
            "maintenance_results": self.maintenance_results,
        }


class BatchRunner:
    """Scale-ready parallel batch engine (hundreds/thousands of tasks + leak-free OOD eval curve).

    Executes batches of `BatchTask` items concurrently via `AgentRunner`, wakes the offline
    Librarian Maintainer Agent after every batch, bounds `snapshots/` disk usage automatically,
    supports `--resume`, and optionally evaluates strictly held-out OOD tasks using ONLY
    `tools_dir` (never recording them into `store/snapshots/` or `state.json`).
    """

    def __init__(
        self,
        config: BatchConfig,
        *,
        solver_adapter_factory: Callable[[BatchTask, bool], ProviderAdapter | None] | None = None,
        librarian_adapter_factory: Callable[[int], ProviderAdapter | None] | None = None,
    ) -> None:
        self.cfg = config
        self._solver_adapter_factory = solver_adapter_factory
        self._librarian_adapter_factory = librarian_adapter_factory
        self._provider = infer_provider(config.model, config.provider)
        self._api_base = resolve_api_base(self._provider, config.api_base)
        self._api_key = resolve_api_key(self._provider, config.api_key)
        self._gpu_pool: queue.Queue[str] | None = None
        if config.gpu_ids:
            q: queue.Queue[str] = queue.Queue()
            for gid in config.gpu_ids:
                q.put(str(gid))
            self._gpu_pool = q

    def _base_extra_env(self) -> dict[str, str]:
        env = dict(self.cfg.extra_env or {})
        if self.cfg.python_exe:
            py_abs = os.path.abspath(self.cfg.python_exe)
            py_bin = str(Path(py_abs).parent)
            prev_path = env.get("PATH") or os.environ.get("PATH", "")
            if py_bin not in prev_path.split(":"):
                env["PATH"] = f"{py_bin}:{prev_path}" if prev_path else py_bin
            prev_prep = env.get("BTLS_PREPEND_PATH", "")
            env["BTLS_PREPEND_PATH"] = f"{py_bin}:{prev_prep}" if prev_prep else py_bin
            env["BTLS_PYTHON"] = py_abs
        return env

    def _log(self, msg: str) -> None:
        if not self.cfg.quiet:
            print(msg, file=sys.stderr, flush=True)

    def _run_one_task(self, task: BatchTask, *, store: ToolStore, is_heldout: bool) -> dict[str, Any]:
        from .agent import AgentRunner

        safe_tid = re.sub(r"[^0-9a-zA-Z_.-]", "_", task.task_id)[:32]
        tmp_base = Path(tempfile.mkdtemp(prefix=f"btls_run_{safe_tid}_"))
        hidden_dir = Path(tempfile.mkdtemp(prefix=f"btls_hd_{safe_tid}_"))
        os.chmod(hidden_dir, 0o700)
        if task.workdir:
            ws = Path(task.workdir).resolve()
            ws.mkdir(parents=True, exist_ok=True)
            tree_dir = tmp_base / "tree"
        else:
            ws = tmp_base
            tree_dir = ws / ".btls" / "tree"
        tree_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        gpu_lease: str | None = None
        if self._gpu_pool is not None:
            gpu_lease = self._gpu_pool.get()
        try:
            task_env = self._base_extra_env()
            if gpu_lease is not None:
                task_env["CUDA_VISIBLE_DEVICES"] = gpu_lease
            if task.setup_cmd:
                scmd = _expand_task_cmd(task.setup_cmd, ws=ws, hidden_dir=hidden_dir, task_id=task.task_id)
                senv = dict(os.environ)
                senv.update(task_env)
                senv["BTLS_TASK_WS"] = str(ws)
                senv["BTLS_TASK_HIDDEN_DIR"] = str(hidden_dir)
                senv["BTLS_TASK_ID"] = task.task_id
                sproc = subprocess.run(
                    ["bash", "-lc", scmd],
                    cwd=str(ws),
                    env=senv,
                    capture_output=True,
                    text=True,
                    timeout=self.cfg.setup_timeout_s,
                )
                if sproc.returncode != 0:
                    err = (sproc.stdout + "\n" + sproc.stderr).strip()[-500:]
                    raise RuntimeError(f"setup_cmd failed (exit {sproc.returncode}): {err}")

            verify_cmd = (
                _expand_task_cmd(task.verify_cmd, ws=ws, hidden_dir=hidden_dir, task_id=task.task_id)
                if task.verify_cmd
                else None
            )

            eff_max_time = (
                self.cfg.heldout_max_time_s
                if (is_heldout and self.cfg.heldout_max_time_s is not None)
                else self.cfg.max_time_s
            )

            # Strictly leak-free separation: held-out OOD tasks mount ONLY `tools_dir` (NEVER `store_dir`!)
            run_cfg = RunConfig(
                model=self.cfg.model,
                provider=self._provider,
                api_base=self._api_base,
                api_key=self._api_key,
                workdir=ws,
                session_dir=tree_dir / "runs" / "root",
                tree_dir=tree_dir,
                run_id="root",
                task_id=task.task_id,
                max_depth=self.cfg.max_depth,
                max_turns=self.cfg.max_turns,
                max_cost_usd=self.cfg.max_cost_usd,
                tree_max_cost_usd=self.cfg.max_cost_usd,
                max_time_s=eff_max_time,
                deadline_ts=(time.time() + eff_max_time) if eff_max_time is not None else None,
                default_cmd_timeout_s=self.cfg.cmd_timeout_s,
                reasoning_effort=self.cfg.reasoning_effort,
                stream=self.cfg.stream,
                store_dir=None if is_heldout else store.root,
                tools_dir=store.tools_dir if is_heldout else None,
                verify_cmd=verify_cmd,
                verify_timeout_s=self.cfg.verify_timeout_s,
                auto_record=not is_heldout,
                max_snapshots=self.cfg.max_snapshots,
                extra_env=task_env,
                quiet=True,
            )
            adapter = self._solver_adapter_factory(task, is_heldout) if self._solver_adapter_factory else None
            res = AgentRunner(run_cfg, adapter=adapter).run(task.prompt)
            elapsed = round(time.monotonic() - t0, 2)

            used: dict[str, Any] = {}
            if res.store_record and isinstance(res.store_record.get("tools_used"), dict):
                used = res.store_record["tools_used"]
            else:
                from .tools_pkg import list_tool_modules
                used = _read_tool_usage_from_tree(
                    tree_dir,
                    active_mods={p.stem for p in list_tool_modules(store.tools_dir)},
                )

            dir_calls = sum(int(v.get("direct", 0)) for v in used.values())
            nest_calls = sum(int(v.get("nested", 0)) for v in used.values())
            passed = bool(res.verified_passed is True) if verify_cmd else (res.status == "completed")
            score = (
                float(res.verified_score)
                if isinstance(res.verified_score, (int, float))
                else (1.0 if passed else 0.0)
            )
            vmetrics = (res.verification or {}).get("metrics") if isinstance(res.verification, dict) else None
            row_out: dict[str, Any] = {
                "task_id": task.task_id,
                "family": task.family,
                "tier": task.tier,
                "is_heldout": is_heldout,
                "status": res.status,
                "passed": passed,
                "score": round(score, 5),
                "turns": res.turns,
                "input_tokens": res.input_tokens,
                "cached_input_tokens": res.cached_input_tokens,
                "output_tokens": res.output_tokens,
                "cost_usd": round(res.tree_cost_usd, 6),
                "elapsed_s": elapsed,
                "tool_direct_calls": dir_calls,
                "tool_nested_calls": nest_calls,
                "tools_used": sorted(used.keys()),
                "llm_ops_count": res.llm_ops_count,
                "llm_ops_input_tokens": res.llm_ops_input_tokens,
                "llm_ops_cached_input_tokens": res.llm_ops_cached_input_tokens,
                "llm_ops_output_tokens": res.llm_ops_output_tokens,
                "llm_ops_cost_usd": round(res.llm_ops_cost_usd, 6),
                "error": res.error,
            }
            if isinstance(vmetrics, dict):
                for mk in ("medal", "raw_metric", "metric_name", "valid_submission", "above_median", "any_medal", "sota", "normalized_score"):
                    if mk in vmetrics:
                        row_out[mk] = vmetrics[mk]
            return row_out
        except Exception as exc:
            return {
                "task_id": task.task_id,
                "family": task.family,
                "tier": task.tier,
                "is_heldout": is_heldout,
                "status": "error",
                "passed": False,
                "score": 0.0,
                "turns": 0,
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "tool_direct_calls": 0,
                "tool_nested_calls": 0,
                "tools_used": [],
                "error": f"{type(exc).__name__}: {exc}"[:400],
            }
        finally:
            if gpu_lease is not None and self._gpu_pool is not None:
                self._gpu_pool.put(gpu_lease)
            _safe_rmtree(tmp_base)
            _safe_rmtree(hidden_dir)

    def _run_batch(self, tasks: list[BatchTask], *, store: ToolStore, is_heldout: bool) -> list[dict[str, Any]]:
        if not tasks:
            return []
        workers = max(1, min(self.cfg.concurrency, len(tasks)))
        order = {t.task_id: idx for idx, t in enumerate(tasks)}
        rows: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(self._run_one_task, t, store=store, is_heldout=is_heldout): t.task_id for t in tasks}
            for fut in concurrent.futures.as_completed(futs):
                row = fut.result()
                rows.append(row)
                tag = "OOD" if is_heldout else "TRN"
                self._log(
                    f"  [{tag}] {row['task_id']:<30} pass={str(row['passed']):<5} "
                    f"score={row['score']:.4f} turns={row['turns']:>2} "
                    f"cost=${row['cost_usd']:.4f} tools={row['tool_direct_calls']}d/{row['tool_nested_calls']}n {row['tools_used']}"
                )
        rows.sort(key=lambda r: order.get(r["task_id"], 0))
        return rows

    def run(
        self,
        tasks: list[BatchTask],
        *,
        heldout_tasks: list[BatchTask] | None = None,
    ) -> BatchSummary:
        store_dir = self.cfg.store_dir.resolve()
        if self.cfg.fresh and store_dir.exists():
            _safe_rmtree(store_dir)
        store_dir.mkdir(parents=True, exist_ok=True)
        store = ToolStore(store_dir)

        done_ids = (
            set(store.snapshot_state().get("tasks", {}).keys())
            if (self.cfg.resume and not self.cfg.fresh)
            else set()
        )
        remaining = [t for t in tasks if t.task_id not in done_ids]
        skipped = len(tasks) - len(remaining)

        eval_curve_path = store_dir / "eval_curve.jsonl"
        task_log_path = store_dir / "task_log.jsonl"
        heldout = list(heldout_tasks or [])
        eval_curve = _read_jsonl(eval_curve_path)
        evaluated_batches = {int(p.get("batch", -1)) for p in eval_curve}

        solver_cost = 0.0
        librarian_cost = 0.0
        all_train_rows: list[dict[str, Any]] = []
        maint_records: list[dict[str, Any]] = []
        batches_executed = 0

        def _is_total_outage(batch_rows: list[dict[str, Any]]) -> bool:
            return bool(batch_rows) and all(
                r.get("status") in ("failed", "error")
                and float(r.get("cost_usd") or 0.0) == 0.0
                and int(r.get("output_tokens") or 0) == 0
                for r in batch_rows
            )

        def _eval_checkpoint(batch_num: int) -> None:
            nonlocal solver_cost
            if not heldout or batch_num in evaluated_batches:
                return
            st = store.status_summary()
            self._log(
                f"\n*** [OOD Checkpoint @ Batch {batch_num}] Evaluating {len(heldout)} held-out tasks "
                f"(active_tools={st['active_tools']}) ***"
            )
            ood_rows = self._run_batch(heldout, store=store, is_heldout=True)
            if _is_total_outage(ood_rows):
                sample_err = ood_rows[0].get("error") or "unknown API/network error"
                raise RuntimeError(
                    f"API/network outage during OOD Checkpoint @ Batch {batch_num} ({sample_err}); "
                    "aborting cleanly without writing corrupt eval_curve points. Re-run with --resume once API recovers."
                )
            n = max(1, len(ood_rows))
            ood_cost = sum(r["cost_usd"] for r in ood_rows)
            solver_cost += ood_cost
            point = {
                "batch": batch_num,
                "tool_version": int(st.get("batches_completed") or 0),
                "total_tasks": int(st.get("total_tasks") or 0),
                "ts": time.time(),
                "active_tools": st["active_tools"],
                "active_tool_names": [t["module"] for t in st.get("tools") or []],
                "n_ood": len(ood_rows),
                "pass_rate": round(sum(1 for r in ood_rows if r["passed"]) / n, 4),
                "mean_score": round(sum(r["score"] for r in ood_rows) / n, 4),
                "mean_turns": round(sum(r["turns"] for r in ood_rows) / n, 2),
                "mean_elapsed_s": round(sum(float(r.get("elapsed_s") or 0.0) for r in ood_rows) / n, 2),
                "total_elapsed_s": round(sum(float(r.get("elapsed_s") or 0.0) for r in ood_rows), 2),
                "mean_cost_usd": round(ood_cost / n, 6),
                "total_input_tokens": sum(int(r.get("input_tokens") or 0) for r in ood_rows),
                "total_cached_tokens": sum(int(r.get("cached_input_tokens") or 0) for r in ood_rows),
                "total_output_tokens": sum(int(r.get("output_tokens") or 0) for r in ood_rows),
                "total_llm_ops_count": sum(int(r.get("llm_ops_count") or 0) for r in ood_rows),
                "total_llm_ops_input_tokens": sum(int(r.get("llm_ops_input_tokens") or 0) for r in ood_rows),
                "total_llm_ops_cached_tokens": sum(int(r.get("llm_ops_cached_input_tokens") or 0) for r in ood_rows),
                "total_llm_ops_output_tokens": sum(int(r.get("llm_ops_output_tokens") or 0) for r in ood_rows),
                "total_llm_ops_cost_usd": round(sum(float(r.get("llm_ops_cost_usd") or 0.0) for r in ood_rows), 6),
                "tool_adoption_rate": round(sum(1 for r in ood_rows if r["tool_direct_calls"] > 0) / n, 4),
                "per_task": [
                    {
                        "task_id": r["task_id"],
                        "passed": r["passed"],
                        "score": r["score"],
                        "medal": r.get("medal"),
                        "raw_metric": r.get("raw_metric"),
                        "valid_submission": r.get("valid_submission"),
                        "turns": r["turns"],
                        "elapsed_s": r["elapsed_s"],
                        "input_tokens": r.get("input_tokens", 0),
                        "cached_input_tokens": r.get("cached_input_tokens", 0),
                        "output_tokens": r.get("output_tokens", 0),
                        "llm_ops_count": r.get("llm_ops_count", 0),
                        "llm_ops_input_tokens": r.get("llm_ops_input_tokens", 0),
                        "llm_ops_output_tokens": r.get("llm_ops_output_tokens", 0),
                        "llm_ops_cost_usd": r.get("llm_ops_cost_usd", 0.0),
                        "cost_usd": r["cost_usd"],
                        "tools_used": r["tools_used"],
                    }
                    for r in ood_rows
                ],
            }
            if any("medal" in r for r in ood_rows):
                point["valid_rate"] = round(sum(1 for r in ood_rows if r.get("valid_submission")) / n, 4)
                point["above_median_rate"] = round(sum(1 for r in ood_rows if r.get("above_median")) / n, 4)
                point["any_medal_rate"] = round(sum(1 for r in ood_rows if r.get("any_medal")) / n, 4)
                mcounts: dict[str, int] = {}
                for r in ood_rows:
                    mk = str(r.get("medal") or "none")
                    mcounts[mk] = mcounts.get(mk, 0) + 1
                point["medal_counts"] = mcounts
            with open(eval_curve_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(point, ensure_ascii=False) + "\n")
            eval_curve.append(point)
            evaluated_batches.add(batch_num)
            self._log(
                f"*** [OOD @ Batch {batch_num}] pass={point['pass_rate']*100:.1f}% "
                f"score={point['mean_score']:.4f} turns={point['mean_turns']:.1f} "
                f"tool_adoption={point['tool_adoption_rate']*100:.1f}% ***"
            )

        # Baseline Batch 0 OOD evaluation before any tools exist
        if heldout and self.cfg.eval_every > 0 and 0 not in evaluated_batches:
            _eval_checkpoint(0)

        batch_size = max(1, self.cfg.batch_size)
        last_batch_cycle = skipped // batch_size

        # If resuming right on a completed eval_every boundary whose OOD checkpoint was missed (e.g., outage), run it first!
        if heldout and self.cfg.eval_every > 0 and last_batch_cycle > 0 and last_batch_cycle % self.cfg.eval_every == 0:
            _eval_checkpoint(last_batch_cycle)

        for offset in range(0, len(remaining), batch_size):
            batch_tasks = remaining[offset : offset + batch_size]
            cur_batch = (skipped + offset) // batch_size + 1
            batches_executed += 1
            self._log(
                f"\n==================== Batch #{cur_batch} ({len(batch_tasks)} tasks, "
                f"progress={skipped + offset}/{len(tasks)}) ===================="
            )
            rows = self._run_batch(batch_tasks, store=store, is_heldout=False)
            if _is_total_outage(rows):
                sample_err = rows[0].get("error") or "unknown API/network error"
                raise RuntimeError(
                    f"API/network outage during Batch #{cur_batch} ({sample_err}); "
                    "aborting cleanly without poisoning store state. Re-run with --resume once API recovers."
                )
            all_train_rows.extend(rows)
            solver_cost += sum(r["cost_usd"] for r in rows)
            with open(task_log_path, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps({"batch": cur_batch, **r}, ensure_ascii=False) + "\n")

            n = max(1, len(rows))
            b_pass = sum(1 for r in rows if r["passed"]) / n
            b_score = sum(r["score"] for r in rows) / n
            b_turns = sum(r["turns"] for r in rows) / n
            b_adopt = sum(1 for r in rows if r["tool_direct_calls"] > 0) / n
            self._log(
                f"--- Batch #{cur_batch}: pass={b_pass*100:.1f}% score={b_score:.4f} "
                f"turns={b_turns:.1f} tool_adoption={b_adopt*100:.1f}% ---"
            )

            lib_adapter = self._librarian_adapter_factory(cur_batch) if self._librarian_adapter_factory else None
            lib_env = self._base_extra_env()
            if self.cfg.gpu_ids:
                lib_env.setdefault("CUDA_VISIBLE_DEVICES", str(self.cfg.gpu_ids[0]))
            mres = maintain_tools(
                store_dir,
                model=self.cfg.librarian_model or self.cfg.model,
                provider=self.cfg.librarian_provider or self._provider,
                api_base=self.cfg.librarian_api_base or self._api_base,
                api_key=self.cfg.librarian_api_key or self._api_key,
                max_active_tools=self.cfg.max_active_tools,
                max_changes_per_batch=self.cfg.max_changes_per_batch,
                max_composition_depth=self.cfg.max_composition_depth,
                max_llm_nesting_depth=self.cfg.max_llm_nesting_depth,
                max_tool_lines=self.cfg.max_tool_lines,
                test_timeout_s=self.cfg.test_timeout_s,
                max_turns=self.cfg.librarian_max_turns,
                max_time_s=self.cfg.librarian_max_time_s,
                max_cost_usd=self.cfg.librarian_max_cost_usd,
                python_exe=self.cfg.python_exe,
                extra_env=lib_env,
                adapter=lib_adapter,
                quiet=self.cfg.quiet,
            )
            librarian_cost += mres.librarian_cost_usd
            maint_records.append(mres.to_dict())
            last_batch_cycle = cur_batch
            self._log(
                f"=== Librarian batch #{cur_batch} (v{mres.batch_num}): committed={mres.committed} "
                f"+{mres.gate.added} ~{mres.gate.modified} -{mres.gate.removed} "
                f"tests={mres.gate.tests_passed}/{mres.gate.tests_run} cost=${mres.librarian_cost_usd:.4f} ==="
            )

            if heldout and self.cfg.eval_every > 0 and cur_batch % self.cfg.eval_every == 0:
                _eval_checkpoint(cur_batch)

        if heldout and self.cfg.eval_every > 0 and self.cfg.eval_final and batches_executed > 0:
            _eval_checkpoint(last_batch_cycle)

        st_end = store.status_summary()
        n_exec = len(all_train_rows)
        n_pass = sum(1 for r in all_train_rows if r["passed"])
        return BatchSummary(
            store_dir=str(store_dir),
            batches_executed=batches_executed,
            tasks_executed=n_exec,
            tasks_skipped=skipped,
            passed=n_pass,
            pass_rate=(n_pass / n_exec) if n_exec else 0.0,
            mean_score=(sum(r["score"] for r in all_train_rows) / n_exec) if n_exec else 0.0,
            mean_turns=(sum(r["turns"] for r in all_train_rows) / n_exec) if n_exec else 0.0,
            solver_cost_usd=solver_cost,
            librarian_cost_usd=librarian_cost,
            active_tools=int(st_end["active_tools"]),
            eval_curve=eval_curve,
            maintenance_results=maint_records,
        )
