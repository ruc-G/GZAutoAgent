"""ToolStore: Persistent Tool/Trace/Snapshot Store, Telemetry Ledger, and Offline Maintainer Agent.

Architecture:
  - Online Solving Agent (`btls run --store <dir>`) solves tasks using `bash` + plain Python
    imports from `<store>/tools/` (seeing concise `tools/INDEX.md`). All calls to `tools.*`
    are auto-instrumented via `sitecustomize.py` (direct vs nested calls, latency, errors).
  - Offline Librarian Maintainer Agent (`btls maintain --store <dir>`) wakes after every
    batch of K tasks (e.g., 3-5 tasks). It receives:
      1. `BATCH_DIGEST.md` (scores, turns, stuck/error segments, read-only workspace snapshot paths)
      2. `TOOL_TELEMETRY.md` + `telemetry.json` (direct/nested uses, error rate, unused batches,
         static `used_by` dependency protection, `uses_llm`, composition depth)
      3. An isolated staging copy of `tools/`
  - Before promoting staged edits to live `tools/`, the host runs `validate_tools_commit()`
    (no broken `used_by` imports, no `llm()`-in-`llm()` nesting, max depth <= 3, change budget &
    active cap, concise `INDEX.md`, and full real-workspace replay tests).
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .config import RunConfig, infer_provider, resolve_api_base, resolve_api_key
from .providers import ProviderAdapter
from .tools_pkg import (
    CommitGateResult,
    analyze_tools_package,
    ensure_tools_package_skeleton,
    list_tool_modules,
    validate_tools_commit,
)
from .traces import TraceArchive


_SNAPSHOT_IGNORED = frozenset(
    {".btls", ".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules", "catboost_info"}
)

_LOCK_MAP_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}


def _thread_lock_for(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCK_MAP_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out.append(obj)
        except Exception:
            continue
    return out


def _safe_rmtree(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        try:
            path.unlink()
        except OSError:
            pass
        return

    def _on_err(func: Any, p: str, _exc: Any) -> None:
        try:
            if not os.path.islink(p):
                os.chmod(p, 0o700)
            func(p)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_on_err)


def _make_readonly_tree(root: Path) -> None:
    """Protect historical task snapshots against accidental writes by the Librarian Agent."""
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            fp = Path(dirpath) / fn
            if not fp.is_symlink():
                try:
                    mode = stat.S_IMODE(fp.stat().st_mode)
                    os.chmod(fp, mode & ~0o222)
                except OSError:
                    pass


def _copy_workspace_snapshot(
    workdir: Path,
    dst: Path,
    *,
    max_file_bytes: int = 50 * 1024 * 1024,
) -> dict[str, Any]:
    """Snapshot real task workspace files for offline read-only replay verification.

    External directory symlinks (e.g., `data -> /readonly/dataset/public`) are preserved as
    symlinks so large multi-modal datasets (images/audio/text) are snapshotted in <1ms without
    duplicating gigabytes, while remaining directly readable by replay tests.
    """
    _safe_rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped: list[str] = []
    ws_resolved = workdir.resolve()
    if workdir.is_dir():
        for dirpath, dirnames, filenames in os.walk(workdir):
            cur = Path(dirpath)
            rel_dir = cur.relative_to(workdir)
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in _SNAPSHOT_IGNORED:
                    continue
                src_d = cur / d
                if src_d.is_symlink():
                    try:
                        target = src_d.resolve()
                        # Preserve symlinks pointing outside the ephemeral workspace
                        if target.exists() and ws_resolved not in target.parents and target != ws_resolved:
                            out_d = dst / rel_dir / d if str(rel_dir) != "." else dst / d
                            out_d.parent.mkdir(parents=True, exist_ok=True)
                            os.symlink(os.readlink(src_d), out_d)
                    except OSError:
                        pass
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs
            for fn in sorted(filenames):
                src_f = cur / fn
                if src_f.is_symlink():
                    try:
                        target = src_f.resolve()
                        if target.is_file() and ws_resolved not in target.parents and target != ws_resolved:
                            out_f = dst / rel_dir / fn if str(rel_dir) != "." else dst / fn
                            out_f.parent.mkdir(parents=True, exist_ok=True)
                            os.symlink(os.readlink(src_f), out_f)
                    except OSError:
                        pass
                    continue
                if not src_f.is_file():
                    continue
                try:
                    sz = src_f.stat().st_size
                except OSError:
                    continue
                rel_p = (rel_dir / fn).as_posix() if str(rel_dir) != "." else fn
                if sz > max_file_bytes:
                    skipped.append(rel_p)
                    continue
                out_f = dst / rel_p
                out_f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, out_f)
                copied += 1
    _make_readonly_tree(dst)
    return {"snapshot_dir": str(dst), "files_copied": copied, "skipped": skipped}


_METER_LINE_RE = re.compile(r"^\[meter\]\s+turn\s+\d+/", re.MULTILINE)


def _strip_meter_footer(text: str) -> str:
    """Remove harness `[meter]` footer lines appended to tool results so pitfalls keep real stderr."""
    if not text:
        return ""
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("[meter] ")]
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _best_error_line(text: str, max_chars: int = 180) -> str:
    """Pick the most informative error line from a failed command output (never a `[meter]` line)."""
    cleaned = _strip_meter_footer(text)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return "(no stderr)"
    # Prefer an explicit exception/error line near the end when available
    for ln in reversed(lines):
        if any(tok in ln for tok in ("Error:", "Exception:", "TIMED OUT", "Traceback", "AssertionError", "FAILED")):
            return ln[:max_chars]
    # Skip bare `[exit ...]` header if there is actual body output
    for ln in reversed(lines):
        if not ln.startswith("[exit "):
            return ln[:max_chars]
    return lines[-1][:max_chars]


def _extract_transcript_io(transcript_path: Path) -> tuple[str, str, dict[int, str]]:
    """Return `(prompt_summary, final_summary, tool_output_by_bash_seq)`."""
    if not transcript_path.is_file():
        return "", "", {}
    try:
        items = json.loads(transcript_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return "", "", {}
    if not isinstance(items, list) or not items:
        return "", "", {}

    def _text(item: dict[str, Any]) -> str:
        c = item.get("content")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            return "\n".join(
                str(p.get("text") or p.get("content") or "")
                for p in c
                if isinstance(p, dict) and (p.get("text") or p.get("content"))
            )
        pg = item.get("parts")
        if isinstance(pg, list):
            return "\n".join(str(p.get("text") or "") for p in pg if isinstance(p, dict) and p.get("text"))
        return ""

    prompt = _text(items[0])[:1500]
    final = ""
    for item in reversed(items):
        if item.get("role") in ("assistant", "model"):
            t = _text(item).strip()
            if t:
                final = t[:1500]
                break

    outputs: dict[int, str] = {}
    seq = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        if role == "tool" and isinstance(item.get("content"), str):
            seq += 1
            outputs[seq] = item["content"]
        elif item.get("type") == "function_call_output" and isinstance(item.get("output"), str):
            seq += 1
            outputs[seq] = item["output"]
        elif role == "user" and isinstance(item.get("content"), list):
            for block in item["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    seq += 1
                    outputs[seq] = str(block.get("content") or "")
        elif role == "user" and isinstance(item.get("parts"), list):
            for part in item["parts"]:
                if isinstance(part, dict) and "functionResponse" in part:
                    seq += 1
                    resp = part["functionResponse"].get("response") or {}
                    outputs[seq] = str(resp.get("output") or resp)
    return prompt, final, outputs


class ToolStore:
    """Concurrency-safe coordinator for `<store_dir>/`: tools, snapshots, traces, and telemetry."""

    def __init__(self, store_dir: Path) -> None:
        self.root = store_dir.resolve()
        self.tools_dir = self.root / "tools"
        self.snapshots_dir = self.root / "snapshots"
        self.sessions_dir = self.root / "sessions"
        self.digests_dir = self.root / "digests"
        self.history_dir = self.root / "history"
        self.state_path = self.root / "state.json"
        self.lock_path = self.root / ".store.lock"
        self.traces = TraceArchive(self.root)
        ensure_tools_package_skeleton(self.tools_dir)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        self.root.mkdir(parents=True, exist_ok=True)
        with _thread_lock_for(self.lock_path):
            with open(self.lock_path, "a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    data = self._load_unlocked()
                    yield data
                    _atomic_write_json(self.state_path, data)
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _default_state(self) -> dict[str, Any]:
        return {
            "version": 4,
            "batch_num": 0,
            "last_maintain_task_count": 0,
            "pending_task_ids": [],
            "tasks": {},
            "tools_telemetry": {},
            "test_durations": {},
            "changelog": [],
        }

    def _load_unlocked(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return self._default_state()
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                base = self._default_state()
                base.update(d)
                return base
        except Exception:
            pass
        return self._default_state()

    def snapshot_state(self) -> dict[str, Any]:
        with self._locked() as data:
            return json.loads(json.dumps(data))

    def _prune_old_snapshots_locked(
        self,
        *,
        data: dict[str, Any],
        max_snapshots: int,
        keep: set[str] | None = None,
    ) -> None:
        """Keep `snapshots/` bounded at scale (hundreds/thousands of tasks) under exclusive lock."""
        if not self.snapshots_dir.is_dir():
            return
        dirs = [d for d in self.snapshots_dir.iterdir() if d.is_dir()]
        if len(dirs) <= max_snapshots:
            return
        protected = set(keep or set())
        for tid in data.get("pending_task_ids") or []:
            protected.add(re.sub(r"[^0-9a-zA-Z_.-]", "_", str(tid)))
        # Never prune snapshots explicitly referenced by active regression tests under tools/tests/
        tests_dir = self.tools_dir / "tests"
        if tests_dir.is_dir():
            test_blob = "\n".join(
                tf.read_text(encoding="utf-8", errors="replace")
                for tf in tests_dir.glob("test_*.py")
            )
            if test_blob:
                for d in dirs:
                    if d.name in test_blob:
                        protected.add(d.name)
        dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        kept = 0
        for d in dirs:
            if d.name in protected or kept < max_snapshots:
                kept += 1
                continue
            _safe_rmtree(d)

    def record_task_run(
        self,
        *,
        tree_dir: Path,
        workdir: Path | None = None,
        task_id: str | None = None,
        verified_passed: bool | None = None,
        verified_score: float | None = None,
        verified_output: str = "",
        snapshot_workspace: bool = True,
        max_snapshots: int = 32,
    ) -> dict[str, Any]:
        """Ingest one completed solving task into the store ledger, snapshots, and raw traces."""
        tree = tree_dir.resolve()
        runs_sub = tree / "runs"
        if runs_sub.is_dir():
            session_dirs = sorted(d for d in runs_sub.iterdir() if d.is_dir() and (d / "events.jsonl").is_file())
        elif (tree / "events.jsonl").is_file():
            session_dirs = [tree]
        else:
            session_dirs = []
        root_dir = next((d for d in session_dirs if d.name == "root"), session_dirs[0] if session_dirs else tree)

        meta: dict[str, Any] = {}
        if (root_dir / "meta.json").is_file():
            try:
                meta = json.loads((root_dir / "meta.json").read_text(encoding="utf-8"))
            except Exception:
                pass

        if verified_passed is None and (root_dir / "verification.json").is_file():
            try:
                vdata = json.loads((root_dir / "verification.json").read_text(encoding="utf-8"))
                verified_passed = vdata.get("passed")
                if verified_score is None:
                    verified_score = vdata.get("score")
                if not verified_output:
                    verified_output = str(vdata.get("output") or "")
            except Exception:
                pass

        eff_task_id = (
            (task_id or "").strip()
            or str(meta.get("task_id") or "").strip()
            or tree.name
        )
        safe_tid = re.sub(r"[^0-9a-zA-Z_.-]", "_", eff_task_id)

        eff_workdir = workdir.resolve() if workdir else (Path(meta["workdir"]).resolve() if meta.get("workdir") else None)
        snap_info: dict[str, Any] = {"snapshot_dir": None, "files_copied": 0}
        if snapshot_workspace and eff_workdir is not None and eff_workdir.is_dir():
            snap_info = _copy_workspace_snapshot(eff_workdir, self.snapshots_dir / safe_tid)

        # Preserve compact session logs (ledger + root events/transcript) for post-hoc trajectory analysis
        sess_dst = self.sessions_dir / safe_tid
        try:
            sess_dst.mkdir(parents=True, exist_ok=True)
            for src_p, dst_name in (
                (tree / "ledger.json", "ledger.json"),
                (root_dir / "events.jsonl", "events.jsonl"),
                (root_dir / "tool_events.jsonl", "tool_events.jsonl"),
                (root_dir / "transcript.json", "transcript.json"),
                (root_dir / "verification.json", "verification.json"),
            ):
                if src_p.is_file() and src_p.stat().st_size <= 25 * 1024 * 1024:
                    shutil.copy2(src_p, sess_dst / dst_name)
        except OSError:
            pass

        # Read shared TreeLedger to capture per-tool `llm()` ops & cost attribution
        ledger_llm_ops: dict[str, Any] = {}
        ledger_p = tree / "ledger.json"
        if ledger_p.is_file():
            try:
                ldata = json.loads(ledger_p.read_text(encoding="utf-8"))
                if isinstance(ldata, dict) and isinstance(ldata.get("llm_ops"), dict):
                    ledger_llm_ops = ldata["llm_ops"]
            except Exception:
                pass

        # Aggregate telemetry across root + child runs
        all_tool_calls: list[dict[str, Any]] = []
        pitfalls: list[dict[str, Any]] = []
        bash_outline: list[dict[str, Any]] = []
        cli_tool_hits: dict[str, dict[str, int]] = {}
        turns = 0
        cost_usd = 0.0
        duration_s = 0.0
        status = "completed"
        model = str(meta.get("model") or "")

        active_mods = {p.stem for p in list_tool_modules(self.tools_dir)}

        for sdir in session_dirs:
            events = _read_jsonl(sdir / "events.jsonl")
            tool_evs = _read_jsonl(sdir / "tool_events.jsonl")
            _, _, out_by_seq = _extract_transcript_io(sdir / "transcript.json")

            local_bash: list[dict[str, Any]] = []
            seq = 0
            for ev in events:
                et = ev.get("event")
                if et == "run_start" and not model and ev.get("model"):
                    model = str(ev["model"])
                elif et == "run_end" and sdir == root_dir:
                    status = str(ev.get("status") or status)
                    turns = int(ev.get("turns") or turns)
                    cost_usd = float(ev.get("tree_cost_usd") or ev.get("cost_usd") or cost_usd)
                elif et == "bash":
                    seq += 1
                    cmd = str(ev.get("command") or "")
                    cpath = ev.get("command_path")
                    if cpath and Path(cpath).is_file():
                        try:
                            cmd = Path(cpath).read_text(encoding="utf-8", errors="replace")
                        except Exception:
                            pass
                    rc = int(ev.get("exit_code", 0))
                    dur = float(ev.get("duration_s", 0.0))
                    duration_s += dur
                    raw_tail = ev.get("output_tail")
                    if isinstance(raw_tail, str) and raw_tail.strip():
                        out_txt = _strip_meter_footer(raw_tail)
                    else:
                        out_txt = _strip_meter_footer(out_by_seq.get(seq, ""))
                    b = {
                        "seq": seq,
                        "command": cmd,
                        "exit_code": rc,
                        "timed_out": bool(ev.get("timed_out", False)),
                        "duration_s": round(dur, 2),
                        "output_excerpt": out_txt[-800:] if len(out_txt) > 800 else out_txt,
                    }
                    local_bash.append(b)
                    bash_outline.append(
                        {
                            "seq": seq,
                            "exit_code": rc,
                            "duration_s": round(dur, 2),
                            "cmd_preview": cmd.splitlines()[0][:160] if cmd else "",
                        }
                    )
                    # Fallback detection for CLI-style execution: `python -m tools.<mod>` or `tools/<mod>.py`
                    for mod_name in active_mods:
                        if re.search(rf"(?:tools/{re.escape(mod_name)}\.py|python\S*\s+-m\s+tools\.{re.escape(mod_name)}\b)", cmd):
                            st = cli_tool_hits.setdefault(mod_name, {"ok": 0, "fail": 0})
                            if rc == 0:
                                st["ok"] += 1
                            else:
                                st["fail"] += 1

            for idx, b in enumerate(local_bash):
                if b["exit_code"] == 0 and not b["timed_out"]:
                    continue
                recov = next((x for x in local_bash[idx + 1 : idx + 4] if x["exit_code"] == 0), None)
                pitfalls.append(
                    {
                        "seq": b["seq"],
                        "exit_code": b["exit_code"],
                        "failed_cmd": b["command"][:500],
                        "error_excerpt": b["output_excerpt"][:500],
                        "recovery_cmd": recov["command"][:400] if recov else "",
                    }
                )

            for tev in tool_evs:
                if tev.get("event") == "tool_call" and (tev.get("module") or tev.get("tool")):
                    mod_name = str(tev.get("module") or str(tev["tool"]).split(".")[0])
                    all_tool_calls.append(
                        {
                            "ts": tev.get("ts"),
                            "module": mod_name,
                            "tool": str(tev.get("tool") or mod_name),
                            "ok": bool(tev.get("ok", False)),
                            "nested": bool(tev.get("nested", False)),
                            "caller_module": tev.get("caller_module"),
                            "duration_ms": tev.get("duration_ms"),
                            "error": tev.get("error"),
                        }
                    )

        # Fold per-module telemetry for this task
        per_mod: dict[str, dict[str, Any]] = {}
        for tc in all_tool_calls:
            m = tc["module"]
            if m not in active_mods and not (self.tools_dir / f"{m}.py").is_file():
                continue
            ent = per_mod.setdefault(
                m,
                {"direct": 0, "nested": 0, "successes": 0, "failures": 0, "abandoned": 0, "last_error": None},
            )
            if tc["nested"]:
                ent["nested"] += 1
            else:
                ent["direct"] += 1
            if tc["ok"]:
                ent["successes"] += 1
            else:
                ent["failures"] += 1
                ent["abandoned"] += 1
                if tc.get("error"):
                    ent["last_error"] = str(tc["error"])[:240]

        # Add CLI-style hits only if module wasn't already captured by Python import hook
        for m, counts in cli_tool_hits.items():
            if m in per_mod:
                continue
            per_mod[m] = {
                "direct": counts["ok"] + counts["fail"],
                "nested": 0,
                "successes": counts["ok"],
                "failures": counts["fail"],
                "abandoned": counts["fail"],
                "last_error": "non-zero CLI exit" if counts["fail"] else None,
            }

        prompt_summary, final_summary, _ = _extract_transcript_io(root_dir / "transcript.json")

        # List key scripts saved in the workspace snapshot & capture snippets for TraceArchive
        key_files: list[str] = []
        trace_scripts: list[dict[str, str]] = []
        if snap_info["snapshot_dir"]:
            sroot = Path(snap_info["snapshot_dir"])
            for p in sorted(sroot.rglob("*.py")):
                rel = p.relative_to(sroot).as_posix()
                key_files.append(rel)
                if len(trace_scripts) < 10:
                    try:
                        trace_scripts.append(
                            {
                                "filename": rel,
                                "code": p.read_text(encoding="utf-8", errors="replace")[:8000],
                            }
                        )
                    except OSError:
                        pass
            for p in sorted(sroot.glob("*.md")):
                key_files.append(p.relative_to(sroot).as_posix())

        llm_by_tool = ledger_llm_ops.get("by_tool") if isinstance(ledger_llm_ops.get("by_tool"), dict) else {}
        llm_ops_summary = {
            "count": int(ledger_llm_ops.get("count") or 0),
            "cost_usd": round(float(ledger_llm_ops.get("cost_usd") or 0.0), 6),
            "by_tool": llm_by_tool,
        }

        # Save raw trace into Channel 2 TraceArchive too
        trace_id = f"tr_{hashlib.sha256(f'{tree}:{eff_task_id}'.encode('utf-8')).hexdigest()[:12]}"
        self.traces.save_trace(
            {
                "trace_id": trace_id,
                "task_id": eff_task_id,
                "run_id": str(meta.get("run_id") or root_dir.name),
                "model": model,
                "status": status,
                "timestamp": time.time(),
                "turns": turns,
                "cost_usd": round(cost_usd, 6),
                "duration_s": round(duration_s, 3),
                "verified": {"passed": verified_passed, "score": verified_score, "output": verified_output[:800]},
                "prompt_summary": prompt_summary,
                "final_summary": final_summary,
                "tool_calls": all_tool_calls,
                "llm_ops": llm_ops_summary,
                "scripts": trace_scripts,
                "pitfalls": pitfalls[:20],
                "bash_outline": bash_outline[:60],
            }
        )

        task_rec = {
            "task_id": eff_task_id,
            "trace_id": trace_id,
            "tree_dir": str(tree),
            "snapshot_dir": snap_info["snapshot_dir"],
            "model": model,
            "status": status,
            "turns": turns,
            "cost_usd": round(cost_usd, 6),
            "duration_s": round(duration_s, 2),
            "verified_passed": verified_passed,
            "verified_score": verified_score,
            "verified_output": verified_output[:400],
            "prompt_excerpt": prompt_summary[:300],
            "final_excerpt": final_summary[:300],
            "key_files": key_files[:20],
            "pitfalls": pitfalls[:10],
            "tools_used": per_mod,
            "llm_ops": llm_ops_summary,
            "recorded_at": time.time(),
        }

        with self._locked() as data:
            data["tasks"][eff_task_id] = task_rec
            if eff_task_id not in data["pending_task_ids"]:
                data["pending_task_ids"].append(eff_task_id)

            tt = data["tools_telemetry"]
            for m, stats in per_mod.items():
                cur = tt.setdefault(
                    m,
                    {
                        "direct_uses": 0,
                        "nested_uses": 0,
                        "successes": 0,
                        "failures": 0,
                        "abandoned": 0,
                        "batch_direct_uses": 0,
                        "batch_nested_uses": 0,
                        "batch_failures": 0,
                        "batches_unused": 0,
                        "last_used_batch": None,
                        "last_error": None,
                    },
                )
                cur["direct_uses"] += stats["direct"]
                cur["nested_uses"] += stats["nested"]
                cur["successes"] += stats["successes"]
                cur["failures"] += stats["failures"]
                cur["abandoned"] += stats["abandoned"]
                cur["batch_direct_uses"] += stats["direct"]
                cur["batch_nested_uses"] += stats["nested"]
                cur["batch_failures"] += stats["failures"]
                if stats["direct"] + stats["nested"] > 0:
                    cur["batches_unused"] = 0
                    cur["last_used_batch"] = int(data["batch_num"]) + 1
                if stats.get("last_error"):
                    cur["last_error"] = stats["last_error"]
            for m, lst in llm_by_tool.items():
                if not isinstance(lst, dict):
                    continue
                cur = tt.setdefault(
                    m,
                    {
                        "direct_uses": 0,
                        "nested_uses": 0,
                        "successes": 0,
                        "failures": 0,
                        "abandoned": 0,
                        "batch_direct_uses": 0,
                        "batch_nested_uses": 0,
                        "batch_failures": 0,
                        "batches_unused": 0,
                        "last_used_batch": None,
                        "last_error": None,
                    },
                )
                cur["llm_ops_total"] = int(cur.get("llm_ops_total") or 0) + int(lst.get("count") or 0)
                cur["llm_nested_ops_total"] = int(cur.get("llm_nested_ops_total") or 0) + int(
                    lst.get("nested_count") or 0
                )
                cur["llm_cost_total"] = round(
                    float(cur.get("llm_cost_total") or 0.0) + float(lst.get("cost_usd") or 0.0), 6
                )
                cur["llm_max_stack_depth"] = max(
                    int(cur.get("llm_max_stack_depth") or 0), int(lst.get("max_stack_depth") or 0)
                )
            if snapshot_workspace and max_snapshots > 0:
                self._prune_old_snapshots_locked(data=data, max_snapshots=max_snapshots, keep={safe_tid})

        return task_rec

    def build_maintainer_brief(
        self,
        *,
        task_ids: list[str] | None = None,
        max_active_tools: int = 10,
        max_changes_per_batch: int = 2,
        max_composition_depth: int = 3,
        max_llm_nesting_depth: int = 0,
        max_tool_lines: int = 400,
        test_timeout_s: int = 60,
        max_digest_tasks: int = 12,
    ) -> tuple[str, str, dict[str, Any]]:
        """Pack high-SNR `(batch_digest_md, telemetry_md, telemetry_json)` for the Librarian Agent."""
        state = self.snapshot_state()
        tids = list(task_ids) if task_ids is not None else list(state.get("pending_task_ids") or [])
        if not tids:
            tids = sorted(state.get("tasks", {}).keys())[-5:]
        if max_digest_tasks > 0 and len(tids) > max_digest_tasks:
            tids = tids[-max_digest_tasks:]

        batch_idx = int(state.get("batch_num") or 0) + 1
        tasks_map = state.get("tasks") or {}
        changelog = list(state.get("changelog") or [])
        recent_gate_failures: list[dict[str, Any]] = []
        for ent in reversed(changelog):
            if ent.get("gate_ok") is False:
                errs = [
                    " | ".join(line.strip() for line in str(e).splitlines()[:2] if line.strip())[:240]
                    for e in (ent.get("errors") or [])[:4]
                ]
                recent_gate_failures.append(
                    {
                        "batch": ent.get("batch"),
                        "errors": errs,
                        "test_durations": ent.get("test_durations") or {},
                    }
                )
                if len(recent_gate_failures) >= 3:
                    break

        # 1. Batch Digest (本批战报)
        d_lines = [
            f"# Batch #{batch_idx} Digest ({len(tids)} tasks)",
            "",
            "Read-only historical task workspaces are under `$BTLS_SNAPSHOTS_DIR` (exact paths below).",
            "",
        ]
        if changelog and changelog[-1].get("gate_ok") is False:
            last_errs = recent_gate_failures[0]["errors"] if recent_gate_failures else []
            d_lines.append("> **WARNING — Previous maintenance commit was REJECTED by Commit Gate:**")
            for e in last_errs:
                d_lines.append(f"> - `{e}`")
            d_lines.append("> Fix any recurring test timeout / LOC limit / regression blocker FIRST before adding new features.")
            d_lines.append("")
        d_lines.extend(
            [
                "| Task | Pass | Score | Turns | Cost | Time | Tools Used | Pitfalls |",
                "| :--- | :---: | ---: | ---: | ---: | ---: | :--- | ---: |",
            ]
        )
        for tid in tids:
            t = tasks_map.get(tid)
            if not t:
                continue
            p_str = "PASS" if t.get("verified_passed") is True else ("FAIL" if t.get("verified_passed") is False else "?")
            sc_str = f"{t['verified_score']:.4f}" if isinstance(t.get("verified_score"), (int, float)) else "-"
            used = ", ".join(
                f"{m}({s['direct']}d/{s['nested']}n" + (f"/{s['failures']}err" if s["failures"] else "") + ")"
                for m, s in sorted((t.get("tools_used") or {}).items())
            ) or "-"
            d_lines.append(
                f"| `{tid}` | {p_str} | {sc_str} | {t.get('turns', 0)} | "
                f"${float(t.get('cost_usd') or 0):.4f} | {float(t.get('duration_s') or 0):.1f}s | "
                f"{used} | {len(t.get('pitfalls') or [])} |"
            )

        d_lines.append("")
        for tid in tids:
            t = tasks_map.get(tid)
            if not t:
                continue
            d_lines.append(f"## Task `{tid}`")
            snap_str = str(t.get("snapshot_dir") or "")
            size_note = ""
            if snap_str:
                try:
                    data_p = Path(snap_str) / "data"
                    if data_p.exists():
                        tot_b = 0
                        for dp, _, fns in os.walk(data_p, followlinks=True):
                            for fn in fns:
                                try:
                                    tot_b += os.path.getsize(os.path.join(dp, fn))
                                except OSError:
                                    pass
                        size_note = f" (`data/` ≈ {tot_b / (1024 * 1024):.1f} MB)"
                except OSError:
                    pass
            d_lines.append(f"- **Snapshot (read-only)**: `{snap_str or '(none)'}`{size_note}")
            if t.get("key_files"):
                d_lines.append(f"- **Workspace files**: {', '.join(f'`{f}`' for f in t['key_files'][:12])}")
            if t.get("prompt_excerpt"):
                first_line = t["prompt_excerpt"].splitlines()[0][:200]
                d_lines.append(f"- **Prompt**: {first_line}")
            if t.get("verified_output"):
                d_lines.append(f"- **Verifier output**: `{t['verified_output'].strip()[:220]}`")
            pfs = t.get("pitfalls") or []
            if pfs:
                d_lines.append(f"- **Top errors / retries ({len(pfs)})**:")
                for pf in pfs[:4]:
                    err_short = _best_error_line(pf.get("error_excerpt") or "")
                    cmd_short = (pf.get("failed_cmd") or "").splitlines()[0][:140]
                    d_lines.append(f"  - `[rc={pf.get('exit_code')}]` `{cmd_short}` → `{err_short}`")
            d_lines.append("")

        batch_digest_md = "\n".join(d_lines)

        # 2. Tool Health Telemetry (工具体检表 + LOC 体重秤 + 单测耗时 + 失败记忆 + 静态 used_by 依赖保护)
        analysis = analyze_tools_package(
            self.tools_dir,
            max_depth=max_composition_depth,
            max_llm_nesting_depth=max_llm_nesting_depth,
        )
        tt = state.get("tools_telemetry") or {}
        test_durations = dict(state.get("test_durations") or {})

        # Compute exact task-level & batch-level adoption counts directly from recorded task entries
        batch_task_direct: dict[str, int] = {}
        batch_task_nested: dict[str, int] = {}
        batch_uses_direct: dict[str, int] = {}
        batch_uses_nested: dict[str, int] = {}
        total_task_direct: dict[str, int] = {}
        total_task_nested: dict[str, int] = {}
        tid_set = set(tids)
        for tid_k, trec in tasks_map.items():
            t_used = trec.get("tools_used") or {}
            if not isinstance(t_used, dict):
                continue
            for m_name, m_st in t_used.items():
                d_cnt = int(m_st.get("direct", 0))
                n_cnt = int(m_st.get("nested", 0))
                if d_cnt > 0:
                    total_task_direct[m_name] = total_task_direct.get(m_name, 0) + 1
                    if tid_k in tid_set:
                        batch_task_direct[m_name] = batch_task_direct.get(m_name, 0) + 1
                        batch_uses_direct[m_name] = batch_uses_direct.get(m_name, 0) + d_cnt
                if n_cnt > 0:
                    total_task_nested[m_name] = total_task_nested.get(m_name, 0) + 1
                    if tid_k in tid_set:
                        batch_task_nested[m_name] = batch_task_nested.get(m_name, 0) + 1
                        batch_uses_nested[m_name] = batch_uses_nested.get(m_name, 0) + n_cnt

        rows: list[dict[str, Any]] = []
        for mod_name, info in sorted(analysis.modules.items()):
            st = tt.get(mod_name) or {}
            d_tot = int(st.get("direct_uses", 0))
            n_tot = int(st.get("nested_uses", 0))
            tot = d_tot + n_tot
            fails = int(st.get("failures", 0))
            err_rate = round(fails / tot, 3) if tot > 0 else 0.0
            tdur = test_durations.get(f"test_{mod_name}.py")
            rows.append(
                {
                    "module": mod_name,
                    "lines": info.lines,
                    "max_lines": max_tool_lines,
                    "test_duration_s": float(tdur) if isinstance(tdur, (int, float)) else None,
                    "functions": info.functions,
                    "direct_tasks_batch": batch_task_direct.get(mod_name, 0),
                    "nested_tasks_batch": batch_task_nested.get(mod_name, 0),
                    "direct_tasks_total": total_task_direct.get(mod_name, 0),
                    "nested_tasks_total": total_task_nested.get(mod_name, 0),
                    "direct_uses_batch": batch_uses_direct.get(mod_name, 0),
                    "nested_uses_batch": batch_uses_nested.get(mod_name, 0),
                    "direct_uses_total": d_tot,
                    "nested_uses_total": n_tot,
                    "failures_total": fails,
                    "error_rate": err_rate,
                    "abandoned_total": int(st.get("abandoned", 0)),
                    "batches_unused": int(st.get("batches_unused", 0)),
                    "imports": info.imports,
                    "used_by": info.used_by,
                    "protected_dependency": len(info.used_by) > 0,
                    "uses_llm": info.uses_llm,
                    "uses_agent": info.uses_agent,
                    "llm_depth": info.llm_depth,
                    "llm_ops_total": int(st.get("llm_ops_total") or 0),
                    "llm_nested_ops_total": int(st.get("llm_nested_ops_total") or 0),
                    "llm_cost_total": float(st.get("llm_cost_total") or 0.0),
                    "composition_depth": info.composition_depth,
                    "last_error": st.get("last_error"),
                }
            )

        loc_hdr = f" | Max LOC/tool: {max_tool_lines}" if max_tool_lines > 0 else ""
        t_lines = [
            f"# Tool Health Telemetry (Active: {len(rows)}/{max_active_tools} | Max new/refactored: {max_changes_per_batch}{loc_hdr} | Test timeout: {test_timeout_s}s)",
            "",
        ]
        if not rows:
            t_lines.append("(No active tools in `tools/` yet.)")
        else:
            t_lines.extend(
                [
                    "| Module | LOC | Test(s) | Tasks Batch (d/n) | Tasks Total (d/n) | Calls (d/n) | Err% | Unused | `used_by` (DO NOT DELETE) | LLM (depth/ops) | Depth | Last Error |",
                    "| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: | :--- | :---: | ---: | :--- |",
                ]
            )
            for r in rows:
                ub = ", ".join(r["used_by"]) if r["used_by"] else "-"
                le = (r["last_error"] or "-")[:50].replace("\n", " ")
                loc_str = str(r["lines"])
                if max_tool_lines > 0 and r["lines"] > max_tool_lines:
                    loc_str = f"{r['lines']}/{max_tool_lines} OVER!"
                elif max_tool_lines > 0 and r["lines"] >= int(max_tool_lines * 0.85):
                    loc_str = f"{r['lines']}/{max_tool_lines}!"
                td = r["test_duration_s"]
                if td is None:
                    td_str = "-"
                elif td >= test_timeout_s:
                    td_str = f"{td:.1f}s TIMEOUT!"
                elif td >= 20.0:
                    td_str = f"{td:.1f}s SLOW"
                else:
                    td_str = f"{td:.1f}s"
                if r["uses_llm"] or r["uses_agent"] or r["llm_depth"] > 0:
                    tag = "AGT" if r["uses_agent"] else ("LLM" if r["uses_llm"] else "wrap")
                    llm_str = f"{tag}(d{r['llm_depth']}/{r['llm_ops_total']}op)"
                else:
                    llm_str = "no"
                t_lines.append(
                    f"| `{r['module']}` | {loc_str} | {td_str} | "
                    f"{r['direct_tasks_batch']}/{r['nested_tasks_batch']} | "
                    f"{r['direct_tasks_total']}/{r['nested_tasks_total']} | "
                    f"{r['direct_uses_total']}/{r['nested_uses_total']} | {r['error_rate']*100:.0f}% | "
                    f"{r['batches_unused']} | {ub} | {llm_str} | "
                    f"{r['composition_depth']} | {le} |"
                )

        if test_durations:
            t_lines.append("")
            dur_summary = ", ".join(f"`{k}`={v:.1f}s" for k, v in sorted(test_durations.items()))
            t_lines.append(f"**Last replay test runtimes**: {dur_summary}")

        if recent_gate_failures:
            t_lines.extend(["", "## Recent Commit Gate Rejections (DO NOT REPEAT)"])
            for rf in recent_gate_failures:
                t_lines.append(f"- **Batch #{rf['batch']} rejected**:")
                for e in rf["errors"]:
                    t_lines.append(f"  - `{e}`")

        t_lines.append("")
        telemetry_md = "\n".join(t_lines)
        telemetry_payload = {
            "batch_num": batch_idx,
            "task_ids": tids,
            "active_count": len(rows),
            "max_active_tools": max_active_tools,
            "max_changes_per_batch": max_changes_per_batch,
            "max_tool_lines": max_tool_lines,
            "test_timeout_s": test_timeout_s,
            "test_durations": test_durations,
            "recent_gate_failures": recent_gate_failures,
            "tools": rows,
        }
        return batch_digest_md, telemetry_md, telemetry_payload

    def finalize_batch_telemetry(
        self,
        *,
        staged_tools_dir: Path,
        gate: CommitGateResult,
        task_ids: list[str],
        note: str = "",
    ) -> dict[str, Any]:
        """Atomically promote validated `staged_tools_dir` into live `tools/` and advance batch ledger."""
        with self._locked() as data:
            next_batch = int(data.get("batch_num") or 0) + 1
            data["batch_num"] = next_batch

            # 1. Backup previous live tools/ to history/vNNNN/
            if self.tools_dir.is_dir():
                hist_dst = self.history_dir / f"v{next_batch - 1:04d}"
                _safe_rmtree(hist_dst)
                shutil.copytree(self.tools_dir, hist_dst)

            # 2. Promote staged tools/ -> live tools/
            tmp_swap = self.root / f".tools_swap_{next_batch}"
            _safe_rmtree(tmp_swap)
            shutil.copytree(staged_tools_dir, tmp_swap)
            old_live = self.root / f".tools_old_{next_batch}"
            _safe_rmtree(old_live)
            if self.tools_dir.exists():
                os.replace(self.tools_dir, old_live)
            os.replace(tmp_swap, self.tools_dir)
            _safe_rmtree(old_live)
            ensure_tools_package_skeleton(self.tools_dir)

            # 3. Advance per-tool batch counters & unused streak
            active_now = {p.stem for p in list_tool_modules(self.tools_dir)}
            tt = data["tools_telemetry"]
            for mod_name in sorted(active_now):
                cur = tt.setdefault(
                    mod_name,
                    {
                        "direct_uses": 0,
                        "nested_uses": 0,
                        "successes": 0,
                        "failures": 0,
                        "abandoned": 0,
                        "batch_direct_uses": 0,
                        "batch_nested_uses": 0,
                        "batch_failures": 0,
                        "batches_unused": 0,
                        "last_used_batch": None,
                        "last_error": None,
                    },
                )
                if mod_name in gate.added:
                    cur["batches_unused"] = 0
                elif int(cur.get("batch_direct_uses", 0)) + int(cur.get("batch_nested_uses", 0)) == 0:
                    cur["batches_unused"] = int(cur.get("batches_unused", 0)) + 1
                else:
                    cur["batches_unused"] = 0
                cur["batch_direct_uses"] = 0
                cur["batch_nested_uses"] = 0
                cur["batch_failures"] = 0

            # Clear processed tasks from pending queue & record maintenance watermark + test runtimes
            done_set = set(task_ids)
            data["pending_task_ids"] = [t for t in (data.get("pending_task_ids") or []) if t not in done_set]
            data["last_maintain_task_count"] = len(data.get("tasks") or {})
            if gate.test_durations:
                data["test_durations"] = dict(gate.test_durations)

            entry = {
                "batch": next_batch,
                "ts": time.time(),
                "task_ids": list(task_ids),
                "gate_ok": True,
                "added": gate.added,
                "modified": gate.modified,
                "removed": gate.removed,
                "tests_passed": gate.tests_passed,
                "tests_run": gate.tests_run,
                "test_durations": dict(gate.test_durations),
                "module_lines": dict(gate.module_lines),
                "note": note.strip()[:600],
            }
            data["changelog"].append(entry)
            return entry

    def status_summary(self) -> dict[str, Any]:
        state = self.snapshot_state()
        _, _, telem = self.build_maintainer_brief()
        tasks = state.get("tasks") or {}
        passed = sum(1 for t in tasks.values() if t.get("verified_passed") is True)
        failed = sum(1 for t in tasks.values() if t.get("verified_passed") is False)
        return {
            "store_dir": str(self.root),
            "batches_completed": int(state.get("batch_num") or 0),
            "total_tasks": len(tasks),
            "pending_tasks": list(state.get("pending_task_ids") or []),
            "verified_passed": passed,
            "verified_failed": failed,
            "active_tools": telem["active_count"],
            "tools": telem["tools"],
            "changelog": list(state.get("changelog") or [])[-10:],
        }


# ---------------------------------------------------------------------------
# Offline Librarian Maintainer Agent
# ---------------------------------------------------------------------------

LIBRARIAN_SYSTEM_PROMPT = """You are the Tool Library Maintainer (internal platform engineer) for an autonomous solving agent.
Your SOLE goal is to maintain `./tools` so the solving agent achieves higher scores, fewer turns, and fewer errors on the NEXT batch of similar unseen tasks.

You have bash(command, timeout_s?) inside an isolated staging directory containing:
- `./BATCH_DIGEST.md`: results, scores, stuck errors, and read-only snapshot paths of the last batch of tasks.
- `./TOOL_TELEMETRY.md` & `./telemetry.json`: real task-level adoption (`Tasks` direct vs nested), LOC per module, last replay test durations, error rates, consecutive unused batches, static `used_by` dependencies, LLM usage/depth, and recent Commit Gate rejections.
- `./tools/`: editable Python package (`tools/__init__.py`, `tools/*.py`, `tools/INDEX.md`, `tools/tests/test_*.py`).
- `$BTLS_SNAPSHOTS_DIR`: READ-ONLY real workspace snapshots of completed tasks (copy into `/tmp` if a test writes temporary files).
- Runtime SDK (`from btls_sdk import llm, parallel, agent, traces`): `traces.search/pitfalls/read/list` queries archived task traces; `llm(prompt, *, model=None, system=None, schema=None, max_tokens=4096, temperature=None, top_p=None)`, `parallel(fn, items, max_workers=8)`, and `agent(task, ...)` are the standard session runtime primitives.

Strict Engineering Rules (enforced by an automated commit gate after you finish):
1. **Check recent gate failures & focus on recurring cross-task pain points**: Read `TOOL_TELEMETRY.md` (especially `Recent Commit Gate Rejections`, `LOC`, and `Test(s)`) and `BATCH_DIGEST.md` first; use `btls_sdk.traces` if you need fuller task trajectories. Only abstract patterns that genuinely help across tasks—never hardcode single-task column names or paths.
2. **Keep every tool lean, cohesive, and modular (HARD LOC CAP <= {max_tool_lines} lines)**:
   - Add or modify at most {max_changes} tool module(s) per batch. Keep active tool modules <= {max_tools}.
   - **Never grow a monolith**: each `tools/<name>.py` MUST stay <= {max_tool_lines} lines. If a module approaches or exceeds {max_tool_lines} lines, shrink/deduplicate it or split cohesive helpers into a smaller primitive module instead of piling on patches.
   - Prune zombie tools (`batches_unused >= 2`) or high-error tools—**EXCEPT NEVER delete a module listed in `used_by` without first updating or removing its dependents**!
   - Keep changes surgical and fast—ship clean, tested improvements within your turn/time budget.
3. **Free tool form & composition**:
   - Tools may be plain Python functions, classes, CLI helpers, or composite modules (`tools/C.py` importing `from tools.A import ...` and `from tools.B import ...`), using any installed library or `btls_sdk` primitive when appropriate.
   - **Fast lane never hides primitives**: keep lower-level primitives visible in `INDEX.md` alongside higher-level composite tools.
   - **Hard limits**: keep module composition depth <= {max_depth}{llm_limit_clause}.
4. **Fast real-workspace replay verification (MANDATORY, < 15s per test file; hard timeout {test_timeout_s}s)**:
   - Every new or modified tool MUST have a replay test under `tools/tests/test_<name>.py` that executes against **at least 2 real historical task snapshots** under `$BTLS_SNAPSHOTS_DIR` (NEVER fake synthetic arrays only!). Prefer discovering matching snapshots dynamically under `$BTLS_SNAPSHOTS_DIR` so tests remain resilient across batches.
   - Keep every `test_*.py` fast (< 15s; hard gate timeout is {test_timeout_s}s) by testing small bounded budgets/subsets—when snapshots have large `data/` dirs (tens/hundreds of MB), inspect metadata or bound row/file counts (never full-load huge splits inside unit tests).
   - Run ALL `tools/tests/test_*.py` (with `PYTHONPATH=.`) individually with a short timeout (e.g. `timeout 30`) before finishing to ensure zero regressions across the entire toolkit.
5. **Complete, concise `tools/INDEX.md` for peer agents (MANDATORY)**:
   - EVERY active tool module in `tools/*.py` MUST be documented in `tools/INDEX.md` (missing entries are rejected by the commit gate).
   - Keep each tool to ONLY 2-3 crisp lines: (a) what it does, (b) exact import/call signature, (c) when NOT to use it. Keep total `INDEX.md` <= 4500 chars.

When finished and all tests pass, reply concisely summarizing what you created, refactored, composed, or pruned and why."""


@dataclass
class MaintainResult:
    committed: bool
    batch_num: int
    librarian_status: str
    librarian_turns: int
    librarian_cost_usd: float
    gate: CommitGateResult
    note: str = ""
    repair_attempted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "committed": self.committed,
            "batch_num": self.batch_num,
            "librarian_status": self.librarian_status,
            "librarian_turns": self.librarian_turns,
            "librarian_cost_usd": round(self.librarian_cost_usd, 6),
            "gate": self.gate.to_dict(),
            "note": self.note,
            "repair_attempted": self.repair_attempted,
        }


def maintain_tools(
    store_dir: Path,
    *,
    model: str | None = None,
    provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    task_ids: list[str] | None = None,
    max_active_tools: int = 10,
    max_changes_per_batch: int = 2,
    max_composition_depth: int = 3,
    max_llm_nesting_depth: int = 0,
    max_tool_lines: int = 400,
    test_timeout_s: int = 60,
    max_turns: int = 40,
    max_time_s: float = 300.0,
    max_cost_usd: float | None = None,
    python_exe: str | None = None,
    extra_env: dict[str, str] | None = None,
    repair_on_gate_fail: bool = True,
    adapter: ProviderAdapter | None = None,
    quiet: bool = False,
) -> MaintainResult:
    """Wake the offline Librarian Maintainer Agent on an isolated staging copy + Constitutional Commit Gate."""
    from .agent import AgentRunner

    store = ToolStore(store_dir)
    digest_md, telemetry_md, telemetry_json = store.build_maintainer_brief(
        task_ids=task_ids,
        max_active_tools=max_active_tools,
        max_changes_per_batch=max_changes_per_batch,
        max_composition_depth=max_composition_depth,
        max_llm_nesting_depth=max_llm_nesting_depth,
        max_tool_lines=max_tool_lines,
        test_timeout_s=test_timeout_s,
    )
    batch_idx = int(telemetry_json["batch_num"])
    eff_tids = list(telemetry_json["task_ids"])

    store.digests_dir.mkdir(parents=True, exist_ok=True)
    (store.digests_dir / f"batch_{batch_idx:04d}_digest.md").write_text(digest_md, encoding="utf-8")
    (store.digests_dir / f"batch_{batch_idx:04d}_telemetry.md").write_text(telemetry_md, encoding="utf-8")
    (store.digests_dir / f"batch_{batch_idx:04d}_telemetry.json").write_text(
        json.dumps(telemetry_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    m = model or os.environ.get("BTLS_MODEL") or "deepseek-flash"
    p = infer_provider(m, provider)
    base = resolve_api_base(p, api_base)
    key = resolve_api_key(p, api_key)

    if max_llm_nesting_depth <= 0:
        llm_limit_clause = "; do not nest `llm()` inside another `llm()`-calling tool"
    else:
        llm_limit_clause = f"; max LLM call-chain depth <= {max_llm_nesting_depth + 1}"

    sys_prompt = LIBRARIAN_SYSTEM_PROMPT.format(
        max_changes=max_changes_per_batch,
        max_tools=max_active_tools,
        max_depth=max_composition_depth,
        llm_limit_clause=llm_limit_clause,
        max_tool_lines=(max_tool_lines if max_tool_lines > 0 else "unlimited"),
        test_timeout_s=test_timeout_s,
    )

    staging_root = Path(tempfile.mkdtemp(prefix=f"btls_maintain_b{batch_idx:04d}_"))
    try:
        staged_tools = staging_root / "tools"
        shutil.copytree(store.tools_dir, staged_tools)
        ensure_tools_package_skeleton(staged_tools)
        (staging_root / "BATCH_DIGEST.md").write_text(digest_md, encoding="utf-8")
        (staging_root / "TOOL_TELEMETRY.md").write_text(telemetry_md, encoding="utf-8")
        (staging_root / "telemetry.json").write_text(
            json.dumps(telemetry_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        cycle_idx = len(store.snapshot_state().get("changelog") or []) + 1
        maint_tree = store.root / "maint_runs" / f"cycle_{cycle_idx:04d}_v{batch_idx:04d}"
        if maint_tree.exists():
            _safe_rmtree(maint_tree)
        maint_tree.mkdir(parents=True, exist_ok=True)

        total_turns = 0
        total_cost = 0.0
        last_status = "completed"
        last_note = ""
        repair_attempted = False

        task_prompt = (
            f"Maintain `./tools` after Batch #{batch_idx} ({len(eff_tids)} tasks).\n"
            f"Python interpreter for ML/replay tests: `{python_exe or sys.executable}`.\n"
            "Start by reading `BATCH_DIGEST.md`, `TOOL_TELEMETRY.md`, and `tools/INDEX.md`.\n"
            "Diagnose the top 1-2 recurring pain points or broken/unused tools, update `./tools`, "
            "run ALL replay tests under `./tools/tests/test_*.py` against real snapshots in `$BTLS_SNAPSHOTS_DIR`, "
            "update `./tools/INDEX.md`, and summarize your changes."
        )

        base_extra_env: dict[str, str] = dict(extra_env or {})
        base_extra_env["BTLS_SNAPSHOTS_DIR"] = str(store.snapshots_dir)
        if python_exe:
            py_abs = os.path.abspath(python_exe)
            py_bin = str(Path(py_abs).parent)
            prev_path = base_extra_env.get("PATH") or os.environ.get("PATH", "")
            if py_bin not in prev_path.split(":"):
                base_extra_env["PATH"] = f"{py_bin}:{prev_path}" if prev_path else py_bin
            prev_prep = base_extra_env.get("BTLS_PREPEND_PATH", "")
            if py_bin not in prev_prep.split(":"):
                base_extra_env["BTLS_PREPEND_PATH"] = f"{py_bin}:{prev_prep}" if prev_prep else py_bin
            base_extra_env["BTLS_PYTHON"] = py_abs

        def _run_librarian(
            prompt_txt: str,
            run_id: str,
            *,
            turns_limit: int = max_turns,
            time_limit_s: float = max_time_s,
        ) -> Any:
            # Cap single shell command so one hung replay test never swallows Librarian's entire wall-clock budget.
            lib_cmd_timeout = min(60, max(20, int(time_limit_s // 4)))
            cfg = RunConfig(
                model=m,
                provider=p,
                api_base=base,
                api_key=key,
                workdir=staging_root,
                session_dir=maint_tree / "runs" / run_id,
                tree_dir=maint_tree,
                run_id=run_id,
                max_turns=turns_limit,
                max_time_s=time_limit_s,
                deadline_ts=time.time() + time_limit_s,
                default_cmd_timeout_s=lib_cmd_timeout,
                max_cost_usd=max_cost_usd,
                tree_max_cost_usd=max_cost_usd,
                traces_store_dir=store.root,
                extra_env=dict(base_extra_env),
                system_prompt_override=sys_prompt,
                quiet=quiet,
            )
            return AgentRunner(cfg, adapter=adapter).run(prompt_txt)

        def _run_commit_gate() -> CommitGateResult:
            analysis_pre = analyze_tools_package(
                staged_tools,
                max_depth=max_composition_depth,
                max_llm_nesting_depth=max_llm_nesting_depth,
            )
            needs_bridge = any(info.uses_llm or info.uses_agent for info in analysis_pre.modules.values())
            if not needs_bridge:
                return validate_tools_commit(
                    before_tools_dir=store.tools_dir,
                    staged_tools_dir=staged_tools,
                    snapshots_dir=store.snapshots_dir,
                    max_active_tools=max_active_tools,
                    max_changes_per_batch=max_changes_per_batch,
                    max_composition_depth=max_composition_depth,
                    max_llm_nesting_depth=max_llm_nesting_depth,
                    max_tool_lines=max_tool_lines,
                    test_timeout_s=test_timeout_s,
                    python_exe=python_exe,
                    extra_env=dict(base_extra_env),
                )
            # Spin up a temporary ToolBridgeServer + CLI shim so replay tests for `llm()`/`agent()` tools work cleanly!
            from .agent import ensure_cli_shim, ensure_pylib_sdk
            from .ledger import TreeLedger
            from .toolbridge import ToolBridgeServer, ToolRegistry

            gate_pylib = maint_tree / ".gate_pylib"
            ensure_pylib_sdk(gate_pylib)
            gate_bin = ensure_cli_shim(maint_tree)
            gate_bridge = ToolBridgeServer(
                tree_dir=maint_tree,
                pylib_dir=gate_pylib,
                registry=ToolRegistry(),
                ledger=TreeLedger(maint_tree),
                default_provider=p,
                default_model=m,
                default_api_base=base,
                default_api_key=key,
                stream=False,
                tree_max_cost_usd=max_cost_usd,
                deadline_ts=time.time() + max_time_s,
                workdir=staging_root,
                traces=store.traces,
            )
            gate_bridge.start()
            try:
                extra_gate_env = dict(base_extra_env)
                prev_p = extra_gate_env.get("PATH") or os.environ.get("PATH", "")
                extra_gate_env["PATH"] = f"{gate_bin}:{prev_p}" if prev_p else str(gate_bin)
                extra_gate_env.update(
                    {
                        "BTLS_BRIDGE_SOCK": str(gate_bridge.socket_path),
                        "BTLS_BRIDGE_TOKEN": gate_bridge.token,
                        "BTLS_RUN_ID": "commit_gate",
                        "BTLS_TREE_DIR": str(maint_tree),
                        "BTLS_MODEL": m,
                        "BTLS_PROVIDER": p,
                        "BTLS_API_BASE": base,
                        "BTLS_API_KEY": key,
                        "BTLS_DEPTH": "0",
                        "BTLS_MAX_DEPTH": str(max(2, max_llm_nesting_depth + 1)),
                        "PYTHONPATH": f"{gate_pylib}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
                    }
                )
                return validate_tools_commit(
                    before_tools_dir=store.tools_dir,
                    staged_tools_dir=staged_tools,
                    snapshots_dir=store.snapshots_dir,
                    max_active_tools=max_active_tools,
                    max_changes_per_batch=max_changes_per_batch,
                    max_composition_depth=max_composition_depth,
                    max_llm_nesting_depth=max_llm_nesting_depth,
                    max_tool_lines=max_tool_lines,
                    test_timeout_s=test_timeout_s,
                    python_exe=python_exe,
                    extra_env=extra_gate_env,
                )
            finally:
                gate_bridge.stop()

        res1 = _run_librarian(task_prompt, "librarian")
        total_turns += res1.turns
        total_cost = res1.tree_cost_usd
        last_status = res1.status
        last_note = res1.final_text

        gate = _run_commit_gate()

        # 1-shot repair pass if commit gate rejected (including near-complete edits that hit time/turn cap)
        if not gate.ok and repair_on_gate_fail and last_status in ("completed", "time_exceeded", "max_turns"):
            repair_attempted = True
            err_bullet = "\n".join(f"- {e}" for e in gate.errors)
            dur_note = ""
            if gate.test_durations:
                dur_note = (
                    "Observed test runtimes: "
                    + ", ".join(f"{k}={v:.1f}s" for k, v in sorted(gate.test_durations.items()))
                    + f" (hard limit {test_timeout_s}s).\n"
                )
            repair_prompt = (
                "The automated Commit Gate REJECTED your staged `./tools` changes for the following reasons:\n"
                f"{err_bullet}\n\n"
                f"Python interpreter for ML/replay tests: `{python_exe or sys.executable}`.\n"
                f"{dur_note}"
                "Fix EVERY issue above in `./tools` quickly and surgically, re-run all tests under `./tools/tests/test_*.py` "
                f"with `{python_exe or sys.executable}`, and summarize the fix."
            )
            repair_time_s = min(210.0, max(90.0, max_time_s * 0.45))
            repair_turns = min(18, max_turns)
            res2 = _run_librarian(
                repair_prompt,
                "librarian_repair",
                turns_limit=repair_turns,
                time_limit_s=repair_time_s,
            )
            total_turns += res2.turns
            # Both runs share `maint_tree`'s TreeLedger, so `res2.tree_cost_usd` already includes `res1`.
            total_cost = max(total_cost, res2.tree_cost_usd)
            last_status = res2.status
            if res2.final_text:
                last_note = res2.final_text
            gate = _run_commit_gate()

        committed = False
        if last_status == "failed" and total_cost == 0.0:
            gate = CommitGateResult(
                ok=False,
                errors=[f"Librarian run aborted with transport/API error ({last_status}); skipped commit."],
            )
        elif gate.ok:
            store.finalize_batch_telemetry(
                staged_tools_dir=staged_tools,
                gate=gate,
                task_ids=eff_tids,
                note=last_note,
            )
            committed = True
        if not committed:
            with store._locked() as data:
                if last_status != "failed" or total_cost > 0.0:
                    data["last_maintain_task_count"] = len(data.get("tasks") or {})
                    # Keep pending queue bounded & reset batch counters so rejected cycles don't snowball
                    pend = list(data.get("pending_task_ids") or [])
                    if len(pend) > 12:
                        data["pending_task_ids"] = pend[-12:]
                    for cur in (data.get("tools_telemetry") or {}).values():
                        cur["batch_direct_uses"] = 0
                        cur["batch_nested_uses"] = 0
                        cur["batch_failures"] = 0
                if gate.test_durations:
                    td_map = dict(data.get("test_durations") or {})
                    td_map.update(gate.test_durations)
                    data["test_durations"] = td_map
                data["changelog"].append(
                    {
                        "batch": batch_idx,
                        "ts": time.time(),
                        "task_ids": eff_tids,
                        "gate_ok": False,
                        "errors": gate.errors,
                        "test_durations": dict(gate.test_durations),
                        "module_lines": dict(gate.module_lines),
                        "note": last_note[:400],
                    }
                )

        return MaintainResult(
            committed=committed,
            batch_num=batch_idx,
            librarian_status=last_status,
            librarian_turns=total_turns,
            librarian_cost_usd=total_cost,
            gate=gate,
            note=last_note,
            repair_attempted=repair_attempted,
        )
    finally:
        _safe_rmtree(staging_root)


def maybe_auto_maintain(
    store_dir: Path,
    *,
    batch_size: int,
    model: str | None = None,
    provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    max_active_tools: int = 10,
    max_changes_per_batch: int = 2,
    max_composition_depth: int = 3,
    max_tool_lines: int = 400,
    test_timeout_s: int = 60,
    python_exe: str | None = None,
    adapter: ProviderAdapter | None = None,
    quiet: bool = False,
) -> MaintainResult | None:
    """Non-blocking concurrency-safe trigger for automatic Librarian maintenance every `batch_size` tasks."""
    if batch_size <= 0:
        return None
    store = ToolStore(store_dir)
    mlock_path = store.root / ".maintain.lock"
    store.root.mkdir(parents=True, exist_ok=True)
    tlock = _thread_lock_for(mlock_path)
    if not tlock.acquire(blocking=False):
        return None
    try:
        with open(mlock_path, "a+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            try:
                st = store.snapshot_state()
                pending = list(st.get("pending_task_ids") or [])
                total_tasks = len(st.get("tasks") or {})
                last_cnt = int(st.get("last_maintain_task_count") or 0)
                if len(pending) < batch_size or (total_tasks - last_cnt) < batch_size:
                    return None
                return maintain_tools(
                    store.root,
                    model=model,
                    provider=provider,
                    api_base=api_base,
                    api_key=api_key,
                    max_active_tools=max_active_tools,
                    max_changes_per_batch=max_changes_per_batch,
                    max_composition_depth=max_composition_depth,
                    max_tool_lines=max_tool_lines,
                    test_timeout_s=test_timeout_s,
                    python_exe=python_exe,
                    adapter=adapter,
                    quiet=quiet,
                )
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        tlock.release()
