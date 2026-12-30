"""Minimal OS agent loop with host verification, auto-telemetry, and persistent store recording."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import RunConfig, resolve_pricing
from .ledger import EventJournal, TreeLedger
from .meter import format_meter_line
from .prompt import bash_tool_schema, build_system_prompt
from .providers import ProviderAdapter, ProviderError, ToolCall, create_adapter
from .pykernel import make_kernel_socket_path, shutdown_kernel
from .shell import ShellExecutor
from .toolbridge import ToolBridgeServer, ToolRegistry
from .tools_pkg import (
    ensure_telemetry_sitecustomize,
    ensure_tools_package_skeleton,
    read_tools_index,
)
from .traces import TraceArchive
from .transcript import TranscriptStore, estimate_context_tokens


@dataclass
class VerificationResult:
    passed: bool
    score: float
    exit_code: int
    output: str
    duration_s: float
    metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 6),
            "exit_code": self.exit_code,
            "output": self.output[:2000],
            "duration_s": round(self.duration_s, 3),
            "metrics": self.metrics,
        }


@dataclass
class RunResult:
    run_id: str
    status: str  # completed | max_turns | budget_exceeded | time_exceeded | max_depth_exceeded | failed
    final_text: str
    turns: int
    transcript_edits: int
    input_tokens: int
    cached_input_tokens: int
    cache_write_tokens: int
    output_tokens: int
    cost_usd: float
    tree_cost_usd: float
    duration_s: float
    session_dir: str
    tree_dir: str
    out_path: str | None = None
    error: str | None = None
    llm_ops_count: int = 0
    llm_ops_input_tokens: int = 0
    llm_ops_cached_input_tokens: int = 0
    llm_ops_output_tokens: int = 0
    llm_ops_cost_usd: float = 0.0
    tool_calls_count: int = 0
    verified_passed: bool | None = None
    verified_score: float | None = None
    verification: dict[str, Any] | None = None
    store_record: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "final_text": self.final_text,
            "turns": self.turns,
            "transcript_edits": self.transcript_edits,
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "tree_cost_usd": round(self.tree_cost_usd, 6),
            "llm_ops_count": self.llm_ops_count,
            "llm_ops_input_tokens": self.llm_ops_input_tokens,
            "llm_ops_cached_input_tokens": self.llm_ops_cached_input_tokens,
            "llm_ops_output_tokens": self.llm_ops_output_tokens,
            "llm_ops_cost_usd": round(self.llm_ops_cost_usd, 6),
            "tool_calls_count": self.tool_calls_count,
            "duration_s": round(self.duration_s, 3),
            "session_dir": self.session_dir,
            "tree_dir": self.tree_dir,
            "out_path": self.out_path,
            "error": self.error,
            "verified_passed": self.verified_passed,
            "verified_score": self.verified_score,
            "verification": self.verification,
            "store_record": self.store_record,
        }


def ensure_pylib_sdk(pylib_dir: Path) -> Path:
    """Create `<pylib_dir>/btls_sdk.py` so scripts can `from btls_sdk import ...` directly."""
    pylib_dir.mkdir(parents=True, exist_ok=True)
    sdk_shim = pylib_dir / "btls_sdk.py"
    code = (
        '"""Shim exposing btls_sdk directly on PYTHONPATH inside btls sessions."""\n'
        "from btls.sdk import agent, checkpoint, llm, memory, parallel, state, tools, traces\n\n"
        '__all__ = ["llm", "agent", "parallel", "tools", "traces", "checkpoint", "memory", "state"]\n'
    )
    if not sdk_shim.is_file() or sdk_shim.read_text(encoding="utf-8") != code:
        sdk_shim.write_text(code, encoding="utf-8")
    return pylib_dir


def _read_manifest_namespaces(pylib_dir: Path) -> dict[str, int]:
    manifest = pylib_dir / "btls_tools" / "_manifest.json"
    if not manifest.is_file():
        return {}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        ns = data.get("namespaces")
        if isinstance(ns, dict):
            return {str(k): int(v) for k, v in ns.items()}
    except Exception:
        pass
    return {}


def ensure_cli_shim(tree_dir: Path) -> Path:
    """Create a tiny `btls` executable shim inside tree_dir/.bin so bash calls to `btls`
    always resolve to the exact Python interpreter & source tree running this process."""
    bin_dir = tree_dir / ".bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim = bin_dir / "btls"
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    py_exe = sys.executable
    script = (
        "#!/usr/bin/env bash\n"
        f'export PYTHONPATH="{pkg_parent}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        f'exec "{py_exe}" -m btls "$@"\n'
    )
    if not shim.is_file() or shim.read_text(encoding="utf-8") != script:
        shim.write_text(script, encoding="utf-8")
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def run_host_verifier(
    verify_cmd: str,
    *,
    workdir: Path,
    timeout_s: int = 180,
) -> VerificationResult:
    """Execute a host-side deterministic verifier completely outside agent control."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            ["bash", "-lc", verify_cmd],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        rc = proc.returncode
        combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    except subprocess.TimeoutExpired as exc:
        rc = 124
        combined = f"verifier timed out after {timeout_s}s: {exc}"
    dur = time.monotonic() - t0

    passed = rc == 0
    score = 1.0 if passed else 0.0
    parsed_metrics: dict[str, Any] | None = None

    raw_out = combined.strip()
    if raw_out:
        candidates = [raw_out]
        i, j = raw_out.find("{"), raw_out.rfind("}")
        if i != -1 and j > i:
            candidates.append(raw_out[i : j + 1])
        for cand in candidates:
            try:
                obj = json.loads(cand)
                if isinstance(obj, dict):
                    parsed_metrics = obj
                    if isinstance(obj.get("passed"), bool):
                        passed = (rc == 0) and obj["passed"]
                    elif isinstance(obj.get("valid"), bool):
                        passed = (rc == 0) and obj["valid"]
                    for skey in ("score", "normalized_score", "pr_auc", "accuracy", "macro_f1", "solve_rate_400", "roc_auc"):
                        if isinstance(obj.get(skey), (int, float)) and not isinstance(obj.get(skey), bool):
                            score = float(obj[skey])
                            break
                    else:
                        score = 1.0 if passed else 0.0
                    break
            except Exception:
                continue

    return VerificationResult(
        passed=passed,
        score=score,
        exit_code=rc,
        output=combined[:2000],
        duration_s=dur,
        metrics=parsed_metrics,
    )


class AgentRunner:
    """The minimal observe-reason-act OS loop.

    Online agent focuses solely on solving the task with direct bash/Python, optional
    Librarian-maintained `tools/` package (with automatic zero-overhead call telemetry),
    workspace checkpoints, and raw trace search.
    """

    def __init__(
        self,
        config: RunConfig,
        *,
        adapter: ProviderAdapter | None = None,
        out_path: Path | None = None,
    ) -> None:
        self.cfg = config
        self.out_path = out_path
        self.pricing = resolve_pricing(config.model)
        self.ledger = TreeLedger(config.tree_dir)
        self.journal = EventJournal(config.session_dir)
        self.transcript = TranscriptStore(config.session_dir, config.provider)
        self._cmd_log_seq = 0
        self.adapter = adapter or create_adapter(
            provider=config.provider,
            model=config.model,
            api_base=config.api_base,
            api_key=config.api_key,
            max_tokens=config.max_tokens,
            reasoning_effort=config.reasoning_effort,
            request_timeout_s=config.request_timeout_s,
            stream=config.stream,
            extra_headers=config.extra_headers,
        )

    def _build_shell_env(
        self,
        *,
        pylib_dir: Path,
        bridge_sock: str,
        bridge_token: str,
        py_sock: Path,
        tools_pkg_dir: Path | None,
    ) -> dict[str, str]:
        bin_dir = ensure_cli_shim(self.cfg.tree_dir)
        artifacts_dir = self.cfg.tree_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        pkg_parent = str(Path(__file__).resolve().parent.parent)

        env = dict(os.environ)
        prev_path = env.get("PATH", "")
        env["PATH"] = f"{bin_dir}:{prev_path}" if prev_path else str(bin_dir)

        prev_pypath = env.get("PYTHONPATH", "")
        py_entries = [str(pylib_dir)]
        if tools_pkg_dir is not None:
            py_entries.append(str(tools_pkg_dir.parent))
        py_entries.append(pkg_parent)
        if prev_pypath:
            py_entries.append(prev_pypath)
        env["PYTHONPATH"] = ":".join(py_entries)

        env["BTLS_SESSION"] = str(self.cfg.session_dir)
        env["BTLS_TRANSCRIPT"] = str(self.transcript.path)
        env["BTLS_TOOL_EVENTS"] = str(self.cfg.session_dir / "tool_events.jsonl")
        env["BTLS_RUN_ID"] = self.cfg.run_id
        env["BTLS_TREE_DIR"] = str(self.cfg.tree_dir)
        env["BTLS_LEDGER"] = str(self.ledger.ledger_path)
        env["BTLS_ARTIFACTS"] = str(artifacts_dir)
        env["BTLS_DEPTH"] = str(self.cfg.depth)
        env["BTLS_MAX_DEPTH"] = str(self.cfg.max_depth)
        env["BTLS_WORKDIR"] = str(self.cfg.workdir)
        env["BTLS_PROVIDER"] = self.cfg.provider
        env["BTLS_MODEL"] = self.cfg.model
        env["BTLS_API_BASE"] = self.cfg.api_base
        env["BTLS_PYLIB"] = str(pylib_dir)
        env["BTLS_TOOLS_DIR"] = str(pylib_dir / "btls_tools")
        env["BTLS_BRIDGE_SOCK"] = bridge_sock
        env["BTLS_BRIDGE_TOKEN"] = bridge_token
        env["BTLS_PY_SOCK"] = str(py_sock)
        if self.cfg.task_id:
            env["BTLS_TASK_ID"] = self.cfg.task_id
        if self.cfg.store_dir is not None:
            env["BTLS_STORE"] = str(self.cfg.store_dir)
        if tools_pkg_dir is not None:
            env["BTLS_TOOLS_PKG"] = str(tools_pkg_dir)
        if not self.cfg.stream:
            env["BTLS_NO_STREAM"] = "1"
        if self.cfg.api_key:
            env["BTLS_API_KEY"] = self.cfg.api_key
        if self.cfg.reasoning_effort:
            env["BTLS_REASONING_EFFORT"] = self.cfg.reasoning_effort
        if self.cfg.tree_max_cost_usd is not None:
            env["BTLS_TREE_MAX_COST"] = str(self.cfg.tree_max_cost_usd)
        if self.cfg.deadline_ts is not None:
            env["BTLS_DEADLINE"] = str(self.cfg.deadline_ts)
        if self.cfg.extra_env:
            for k, v in self.cfg.extra_env.items():
                env[str(k)] = str(v)
        if env.get("BTLS_STRIP_PROXY") == "1":
            for pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY", "ftp_proxy", "FTP_PROXY"):
                env.pop(pk, None)
        return env

    def _log_stderr(self, msg: str) -> None:
        if not self.cfg.quiet:
            print(msg, file=sys.stderr, flush=True)

    def _execute_tool_call(self, shell: ShellExecutor, tc: ToolCall) -> str:
        if tc.name != "bash":
            return f"[error] unknown tool '{tc.name}'. Only 'bash' is available."
        if tc.parse_error or tc.arguments is None:
            return f"[error] invalid arguments for bash: {tc.parse_error or 'expected object'}"
        command = tc.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return "[error] 'command' must be a non-empty string."
        timeout_s = tc.arguments.get("timeout_s")
        res = shell.run(command, timeout_s=timeout_s)

        self._cmd_log_seq += 1
        cmd_path: str | None = None
        if len(command) > 4000:
            cdir = self.cfg.session_dir / "commands"
            cdir.mkdir(parents=True, exist_ok=True)
            cf = cdir / f"cmd_{self._cmd_log_seq:04d}.sh"
            cf.write_text(command, encoding="utf-8")
            cmd_path = str(cf)

        self.journal.emit(
            "bash",
            command=command[:4000],
            command_path=cmd_path,
            exit_code=res.exit_code,
            timed_out=res.timed_out,
            timeout_s=res.timeout_s,
            duration_s=round(res.duration_s, 3),
            truncated=res.truncated,
            full_output_path=res.full_output_path,
            output_tail=res.output[-1200:] if res.output else "",
        )
        return res.format_for_model()

    def run(self, task_prompt: str) -> RunResult:
        started = time.monotonic()
        self.cfg.session_dir.mkdir(parents=True, exist_ok=True)
        self.cfg.tree_dir.mkdir(parents=True, exist_ok=True)

        meta_path = self.cfg.session_dir / "meta.json"
        meta_path.write_text(
            json.dumps(self.cfg.to_metadata(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        if self.cfg.depth > self.cfg.max_depth:
            err = f"max recursion depth exceeded ({self.cfg.depth} > {self.cfg.max_depth})"
            self.ledger.register_run(
                run_id=self.cfg.run_id,
                parent_run_id=self.cfg.parent_run_id,
                name=self.cfg.name,
                depth=self.cfg.depth,
                model=self.cfg.model,
                provider=self.cfg.provider,
                workdir=str(self.cfg.workdir),
                session_dir=str(self.cfg.session_dir),
                prompt_preview=task_prompt,
                out_path=str(self.out_path) if self.out_path else None,
            )
            self.ledger.finish_run(run_id=self.cfg.run_id, status="max_depth_exceeded", error=err)
            self.journal.emit("run_end", status="max_depth_exceeded", error=err)
            return RunResult(
                run_id=self.cfg.run_id,
                status="max_depth_exceeded",
                final_text="",
                turns=0,
                transcript_edits=0,
                input_tokens=0,
                cached_input_tokens=0,
                cache_write_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                tree_cost_usd=self.ledger.summary_for(self.cfg.run_id).tree_cost_usd,
                duration_s=time.monotonic() - started,
                session_dir=str(self.cfg.session_dir),
                tree_dir=str(self.cfg.tree_dir),
                out_path=str(self.out_path) if self.out_path else None,
                error=err,
            )

        self.ledger.register_run(
            run_id=self.cfg.run_id,
            parent_run_id=self.cfg.parent_run_id,
            name=self.cfg.name,
            depth=self.cfg.depth,
            model=self.cfg.model,
            provider=self.cfg.provider,
            workdir=str(self.cfg.workdir),
            session_dir=str(self.cfg.session_dir),
            prompt_preview=task_prompt,
            out_path=str(self.out_path) if self.out_path else None,
        )
        self.journal.emit("run_start", run_id=self.cfg.run_id, depth=self.cfg.depth, model=self.cfg.model)

        # Prepare Librarian-maintained plain `tools/` package if configured
        tools_pkg_dir = self.cfg.effective_tools_dir()
        tools_index = ""
        if tools_pkg_dir is not None:
            ensure_tools_package_skeleton(tools_pkg_dir)
            tools_index = read_tools_index(tools_pkg_dir)

        trace_root = self.cfg.store_dir or self.cfg.traces_store_dir
        trace_archive = TraceArchive(trace_root) if trace_root else None
        trace_count = trace_archive.stats()["total_traces"] if trace_archive is not None else 0

        # Start host-side ToolBridgeServer (or inherit parent's bridge across orchestration tree)
        py_sock = make_kernel_socket_path(self.cfg.run_id)
        bridge: ToolBridgeServer | None = None
        owns_bridge = False
        inherited_sock = os.environ.get("BTLS_BRIDGE_SOCK")

        if (
            self.cfg.parent_run_id is not None
            and not self.cfg.tool_sources
            and inherited_sock
            and Path(inherited_sock).exists()
        ):
            pylib_dir = Path(os.environ.get("BTLS_PYLIB") or (self.cfg.tree_dir / ".pylib")).resolve()
            ensure_pylib_sdk(pylib_dir)
            if tools_pkg_dir is not None:
                ensure_telemetry_sitecustomize(pylib_dir)
            bridge_sock = inherited_sock
            bridge_token = os.environ.get("BTLS_BRIDGE_TOKEN", "")
            tool_namespaces = _read_manifest_namespaces(pylib_dir)
        else:
            pylib_dir = (
                (self.cfg.tree_dir / ".pylib")
                if self.cfg.parent_run_id is None
                else (self.cfg.session_dir / ".pylib")
            )
            ensure_pylib_sdk(pylib_dir)
            if tools_pkg_dir is not None:
                ensure_telemetry_sitecustomize(pylib_dir)
            registry = ToolRegistry()
            try:
                for src in self.cfg.tool_sources:
                    registry.load_source(src)
                bridge = ToolBridgeServer(
                    tree_dir=self.cfg.tree_dir,
                    pylib_dir=pylib_dir,
                    registry=registry,
                    ledger=self.ledger,
                    default_provider=self.cfg.provider,
                    default_model=self.cfg.model,
                    default_api_base=self.cfg.api_base,
                    default_api_key=self.cfg.api_key,
                    stream=self.cfg.stream,
                    tree_max_cost_usd=self.cfg.tree_max_cost_usd,
                    deadline_ts=self.cfg.deadline_ts,
                    workdir=self.cfg.workdir,
                    traces=trace_archive,
                )
                bridge.start()
            except BaseException:
                registry.close()
                raise
            owns_bridge = True
            bridge_sock = str(bridge.socket_path)
            bridge_token = bridge.token
            tool_namespaces = registry.namespaces()

        system_prompt = build_system_prompt(
            provider=self.cfg.provider,
            transcript_path=str(self.transcript.path),
            tree_dir=str(self.cfg.tree_dir),
            depth=self.cfg.depth,
            max_depth=self.cfg.max_depth,
            model=self.cfg.model,
            default_timeout_s=self.cfg.default_cmd_timeout_s,
            max_timeout_s=self.cfg.max_cmd_timeout_s,
            tool_namespaces=tool_namespaces,
            tools_index=tools_index,
            trace_count=trace_count,
            override=self.cfg.system_prompt_override,
        )
        tool_spec = bash_tool_schema(
            default_timeout_s=self.cfg.default_cmd_timeout_s,
            max_timeout_s=self.cfg.max_cmd_timeout_s,
        )
        shell = ShellExecutor(
            workdir=self.cfg.workdir,
            session_dir=self.cfg.session_dir,
            env=self._build_shell_env(
                pylib_dir=pylib_dir,
                bridge_sock=bridge_sock,
                bridge_token=bridge_token,
                py_sock=py_sock,
                tools_pkg_dir=tools_pkg_dir,
            ),
            default_timeout_s=self.cfg.default_cmd_timeout_s,
            max_timeout_s=self.cfg.max_cmd_timeout_s,
            max_output_chars=self.cfg.max_output_chars,
            deadline_ts=self.cfg.deadline_ts,
        )

        messages: list[dict[str, Any]] = [self.adapter.make_user_message(task_prompt)]
        self.transcript.save(messages, mark_good=True, snapshot_turn=0)

        turns = 0
        total_in = 0
        total_cached = 0
        total_cache_write = 0
        total_out = 0
        total_cost = 0.0
        final_text = ""
        status = "completed"
        error_msg: str | None = None

        try:
            while True:
                b_status, b_reason = self.ledger.check_boundaries(
                    run_id=self.cfg.run_id,
                    max_cost_usd=self.cfg.max_cost_usd,
                    tree_max_cost_usd=self.cfg.tree_max_cost_usd,
                    deadline_ts=self.cfg.deadline_ts,
                )
                if b_status is not None:
                    status = b_status
                    error_msg = b_reason
                    self._log_stderr(f"[{self.cfg.run_id}] stopped: {b_reason}")
                    break

                if turns >= self.cfg.max_turns:
                    status = "max_turns"
                    error_msg = f"reached max_turns ({self.cfg.max_turns})"
                    self._log_stderr(f"[{self.cfg.run_id}] stopped: {error_msg}")
                    break

                messages, pre_edit = self.transcript.adopt_if_edited(messages)
                if pre_edit is not None:
                    self.journal.emit(
                        "transcript_edit",
                        when="pre_turn",
                        status=pre_edit.status,
                        items_before=pre_edit.items_before,
                        items_after=pre_edit.items_after,
                        error=pre_edit.error,
                    )

                turns += 1

                if self.cfg.deadline_ts is not None:
                    rem = int(self.cfg.deadline_ts - time.time())
                    self.adapter.request_timeout_s = max(15, min(self.cfg.request_timeout_s, rem + 5))

                try:
                    resp = self.adapter.call(
                        system_prompt=system_prompt,
                        messages=messages,
                        tool_spec=tool_spec,
                    )
                except ProviderError as exc:
                    if self.transcript.edited_pending and exc.rejects_transcript():
                        reverted = self.transcript.revert_to_last_good()
                        if reverted is not None:
                            revert_note = (
                                f"[harness] API rejected your edited transcript.json "
                                f"({exc}); reverted to the last accepted transcript."
                            )
                            self.journal.emit("transcript_revert", error=str(exc))
                            messages = self.adapter.append_note_message(reverted, revert_note)
                            self.transcript.save(messages, mark_good=True)
                            resp = self.adapter.call(
                                system_prompt=system_prompt,
                                messages=messages,
                                tool_spec=tool_spec,
                            )
                        else:
                            raise
                    else:
                        raise

                if self.transcript.edited_pending:
                    self.transcript.save(messages, mark_good=True)

                total_in += resp.usage.input_tokens
                total_cached += resp.usage.cached_input_tokens
                total_cache_write += resp.usage.cache_write_tokens
                total_out += resp.usage.output_tokens
                if self.pricing is not None:
                    total_cost += self.pricing.cost_usd(
                        input_tokens=resp.usage.input_tokens,
                        cached_input_tokens=resp.usage.cached_input_tokens,
                        cache_write_tokens=resp.usage.cache_write_tokens,
                        output_tokens=resp.usage.output_tokens,
                    )

                messages.extend(resp.assistant_items)
                self.journal.emit(
                    "model_turn",
                    turn=turns,
                    tool_calls=len(resp.tool_calls),
                    input_tokens=resp.usage.input_tokens,
                    cached_input_tokens=resp.usage.cached_input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    cost_usd=round(total_cost, 6),
                    stop_reason=resp.stop_reason,
                )

                if not resp.tool_calls:
                    final_text = resp.text
                    ctx_tok = estimate_context_tokens(messages)
                    self.transcript.save(messages, mark_good=True, snapshot_turn=turns)
                    self.ledger.record_turn(
                        run_id=self.cfg.run_id,
                        turns=turns,
                        transcript_edits=self.transcript.edit_count,
                        context_tokens=ctx_tok,
                        input_tokens=total_in,
                        cached_input_tokens=total_cached,
                        cache_write_tokens=total_cache_write,
                        output_tokens=total_out,
                        cost_usd=total_cost,
                    )
                    break

                tool_results: list[tuple[ToolCall, str]] = []
                for tc in resp.tool_calls:
                    out = self._execute_tool_call(shell, tc)
                    tool_results.append((tc, out))

                notes: list[str] = []
                provisional_messages = list(messages)
                provisional_results = self.adapter.make_tool_result_items(tool_results, [])
                provisional_messages.extend(provisional_results)

                adopted_messages, mid_edit = self.transcript.adopt_if_edited(provisional_messages)
                if mid_edit is not None:
                    notes.append(mid_edit.note)
                    self.journal.emit(
                        "transcript_edit",
                        when="mid_turn",
                        status=mid_edit.status,
                        items_before=mid_edit.items_before,
                        items_after=mid_edit.items_after,
                        tail_kept=mid_edit.tail_kept,
                        error=mid_edit.error,
                    )

                ctx_tok = estimate_context_tokens(adopted_messages)
                self.ledger.record_turn(
                    run_id=self.cfg.run_id,
                    turns=turns,
                    transcript_edits=self.transcript.edit_count,
                    context_tokens=ctx_tok,
                    input_tokens=total_in,
                    cached_input_tokens=total_cached,
                    cache_write_tokens=total_cache_write,
                    output_tokens=total_out,
                    cost_usd=total_cost,
                )
                tree_sum = self.ledger.summary_for(self.cfg.run_id)
                meter_line = format_meter_line(
                    turn=turns,
                    max_turns=self.cfg.max_turns,
                    context_tokens=ctx_tok,
                    input_tokens=total_in,
                    cached_input_tokens=total_cached,
                    output_tokens=total_out,
                    self_cost_usd=total_cost,
                    cost_known=self.pricing is not None,
                    elapsed_s=time.monotonic() - started,
                    max_time_s=self.cfg.max_time_s,
                    max_cost_usd=self.cfg.max_cost_usd,
                    tree_max_cost_usd=self.cfg.tree_max_cost_usd,
                    tree=tree_sum,
                )
                footer_lines = [*notes, meter_line]

                final_result_items = self.adapter.make_tool_result_items(tool_results, footer_lines)
                prefix_len = len(adopted_messages) - len(provisional_results)

                if self.transcript.edited_pending:
                    unedited_completed = list(messages) + self.adapter.make_tool_result_items(
                        tool_results, [meter_line]
                    )
                    self.transcript.save_last_good(unedited_completed)

                messages = adopted_messages[:prefix_len] + final_result_items
                self.transcript.save(
                    messages,
                    mark_good=not self.transcript.edited_pending,
                    snapshot_turn=turns,
                )
                self._log_stderr(f"[{self.cfg.run_id}] {meter_line}")

        except Exception as exc:
            status = "failed"
            error_msg = str(exc)
            self.journal.emit("error", error=error_msg)
            self._log_stderr(f"[{self.cfg.run_id}] error: {error_msg}")
        finally:
            shutdown_kernel(py_sock)
            if owns_bridge and bridge is not None:
                bridge.stop()

        duration_s = time.monotonic() - started
        if self.out_path is not None and final_text:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self.out_path.write_text(final_text + "\n", encoding="utf-8")

        self.ledger.finish_run(
            run_id=self.cfg.run_id,
            status=status,
            result_preview=final_text,
            error=error_msg,
        )
        tree_sum = self.ledger.summary_for(self.cfg.run_id)
        self.journal.emit(
            "run_end",
            status=status,
            turns=turns,
            cost_usd=round(total_cost, 6),
            tree_cost_usd=round(tree_sum.tree_cost_usd, 6),
            llm_ops_count=tree_sum.llm_ops_count,
            tool_calls_count=tree_sum.tool_calls_count,
        )

        # Host-side objective deterministic verification (strictly post-run, outside agent control)
        ver_res: VerificationResult | None = None
        if self.cfg.verify_cmd and self.cfg.parent_run_id is None:
            ver_res = run_host_verifier(
                self.cfg.verify_cmd,
                workdir=self.cfg.workdir,
                timeout_s=self.cfg.verify_timeout_s,
            )
            (self.cfg.session_dir / "verification.json").write_text(
                json.dumps(ver_res.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self.journal.emit(
                "verification",
                passed=ver_res.passed,
                score=ver_res.score,
                exit_code=ver_res.exit_code,
                duration_s=round(ver_res.duration_s, 3),
            )

        # Record completed root run + read-only workspace snapshot + telemetry into ToolStore
        # Skip recording pure pre-turn transport/API failures (status="failed", cost=0, turns<=1)
        # so `--resume` automatically retries them after an API outage.
        st_rec: dict[str, Any] | None = None
        transport_abort = status == "failed" and total_cost == 0.0 and turns <= 1 and total_out == 0
        if self.cfg.store_dir is not None and self.cfg.auto_record and self.cfg.parent_run_id is None and not transport_abort:
            try:
                from .store import ToolStore, maybe_auto_maintain

                store = ToolStore(self.cfg.store_dir)
                rec = store.record_task_run(
                    tree_dir=self.cfg.tree_dir,
                    workdir=self.cfg.workdir,
                    task_id=self.cfg.task_id,
                    verified_passed=ver_res.passed if ver_res is not None else None,
                    verified_score=ver_res.score if ver_res is not None else None,
                    verified_output=ver_res.output if ver_res is not None else "",
                    max_snapshots=self.cfg.max_snapshots,
                )
                st_rec = {
                    "task_id": rec["task_id"],
                    "trace_id": rec["trace_id"],
                    "snapshot_dir": rec["snapshot_dir"],
                    "tools_used": rec["tools_used"],
                    "pitfall_count": len(rec["pitfalls"]),
                }
                if self.cfg.auto_maintain_every > 0:
                    mres = maybe_auto_maintain(
                        self.cfg.store_dir,
                        batch_size=self.cfg.auto_maintain_every,
                        model=self.cfg.auto_maintain_model or self.cfg.model,
                        provider=self.cfg.provider,
                        api_base=self.cfg.api_base,
                        api_key=self.cfg.api_key,
                        python_exe=self.cfg.auto_maintain_python,
                        quiet=self.cfg.quiet,
                    )
                    if mres is not None:
                        st_rec["auto_maintained"] = mres.to_dict()
            except Exception as exc:
                self._log_stderr(f"[{self.cfg.run_id}] store record warning: {exc}")

        return RunResult(
            run_id=self.cfg.run_id,
            status=status,
            final_text=final_text,
            turns=turns,
            transcript_edits=self.transcript.edit_count,
            input_tokens=total_in,
            cached_input_tokens=total_cached,
            cache_write_tokens=total_cache_write,
            output_tokens=total_out,
            cost_usd=total_cost,
            tree_cost_usd=tree_sum.tree_cost_usd,
            llm_ops_count=tree_sum.llm_ops_count,
            llm_ops_input_tokens=tree_sum.llm_ops_input_tokens,
            llm_ops_cached_input_tokens=tree_sum.llm_ops_cached_input_tokens,
            llm_ops_output_tokens=tree_sum.llm_ops_output_tokens,
            llm_ops_cost_usd=tree_sum.llm_ops_cost_usd,
            tool_calls_count=tree_sum.tool_calls_count,
            duration_s=duration_s,
            session_dir=str(self.cfg.session_dir),
            tree_dir=str(self.cfg.tree_dir),
            out_path=str(self.out_path) if self.out_path else None,
            error=error_msg,
            verified_passed=ver_res.passed if ver_res is not None else None,
            verified_score=ver_res.score if ver_res is not None else None,
            verification=ver_res.to_dict() if ver_res is not None else None,
            store_record=st_rec,
        )
