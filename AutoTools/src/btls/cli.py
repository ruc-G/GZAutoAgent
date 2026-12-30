"""CLI entrypoint: `btls run`, `btls batch`, `btls maintain`, `btls store`, `btls py`, `btls tools`, `btls traces`, `btls checkpoint`, `btls status`, `btls trace`."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .agent import AgentRunner
from .checkpoint import WorkspaceCheckpointer
from .config import (
    RunConfig,
    infer_provider,
    resolve_api_base,
    resolve_api_key,
)
from .batch import BatchConfig, BatchRunner, load_tasks_jsonl
from .store import ToolStore, maintain_tools
from .ledger import TreeLedger
from .pykernel import ensure_kernel_started, kernel_rpc
from .sdk import checkpoint as sdk_checkpoint
from .sdk import tools as sdk_tools
from .sdk import traces as sdk_traces
from .traces import TraceArchive


def _env_float(name: str) -> float | None:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _env_int(name: str) -> int | None:
    val = os.environ.get(name)
    if val is None or not val.strip():
        return None
    try:
        return int(val)
    except ValueError:
        return None


def _read_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        return Path(args.prompt_file).read_text(encoding="utf-8").strip()
    if args.prompt:
        return " ".join(args.prompt).strip()
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    raise SystemExit("error: provide a prompt argument, --prompt-file, or stdin")


def _cmd_run(args: argparse.Namespace) -> int:
    prompt = _read_prompt(args)
    if not prompt:
        print("error: prompt is empty", file=sys.stderr)
        return 1

    workdir = Path(args.cwd).resolve() if args.cwd else Path.cwd().resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    env_tree = os.environ.get("BTLS_TREE_DIR")
    env_parent_id = os.environ.get("BTLS_RUN_ID")
    env_depth = _env_int("BTLS_DEPTH")
    is_child = bool(env_tree and not args.standalone)

    if args.tree_dir:
        tree_dir = Path(args.tree_dir).resolve()
    elif is_child and env_tree:
        tree_dir = Path(env_tree).resolve()
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        short = secrets.token_hex(3)
        tree_dir = (workdir / ".btls" / f"run_{stamp}_{short}").resolve()

    parent_run_id = env_parent_id if is_child else None
    depth = (env_depth + 1) if (is_child and env_depth is not None) else 0

    parent_max_depth = _env_int("BTLS_MAX_DEPTH") if is_child else None
    if args.max_depth is not None:
        max_depth = min(args.max_depth, parent_max_depth) if parent_max_depth is not None else args.max_depth
    else:
        max_depth = parent_max_depth if parent_max_depth is not None else 3

    parent_tree_cost = _env_float("BTLS_TREE_MAX_COST") if is_child else None
    requested_tree_cost = args.tree_max_cost
    if not is_child and requested_tree_cost is None and args.max_cost is not None:
        requested_tree_cost = args.max_cost
    if parent_tree_cost is not None and requested_tree_cost is not None:
        tree_max_cost = min(parent_tree_cost, requested_tree_cost)
    elif parent_tree_cost is not None:
        tree_max_cost = parent_tree_cost
    else:
        tree_max_cost = requested_tree_cost

    parent_deadline = _env_float("BTLS_DEADLINE") if is_child else None
    local_deadline = (time.time() + args.max_time) if args.max_time is not None else None
    if parent_deadline is not None and local_deadline is not None:
        deadline_ts: float | None = min(parent_deadline, local_deadline)
    elif parent_deadline is not None:
        deadline_ts = parent_deadline
    else:
        deadline_ts = local_deadline

    effective_max_time = (
        max(0.0, deadline_ts - time.time()) if deadline_ts is not None else args.max_time
    )

    model = args.model or os.environ.get("BTLS_MODEL") or "gpt-4.1"
    provider = infer_provider(model, args.provider)
    api_base = resolve_api_base(provider, args.api_base)
    api_key = resolve_api_key(provider, args.api_key)
    reasoning_effort = args.effort or os.environ.get("BTLS_REASONING_EFFORT")

    st_raw = args.store or (os.environ.get("BTLS_STORE") if not args.standalone else None)
    store_dir = Path(st_raw).resolve() if st_raw else None
    td_raw = args.tools_dir or (os.environ.get("BTLS_TOOLS_PKG") if not args.standalone else None)
    tools_dir = Path(td_raw).resolve() if td_raw else None
    task_id = args.task_id or os.environ.get("BTLS_TASK_ID")
    stream = not (args.no_stream or (os.environ.get("BTLS_NO_STREAM") == "1" and not args.standalone))
    tool_sources = list(args.tools or [])

    ledger = TreeLedger(tree_dir)
    run_id = ledger.allocate_run_id(parent_run_id=parent_run_id, name=args.name)
    session_dir = tree_dir / "runs" / run_id
    out_path = Path(args.out).resolve() if args.out else None

    cfg = RunConfig(
        model=model,
        provider=provider,
        api_base=api_base,
        api_key=api_key,
        workdir=workdir,
        session_dir=session_dir,
        tree_dir=tree_dir,
        run_id=run_id,
        parent_run_id=parent_run_id,
        name=args.name,
        task_id=task_id,
        depth=depth,
        max_depth=max_depth,
        max_turns=args.max_turns,
        max_cost_usd=args.max_cost,
        tree_max_cost_usd=tree_max_cost,
        max_time_s=effective_max_time,
        deadline_ts=deadline_ts,
        default_cmd_timeout_s=args.cmd_timeout,
        max_output_chars=args.max_output_chars,
        max_tokens=args.max_tokens,
        reasoning_effort=reasoning_effort,
        stream=stream,
        tool_sources=tool_sources,
        store_dir=store_dir,
        tools_dir=tools_dir,
        verify_cmd=args.verify,
        verify_timeout_s=args.verify_timeout,
        auto_record=not args.no_record,
        max_snapshots=args.max_snapshots,
        auto_maintain_every=args.auto_maintain_every,
        auto_maintain_model=args.librarian_model,
        auto_maintain_python=args.python,
        quiet=args.quiet or args.json,
    )

    runner = AgentRunner(cfg, out_path=out_path)
    result = runner.run(prompt)

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        if result.final_text:
            print(result.final_text)
        if result.error and not args.quiet:
            print(f"[btls:{result.run_id}] {result.status}: {result.error}", file=sys.stderr)

    if result.status == "completed":
        return 0
    if result.status in ("budget_exceeded", "time_exceeded", "max_turns", "max_depth_exceeded"):
        return 2
    return 1


def _cmd_maintain(args: argparse.Namespace) -> int:
    st_raw = args.store or os.environ.get("BTLS_STORE")
    if not st_raw:
        raise SystemExit("error: pass --store <dir> or set $BTLS_STORE")
    res = maintain_tools(
        Path(st_raw),
        model=args.model,
        provider=args.provider,
        api_base=args.api_base,
        api_key=args.api_key,
        max_active_tools=args.max_tools,
        max_changes_per_batch=args.max_changes,
        max_composition_depth=args.max_depth,
        max_llm_nesting_depth=args.max_llm_depth,
        max_tool_lines=args.max_tool_lines,
        test_timeout_s=args.test_timeout,
        max_turns=args.max_turns,
        max_time_s=args.max_time,
        max_cost_usd=args.max_cost,
        python_exe=args.python,
        repair_on_gate_fail=not args.no_repair,
        quiet=args.quiet or args.json,
    )
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "COMMITTED" if res.committed else "REJECTED"
        print(
            f"[maintain batch #{res.batch_num}] {status} | "
            f"+{len(res.gate.added)} ~{len(res.gate.modified)} -{len(res.gate.removed)} | "
            f"tests={res.gate.tests_passed}/{res.gate.tests_run} | "
            f"turns={res.librarian_turns} cost=${res.librarian_cost_usd:.4f}"
        )
        if res.gate.errors:
            for e in res.gate.errors:
                print(f"  ERROR: {e}", file=sys.stderr)
        if res.note:
            print(f"\n{res.note}")
    return 0 if res.committed else 1


def _cmd_batch(args: argparse.Namespace) -> int:
    st_raw = args.store or os.environ.get("BTLS_STORE")
    if not st_raw:
        raise SystemExit("error: pass --store <dir> or set $BTLS_STORE")
    store_path = Path(st_raw).resolve()
    tasks = load_tasks_jsonl(Path(args.tasks), limit=args.limit)
    if not tasks:
        raise SystemExit(f"error: no tasks found in {args.tasks}")
    heldout = (
        load_tasks_jsonl(Path(args.heldout), limit=args.heldout_limit)
        if args.heldout
        else []
    )
    eval_every = args.eval_every
    if eval_every is None:
        eval_every = 5 if heldout else 0
    model = args.model or os.environ.get("BTLS_MODEL") or "gpt-4.1"
    cfg = BatchConfig(
        store_dir=store_path,
        model=model,
        provider=args.provider,
        api_base=args.api_base,
        api_key=args.api_key,
        reasoning_effort=args.effort or os.environ.get("BTLS_REASONING_EFFORT"),
        librarian_model=args.librarian_model,
        librarian_provider=args.librarian_provider,
        librarian_api_base=args.librarian_api_base,
        librarian_api_key=args.librarian_api_key,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        max_turns=args.max_turns,
        max_time_s=args.max_time,
        heldout_max_time_s=args.heldout_max_time,
        max_cost_usd=args.max_cost,
        max_depth=args.max_depth,
        cmd_timeout_s=args.cmd_timeout,
        verify_timeout_s=args.verify_timeout,
        max_active_tools=args.max_tools,
        max_changes_per_batch=args.max_changes,
        max_composition_depth=args.max_composition_depth,
        max_llm_nesting_depth=args.max_llm_depth,
        max_tool_lines=args.max_tool_lines,
        test_timeout_s=args.test_timeout,
        max_snapshots=args.max_snapshots,
        librarian_max_turns=args.librarian_max_turns,
        librarian_max_time_s=args.librarian_max_time,
        librarian_max_cost_usd=args.librarian_max_cost,
        eval_every=eval_every,
        eval_final=not args.no_eval_final,
        resume=not args.no_resume,
        fresh=args.fresh,
        python_exe=args.python,
        gpu_ids=[g.strip() for g in (args.gpus or "").split(",") if g.strip()],
        stream=not args.no_stream,
        quiet=args.quiet or args.json,
    )
    summary = BatchRunner(cfg).run(tasks, heldout_tasks=heldout)
    if args.json:
        print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(
            f"Batch complete: {summary.store_dir} | batches={summary.batches_executed} | "
            f"tasks={summary.tasks_executed} (skipped={summary.tasks_skipped}) | "
            f"pass={summary.pass_rate*100:.1f}% score={summary.mean_score:.4f} "
            f"turns={summary.mean_turns:.1f} | active_tools={summary.active_tools} | "
            f"cost=${summary.solver_cost_usd + summary.librarian_cost_usd:.4f} "
            f"(solver=${summary.solver_cost_usd:.4f}, librarian=${summary.librarian_cost_usd:.4f})"
        )
    return 0


def _cmd_store(args: argparse.Namespace) -> int:
    action = args.store_action
    st_raw = args.store or os.environ.get("BTLS_STORE")
    if not st_raw:
        raise SystemExit("error: pass --store <dir> or set $BTLS_STORE")
    store_path = Path(st_raw).resolve()

    if action == "curve":
        curve_path = store_path / "eval_curve.jsonl"
        points: list[dict[str, Any]] = []
        if curve_path.is_file():
            for line in curve_path.read_text(encoding="utf-8", errors="replace").splitlines():
                s = line.strip()
                if s:
                    try:
                        points.append(json.loads(s))
                    except Exception:
                        pass
        if args.json:
            print(json.dumps(points, ensure_ascii=False, indent=2))
            return 0
        if not points:
            print(f"(no held-out OOD eval points recorded at {curve_path})")
            return 0
        hdr = f"{'BATCH':>5} {'TOOLS':>5} {'N_OOD':>5} {'PASS%':>7} {'SCORE':>7} {'TURNS':>6} {'COST':>8} {'ADOPT%':>7}"
        print(hdr)
        print("-" * len(hdr))
        for pt in points:
            print(
                f"{int(pt.get('batch', 0)):>5} {int(pt.get('active_tools', 0)):>5} "
                f"{int(pt.get('n_ood', 0)):>5} {float(pt.get('pass_rate', 0))*100:>6.1f}% "
                f"{float(pt.get('mean_score', 0)):>7.4f} {float(pt.get('mean_turns', 0)):>6.1f} "
                f"${float(pt.get('mean_cost_usd', 0)):>7.4f} {float(pt.get('tool_adoption_rate', 0))*100:>6.1f}%"
            )
        return 0

    store = ToolStore(store_path)

    if action == "status":
        st = store.status_summary()
        if args.json:
            print(json.dumps(st, ensure_ascii=False, indent=2))
        else:
            print(
                f"Store: {st['store_dir']} | batches={st['batches_completed']} | "
                f"tasks={st['total_tasks']} (pass={st['verified_passed']}, fail={st['verified_failed']}, "
                f"pending={len(st['pending_tasks'])}) | active_tools={st['active_tools']}"
            )
            tools = st.get("tools") or []
            if tools:
                hdr = f"{'MODULE':<20} {'LOC':>5} {'TEST':>6} {'TASKS':>7} {'CALLS':>9} {'ERR%':>5} {'UNUS':>4} {'LLM':>3} {'DEP':>3} {'USED_BY'}"
                print(hdr)
                print("-" * max(len(hdr), 80))
                for t in tools:
                    ub = ",".join(t["used_by"]) if t["used_by"] else "-"
                    td = t.get("test_duration_s")
                    td_s = f"{td:.1f}s" if isinstance(td, (int, float)) else "-"
                    tks = f"{t.get('direct_tasks_total', 0)}/{t.get('nested_tasks_total', 0)}"
                    cls = f"{t['direct_uses_total']}/{t['nested_uses_total']}"
                    print(
                        f"{t['module']:<20} {int(t.get('lines', 0)):>5} {td_s:>6} {tks:>7} {cls:>9} "
                        f"{t['error_rate']*100:>4.0f}% {t['batches_unused']:>4} "
                        f"{'Y' if t['uses_llm'] else '-':>3} {t['composition_depth']:>3} {ub}"
                    )
            else:
                print("(no active tools yet)")
        return 0

    if action == "digest":
        digest_md, telemetry_md, _ = store.build_maintainer_brief()
        print(digest_md)
        print(telemetry_md)
        return 0

    if action == "record":
        passed: bool | None = None
        if args.passed:
            passed = True
        elif args.failed:
            passed = False
        rec = store.record_task_run(
            tree_dir=Path(args.tree),
            workdir=Path(args.workdir) if args.workdir else None,
            task_id=args.task_id,
            verified_passed=passed,
            verified_score=args.score,
        )
        print(json.dumps(rec, ensure_ascii=False, indent=2))
        return 0

    return 1


def _resolve_tree_dir(arg_dir: str | None) -> Path:
    if arg_dir:
        p = Path(arg_dir).resolve()
        if (p / "ledger.json").is_file():
            return p
        if p.parent.name == "runs" and (p.parent.parent / "ledger.json").is_file():
            return p.parent.parent
        return p
    env_tree = os.environ.get("BTLS_TREE_DIR")
    if env_tree:
        return Path(env_tree).resolve()
    base = Path.cwd() / ".btls"
    if base.is_dir():
        candidates = sorted(
            (d for d in base.iterdir() if d.is_dir() and (d / "ledger.json").is_file()),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    raise SystemExit("error: specify a tree_dir or run inside a btls session ($BTLS_TREE_DIR)")


def _cmd_py(args: argparse.Namespace) -> int:
    workdir = Path(os.environ.get("BTLS_WORKDIR") or Path.cwd()).resolve()
    pylib_env = os.environ.get("BTLS_PYLIB")
    pylib_dir = Path(pylib_env).resolve() if pylib_env else None
    sock_env = os.environ.get("BTLS_PY_SOCK")
    if sock_env:
        sock_path = Path(sock_env)
    else:
        digest = hashlib.sha1(str(workdir).encode("utf-8")).hexdigest()[:10]
        sock_path = Path(f"/tmp/btls_py_local_{os.getuid()}_{digest}.sock")

    ensure_kernel_started(sock_path, workdir, pylib_dir)

    if args.reset:
        resp = kernel_rpc(sock_path, {"op": "reset"}, timeout_s=args.timeout)
        print(resp.get("message") or "kernel namespace reset")
        return 0 if resp.get("ok") else 1

    if args.vars:
        resp = kernel_rpc(sock_path, {"op": "vars"}, timeout_s=args.timeout)
        vmap = resp.get("vars") or {}
        if args.json:
            print(json.dumps(vmap, ensure_ascii=False, indent=2))
        elif not vmap:
            print("(no user variables in kernel)")
        else:
            for k, desc in vmap.items():
                print(f"{k}: {desc}")
        return 0 if resp.get("ok") else 1

    if args.code is not None:
        code = args.code
    elif args.file:
        code = Path(args.file).read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        code = sys.stdin.read()
    else:
        print("error: provide -c CODE, -f FILE, stdin, --vars, or --reset", file=sys.stderr)
        return 1

    resp = kernel_rpc(sock_path, {"op": "exec", "code": code}, timeout_s=args.timeout)
    if resp.get("stdout"):
        sys.stdout.write(resp["stdout"])
        sys.stdout.flush()
    if resp.get("stderr"):
        sys.stderr.write(resp["stderr"])
        sys.stderr.flush()
    return 0 if resp.get("ok") else 1


def _cmd_tools(args: argparse.Namespace) -> int:
    action = args.tools_action
    if action == "namespaces":
        res = sdk_tools.namespaces()
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif not res:
            print("(no mounted external btls_tools)")
        else:
            for ns, cnt in res.items():
                print(f"{ns}: {cnt} tools")
        return 0

    if action == "list":
        res = sdk_tools.list(namespace=args.namespace)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif not res:
            print("(no tools found)")
        else:
            for item in res:
                print(f"{item['full_name']}  {item['signature']}  — {item['description']}")
        return 0

    if action == "search":
        q = " ".join(args.query).strip()
        res = sdk_tools.search(q, limit=args.limit)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif not res:
            print(f"(no tools matched '{q}')")
        else:
            for item in res:
                print(f"{item['full_name']}  {item['signature']}  — {item['description']}")
        return 0

    if action == "doc":
        res = sdk_tools.doc(args.full_name)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"{res['full_name']} ({res['source']})")
            print(f"Signature: {res['signature']}")
            if res.get("stub_path"):
                print(f"Stub:      {res['stub_path']}")
            print(f"\n{res['description']}\n")
            print("Parameters JSON Schema:")
            print(json.dumps(res.get("parameters") or {}, ensure_ascii=False, indent=2))
        return 0

    return 1


def _resolve_trace_archive(store_arg: str | None) -> TraceArchive:
    st_raw = store_arg or os.environ.get("BTLS_STORE")
    if not st_raw:
        raise SystemExit("error: run inside a btls session or pass --store / set $BTLS_STORE")
    return TraceArchive(Path(st_raw))


def _cmd_traces(args: argparse.Namespace) -> int:
    action = args.traces_action
    use_bridge = bool(os.environ.get("BTLS_BRIDGE_SOCK")) and not getattr(args, "store", None)

    if action == "search":
        q = " ".join(args.query).strip()
        res = (
            sdk_traces.search(q, limit=args.limit, verified_only=args.verified_only)
            if use_bridge
            else _resolve_trace_archive(args.store).search(q, limit=args.limit, verified_only=args.verified_only)
        )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif not res:
            print(f"(no traces matched '{q}')")
        else:
            for item in res:
                ver = "PASS" if item.get("verified_passed") is True else ("FAIL" if item.get("verified_passed") is False else "UNVER")
                print(
                    f"{item['trace_id']} [{ver} score={item.get('verified_score')}] "
                    f"task={item['task_id']} turns={item.get('turns')} pitfalls={item.get('pitfall_count')}"
                )
        return 0

    if action == "pitfalls":
        q = " ".join(args.query).strip()
        res = (
            sdk_traces.pitfalls(q, limit=args.limit)
            if use_bridge
            else _resolve_trace_archive(args.store).search_pitfalls(q, limit=args.limit)
        )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif not res:
            print(f"(no pitfalls matched '{q}')")
        else:
            for p in res:
                print(f"[{p['task_id']} / {p['trace_id']}] exit={p.get('exit_code')}")
                print(f"  failed:   {p.get('failed_cmd', '')[:160]}")
                if p.get("error_excerpt"):
                    print(f"  error:    {p['error_excerpt'][:200]}")
                if p.get("recovery_cmd"):
                    print(f"  recovery: {p['recovery_cmd'][:160]}")
        return 0

    if action == "read":
        res = (
            sdk_traces.read(args.trace_id)
            if use_bridge
            else _resolve_trace_archive(args.store).get_trace(args.trace_id)
        )
        if res is None:
            raise SystemExit(f"error: trace '{args.trace_id}' not found")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if action == "list":
        res = (
            sdk_traces.list(limit=args.limit, verified_only=args.verified_only)
            if use_bridge
            else _resolve_trace_archive(args.store).list_traces(limit=args.limit, verified_only=args.verified_only)
        )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif not res:
            print("(no traces archived)")
        else:
            for item in res:
                ver = "PASS" if item.get("verified_passed") is True else ("FAIL" if item.get("verified_passed") is False else "UNVER")
                print(f"{item['trace_id']} [{ver}] task={item['task_id']} turns={item.get('turns')} pitfalls={item.get('pitfall_count')}")
        return 0

    if action == "stats":
        res = sdk_traces.stats() if use_bridge else _resolve_trace_archive(args.store).stats()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 1


def _cmd_checkpoint(args: argparse.Namespace) -> int:
    action = args.cp_action
    if args.cwd or args.tree_dir:
        wd = Path(args.cwd or os.environ.get("BTLS_WORKDIR") or Path.cwd()).resolve()
        td = Path(args.tree_dir or os.environ.get("BTLS_TREE_DIR") or (wd / ".btls" / "local")).resolve()
        cp = WorkspaceCheckpointer(wd, td / "checkpoints")
    else:
        cp = sdk_checkpoint._engine()

    if action == "save":
        print(json.dumps(cp.save(label=args.label or ""), ensure_ascii=False, indent=2))
        return 0
    if action == "restore":
        print(json.dumps(cp.restore(args.checkpoint_id), ensure_ascii=False, indent=2))
        return 0
    if action == "diff":
        print(json.dumps(cp.diff(args.checkpoint_id), ensure_ascii=False, indent=2))
        return 0
    if action == "list":
        res = cp.list()
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        elif not res:
            print("(no checkpoints saved)")
        else:
            for c in res:
                print(f"{c['id']}  files={c['file_count']}  label={c.get('label') or '-'}")
        return 0
    return 1


def _cmd_status(args: argparse.Namespace) -> int:
    tree_dir = _resolve_tree_dir(args.tree_dir)
    ledger = TreeLedger(tree_dir)
    snap = ledger.snapshot()
    runs: dict[str, Any] = snap.get("runs", {})
    llm_ops: dict[str, Any] = snap.get("llm_ops") or {}
    tool_calls: dict[str, Any] = snap.get("tool_calls") or {}
    total_cost = TreeLedger._total_tree_cost(snap)

    if args.json:
        print(
            json.dumps(
                {
                    "tree_dir": str(tree_dir),
                    "total_runs": len(runs),
                    "tree_cost_usd": round(total_cost, 6),
                    "llm_ops": llm_ops,
                    "tool_calls": tool_calls,
                    "runs": runs,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    extra = ""
    if int(llm_ops.get("count") or 0) > 0:
        extra += f" | llm_ops={llm_ops['count']} (${float(llm_ops.get('cost_usd') or 0.0):.4f})"
    if int(tool_calls.get("count") or 0) > 0:
        extra += f" | tool_calls={tool_calls['count']}"
    print(f"Tree: {tree_dir} | runs={len(runs)} | total_cost=${total_cost:.4f}{extra}")
    header = f"{'RUN_ID':<20} {'PARENT':<14} {'STATUS':<16} {'MODEL':<18} {'TURNS':>5} {'EDITS':>5} {'COST':>9} {'TIME':>7}"
    print(header)
    print("-" * len(header))
    now = time.time()
    for rid, r in runs.items():
        started = float(r.get("started_at") or now)
        finished = float(r.get("finished_at") or now)
        dur = max(0.0, finished - started)
        print(
            f"{rid:<20} "
            f"{str(r.get('parent_run_id') or '-'):<14} "
            f"{str(r.get('status') or '?'):<16} "
            f"{str(r.get('model') or '?')[:18]:<18} "
            f"{int(r.get('turns') or 0):>5} "
            f"{int(r.get('transcript_edits') or 0):>5} "
            f"${float(r.get('cost_usd') or 0.0):>8.4f} "
            f"{dur:>6.1f}s"
        )
    return 0


def format_trace_tree(tree_dir: Path, snap: dict[str, Any]) -> str:
    runs: dict[str, Any] = snap.get("runs", {})
    llm_ops: dict[str, Any] = snap.get("llm_ops") or {}
    tool_calls: dict[str, Any] = snap.get("tool_calls") or {}
    children_map: dict[str | None, list[str]] = {}
    for rid, rec in runs.items():
        parent = rec.get("parent_run_id")
        if parent not in runs:
            parent = None
        children_map.setdefault(parent, []).append(rid)

    for lst in children_map.values():
        lst.sort(key=lambda r_id: float(runs[r_id].get("started_at") or 0.0))

    total_cost = TreeLedger._total_tree_cost(snap)
    completed = sum(1 for r in runs.values() if r.get("status") == "completed")
    ops_count = int(llm_ops.get("count") or 0)
    ops_cost = float(llm_ops.get("cost_usd") or 0.0)
    tc_count = int(tool_calls.get("count") or 0)
    summary_bits = [f"Runs: {len(runs)} ({completed} completed)", f"Total cost: ${total_cost:.4f}"]
    if ops_count:
        summary_bits.append(f"llm() ops: {ops_count} (${ops_cost:.4f})")
    if tc_count:
        summary_bits.append(f"tool calls: {tc_count}")
    lines = [
        f"Tree: {tree_dir}",
        " | ".join(summary_bits),
        "",
    ]
    now = time.time()

    def render(rid: str, prefix: str, is_last: bool, is_root: bool) -> None:
        r = runs[rid]
        started = float(r.get("started_at") or now)
        finished = float(r.get("finished_at") or now)
        dur = max(0.0, finished - started)
        branch = "" if is_root else ("└── " if is_last else "├── ")
        out_hint = f" -> {r['out_path']}" if r.get("out_path") else ""
        err_hint = f" err={r['error']}" if r.get("error") else ""
        caller_ops = (llm_ops.get("by_caller") or {}).get(rid)
        ops_hint = f" llm_ops={caller_ops['count']}" if caller_ops else ""
        lines.append(
            f"{prefix}{branch}{rid} [{r.get('status')}] "
            f"model={r.get('model')} turns={r.get('turns', 0)} "
            f"edits={r.get('transcript_edits', 0)} "
            f"cost=${float(r.get('cost_usd') or 0.0):.4f} time={dur:.1f}s"
            f"{ops_hint}{out_hint}{err_hint}"
        )
        kids = children_map.get(rid, [])
        next_prefix = prefix if is_root else (prefix + ("    " if is_last else "│   "))
        for idx, kid in enumerate(kids):
            render(kid, next_prefix, idx == len(kids) - 1, False)

    roots = children_map.get(None, [])
    for idx, root_id in enumerate(roots):
        render(root_id, "", idx == len(roots) - 1, True)

    return "\n".join(lines)


def _cmd_trace(args: argparse.Namespace) -> int:
    tree_dir = _resolve_tree_dir(args.tree_dir)
    ledger = TreeLedger(tree_dir)
    print(format_trace_tree(tree_dir, ledger.snapshot()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="btls",
        description="btls v0.4 — Minimal OS Agent Harness + Self-Maintaining Tool Store.",
    )
    p.add_argument("--version", action="version", version=f"btls {__version__}")
    sub = p.add_subparsers(dest="subcommand", required=True)

    # `btls run`
    run_p = sub.add_parser("run", help="Run an autonomous solving agent (or child worker inside bash).")
    run_p.add_argument("prompt", nargs="*", help="Task prompt (or use --prompt-file / stdin).")
    run_p.add_argument("-f", "--prompt-file", help="Read task prompt from file.")
    run_p.add_argument("-m", "--model", help="Model name (inherits $BTLS_MODEL).")
    run_p.add_argument(
        "-p",
        "--provider",
        choices=("openai_responses", "openai_chat", "anthropic", "gemini"),
        help="Native wire protocol (inferred from model if omitted).",
    )
    run_p.add_argument("--api-base", help="API base URL (inherits $BTLS_API_BASE).")
    run_p.add_argument("--api-key", help="API key (defaults to provider env var).")
    run_p.add_argument("--effort", help="Reasoning effort (e.g. low, medium, high).")
    run_p.add_argument("--cwd", help="Working directory for bash execution.")
    run_p.add_argument("--name", help="Readable node name in the workflow tree.")
    run_p.add_argument("--task-id", help="Task identifier for store telemetry & snapshots.")
    run_p.add_argument("-o", "--out", help="Write final response text to file.")
    run_p.add_argument("--tree-dir", help="Explicit orchestration tree directory.")
    run_p.add_argument("--standalone", action="store_true", help="Ignore parent $BTLS_TREE_DIR.")
    run_p.add_argument("--max-turns", type=int, default=200, help="Max turns per run (default 200).")
    run_p.add_argument("--max-cost", type=float, help="Max cost (USD) for this run.")
    run_p.add_argument("--tree-max-cost", type=float, help="Shared max cost (USD) across whole tree.")
    run_p.add_argument("--max-time", type=float, help="Max wall-clock seconds for this run.")
    run_p.add_argument("--max-depth", type=int, help="Max recursion depth (default 3).")
    run_p.add_argument("--cmd-timeout", type=int, default=120, help="Default bash timeout_s (default 120).")
    run_p.add_argument("--max-output-chars", type=int, default=32_000, help="Inline output cap before spill.")
    run_p.add_argument("--max-tokens", type=int, default=16_384, help="Max output tokens per API call.")
    run_p.add_argument(
        "--tools",
        action="append",
        default=[],
        help="External tool source (.py module or .json MCP config). Compiled to btls_tools (repeatable).",
    )
    run_p.add_argument("--store", help="Persistent store directory (wires tools/, snapshots/, traces/, telemetry).")
    run_p.add_argument("--tools-dir", help="Standalone read-only `tools/` package directory (never records to store).")
    run_p.add_argument("--verify", help="Host-only post-run deterministic verifier command (never exposed to agent).")
    run_p.add_argument("--verify-timeout", type=int, default=180, help="Host verifier timeout in seconds.")
    run_p.add_argument("--no-record", action="store_true", help="Do not auto-record run into --store.")
    run_p.add_argument("--max-snapshots", type=int, default=32, help="Max historical snapshots retained in --store.")
    run_p.add_argument(
        "--auto-maintain-every",
        type=int,
        default=0,
        help="Auto-wake offline Librarian Agent every K recorded tasks in --store (0 disables).",
    )
    run_p.add_argument("--librarian-model", help="Optional model override for --auto-maintain-every.")
    run_p.add_argument("--python", help="Python interpreter for Librarian replay tests (when auto-maintaining).")
    run_p.add_argument("--no-stream", action="store_true", help="Disable SSE streaming.")
    run_p.add_argument("--json", action="store_true", help="Emit structured JSON RunResult on stdout.")
    run_p.add_argument("-q", "--quiet", action="store_true", help="Suppress stderr meter logs.")
    run_p.set_defaults(func=_cmd_run)

    # `btls batch` (Parallel batch runner + periodic offline maintenance + OOD eval curve)
    bt_p = sub.add_parser(
        "batch",
        help="Run a JSONL task pool in parallel batches with automatic offline tool maintenance and optional held-out OOD eval curve.",
    )
    bt_p.add_argument("--store", required=True, help="Persistent store directory (tools/, snapshots/, state.json, curves).")
    bt_p.add_argument("--tasks", required=True, help="Path to JSONL (or JSON array) of curriculum tasks.")
    bt_p.add_argument("--heldout", help="Optional path to strictly held-out OOD evaluation tasks JSONL.")
    bt_p.add_argument("--limit", type=int, help="Optional cap on number of curriculum tasks to run.")
    bt_p.add_argument("--heldout-limit", type=int, help="Optional cap on held-out tasks per OOD checkpoint.")
    bt_p.add_argument("--batch-size", type=int, default=5, help="Tasks per batch before Librarian maintenance (default 5).")
    bt_p.add_argument("--concurrency", type=int, default=4, help="Parallel task workers per batch (default 4).")
    bt_p.add_argument("--eval-every", type=int, default=None, help="Run held-out OOD checkpoint every K batches (default 5 if --heldout given, else 0).")
    bt_p.add_argument("--no-eval-final", action="store_true", help="Skip final OOD checkpoint if final batch wasn't on eval-every boundary.")
    bt_p.add_argument("-m", "--model", help="Solver model (defaults to $BTLS_MODEL).")
    bt_p.add_argument("-p", "--provider", choices=("openai_responses", "openai_chat", "anthropic", "gemini"))
    bt_p.add_argument("--api-base", help="Solver API base URL.")
    bt_p.add_argument("--api-key", help="Solver API key.")
    bt_p.add_argument("--effort", help="Reasoning effort (low/medium/high).")
    bt_p.add_argument("--librarian-model", help="Optional separate model for offline Librarian Agent.")
    bt_p.add_argument("--librarian-provider", choices=("openai_responses", "openai_chat", "anthropic", "gemini"))
    bt_p.add_argument("--librarian-api-base", help="Optional API base URL for Librarian Agent.")
    bt_p.add_argument("--librarian-api-key", help="Optional API key for Librarian Agent.")
    bt_p.add_argument("--max-turns", type=int, default=200, help="Max turns per solving task (default 200).")
    bt_p.add_argument("--max-time", type=float, default=240.0, help="Max wall-clock seconds per task (default 240).")
    bt_p.add_argument("--heldout-max-time", type=float, default=None, help="Optional separate wall-clock seconds per held-out OOD task.")
    bt_p.add_argument("--gpus", help="Comma-separated CUDA device slots to lease across concurrent workers (e.g. '0,1' or '0,0,1,1').")
    bt_p.add_argument("--max-cost", type=float, help="Max cost (USD) per solving task.")
    bt_p.add_argument("--max-depth", type=int, default=2, help="Max child recursion depth per task (default 2).")
    bt_p.add_argument("--cmd-timeout", type=int, default=120, help="Default bash command timeout (default 120).")
    bt_p.add_argument("--verify-timeout", type=int, default=180, help="Host verifier timeout (default 180).")
    bt_p.add_argument("--max-tools", type=int, default=16, help="Soft cap on active tool modules (default 16).")
    bt_p.add_argument("--max-changes", type=int, default=5, help="Max new/modified tools per batch (default 5).")
    bt_p.add_argument("--max-composition-depth", type=int, default=4, help="Max tool import composition depth (default 4).")
    bt_p.add_argument("--max-llm-depth", type=int, default=3, help="Max LLM-in-LLM nesting depth (0 forbids nesting, default 3).")
    bt_p.add_argument("--max-tool-lines", type=int, default=500, help="Max lines per tool module (default 500; 0 disables).")
    bt_p.add_argument("--test-timeout", type=int, default=60, help="Commit Gate per-test-file timeout in seconds (default 60).")
    bt_p.add_argument("--max-snapshots", type=int, default=32, help="Max historical snapshots kept on disk (default 32).")
    bt_p.add_argument("--librarian-max-turns", type=int, default=40, help="Max Librarian turns per batch (default 40).")
    bt_p.add_argument("--librarian-max-time", type=float, default=300.0, help="Max Librarian seconds per batch (default 300).")
    bt_p.add_argument("--librarian-max-cost", type=float, help="Max Librarian cost (USD) per batch.")
    bt_p.add_argument("--python", help="Python interpreter for Librarian replay tests.")
    bt_p.add_argument("--no-resume", action="store_true", help="Do not skip tasks already recorded in state.json.")
    bt_p.add_argument("--fresh", action="store_true", help="Wipe --store directory before starting.")
    bt_p.add_argument("--no-stream", action="store_true", help="Disable SSE streaming.")
    bt_p.add_argument("--json", action="store_true", help="Emit JSON BatchSummary on stdout.")
    bt_p.add_argument("-q", "--quiet", action="store_true", help="Suppress stderr progress logs.")
    bt_p.set_defaults(func=_cmd_batch)

    # `btls maintain` (Offline Librarian Maintainer Agent)
    mt_p = sub.add_parser("maintain", help="Wake the offline Librarian Agent to maintain `tools/` after a batch.")
    mt_p.add_argument("--store", required=True, help="Persistent store directory.")
    mt_p.add_argument("-m", "--model", help="Model for Librarian Agent (defaults to $BTLS_MODEL).")
    mt_p.add_argument("-p", "--provider", choices=("openai_responses", "openai_chat", "anthropic", "gemini"))
    mt_p.add_argument("--api-base", help="API base URL.")
    mt_p.add_argument("--api-key", help="API key.")
    mt_p.add_argument("--max-tools", type=int, default=16, help="Soft cap on active tool modules (default 16).")
    mt_p.add_argument("--max-changes", type=int, default=5, help="Max new/modified tools per batch (default 5).")
    mt_p.add_argument("--max-depth", type=int, default=4, help="Max tool composition depth (default 4).")
    mt_p.add_argument("--max-llm-depth", type=int, default=3, help="Max LLM-in-LLM nesting depth (0 forbids nesting, default 3).")
    mt_p.add_argument("--max-tool-lines", type=int, default=500, help="Max lines per tool module (default 500; 0 disables).")
    mt_p.add_argument("--test-timeout", type=int, default=60, help="Commit Gate per-test-file timeout in seconds (default 60).")
    mt_p.add_argument("--max-turns", type=int, default=40, help="Max Librarian turns (default 40).")
    mt_p.add_argument("--max-time", type=float, default=300.0, help="Max Librarian wall-clock seconds.")
    mt_p.add_argument("--max-cost", type=float, help="Max Librarian cost (USD).")
    mt_p.add_argument("--python", help="Python interpreter for running replay tests.")
    mt_p.add_argument("--no-repair", action="store_true", help="Disable 1-shot repair if commit gate rejects.")
    mt_p.add_argument("--json", action="store_true")
    mt_p.add_argument("-q", "--quiet", action="store_true")
    mt_p.set_defaults(func=_cmd_maintain)

    # `btls store`
    st_cmd = sub.add_parser("store", help="Inspect tool health telemetry, batch digests, OOD eval curves, or record runs.")
    st_sub = st_cmd.add_subparsers(dest="store_action", required=True)

    st_st = st_sub.add_parser("status", help="Show batch progress, tool health telemetry, and `used_by` graph.")
    st_st.add_argument("--store", help="Store directory (defaults to $BTLS_STORE).")
    st_st.add_argument("--json", action="store_true")
    st_st.set_defaults(func=_cmd_store)

    st_dg = st_sub.add_parser("digest", help="Print the pending Batch Digest + Tool Health Telemetry markdown.")
    st_dg.add_argument("--store", help="Store directory (defaults to $BTLS_STORE).")
    st_dg.set_defaults(func=_cmd_store)

    st_cv = st_sub.add_parser("curve", help="Display the held-out OOD generalization learning curve (`eval_curve.jsonl`).")
    st_cv.add_argument("--store", help="Store directory (defaults to $BTLS_STORE).")
    st_cv.add_argument("--json", action="store_true")
    st_cv.set_defaults(func=_cmd_store)

    st_rc = st_sub.add_parser("record", help="Manually record a completed run tree into a store.")
    st_rc.add_argument("--store", required=True)
    st_rc.add_argument("--tree", required=True)
    st_rc.add_argument("--workdir")
    st_rc.add_argument("--task-id")
    st_rc.add_argument("--passed", action="store_true")
    st_rc.add_argument("--failed", action="store_true")
    st_rc.add_argument("--score", type=float)
    st_rc.set_defaults(func=_cmd_store)

    # `btls py`
    py_p = sub.add_parser("py", help="Execute code in the persistent stateful Python kernel.")
    py_p.add_argument("-c", "--code", help="Python code snippet to execute (or pass via stdin).")
    py_p.add_argument("-f", "--file", help="Python script file to execute in the persistent kernel.")
    py_p.add_argument("--vars", action="store_true", help="List live user variables in kernel RAM.")
    py_p.add_argument("--reset", action="store_true", help="Reset kernel namespace.")
    py_p.add_argument("--timeout", type=float, default=600.0, help="Execution timeout in seconds.")
    py_p.add_argument("--json", action="store_true", help="Output JSON (for --vars).")
    py_p.set_defaults(func=_cmd_py)

    # `btls tools` (external `--tools` / MCP discovery)
    tools_p = sub.add_parser("tools", help="Discover mounted external btls_tools / MCP APIs on demand.")
    tools_sub = tools_p.add_subparsers(dest="tools_action", required=True)

    t_ns = tools_sub.add_parser("namespaces", help="List mounted tool namespaces and counts.")
    t_ns.add_argument("--json", action="store_true")
    t_ns.set_defaults(func=_cmd_tools)

    t_list = tools_sub.add_parser("list", help="List mounted external tools.")
    t_list.add_argument("--namespace", "-n", help="Namespace filter.")
    t_list.add_argument("--json", action="store_true")
    t_list.set_defaults(func=_cmd_tools)

    t_search = tools_sub.add_parser("search", help="Keyword search over mounted external tools.")
    t_search.add_argument("query", nargs="+", help="Search keywords.")
    t_search.add_argument("--limit", type=int, default=10)
    t_search.add_argument("--json", action="store_true")
    t_search.set_defaults(func=_cmd_tools)

    t_doc = tools_sub.add_parser("doc", help="Show full signature, docstring, and JSON schema.")
    t_doc.add_argument("full_name", help="Tool full name (<namespace>.<name>).")
    t_doc.add_argument("--json", action="store_true")
    t_doc.set_defaults(func=_cmd_tools)

    # `btls traces` (raw trajectory & pitfall retrieval)
    trc_p = sub.add_parser("traces", help="Search and read archived raw trajectories and pitfalls.")
    trc_sub = trc_p.add_subparsers(dest="traces_action", required=True)

    tr_s = trc_sub.add_parser("search", help="BM25 search across archived traces.")
    tr_s.add_argument("query", nargs="+", help="Search query.")
    tr_s.add_argument("--limit", type=int, default=5)
    tr_s.add_argument("--verified-only", action="store_true")
    tr_s.add_argument("--store", help="Store directory (outside a btls session).")
    tr_s.add_argument("--json", action="store_true")
    tr_s.set_defaults(func=_cmd_traces)

    tr_p = trc_sub.add_parser("pitfalls", help="Search error->recovery pitfall pairs across past runs.")
    tr_p.add_argument("query", nargs="+", help="Search query.")
    tr_p.add_argument("--limit", type=int, default=5)
    tr_p.add_argument("--store", help="Store directory (outside a btls session).")
    tr_p.add_argument("--json", action="store_true")
    tr_p.set_defaults(func=_cmd_traces)

    tr_r = trc_sub.add_parser("read", help="Read full structured trace record by trace_id.")
    tr_r.add_argument("trace_id", help="Trace identifier.")
    tr_r.add_argument("--store", help="Store directory (outside a btls session).")
    tr_r.set_defaults(func=_cmd_traces)

    tr_l = trc_sub.add_parser("list", help="List recent archived traces.")
    tr_l.add_argument("--limit", type=int, default=20)
    tr_l.add_argument("--verified-only", action="store_true")
    tr_l.add_argument("--store", help="Store directory (outside a btls session).")
    tr_l.add_argument("--json", action="store_true")
    tr_l.set_defaults(func=_cmd_traces)

    tr_st = trc_sub.add_parser("stats", help="Show trace archive summary stats.")
    tr_st.add_argument("--store", help="Store directory (outside a btls session).")
    tr_st.set_defaults(func=_cmd_traces)

    # `btls checkpoint`
    cp_p = sub.add_parser("checkpoint", help="Snapshot and roll back workspace files for fast branch search.")
    cp_p.add_argument("--cwd", help="Workspace directory (defaults to $BTLS_WORKDIR or cwd).")
    cp_p.add_argument("--tree-dir", help="Tree directory storing checkpoints.")
    cp_sub = cp_p.add_subparsers(dest="cp_action", required=True)

    cp_sv = cp_sub.add_parser("save", help="Save a content-addressed workspace checkpoint.")
    cp_sv.add_argument("label", nargs="?", default="", help="Optional human label.")
    cp_sv.set_defaults(func=_cmd_checkpoint)

    cp_rs = cp_sub.add_parser("restore", help="Restore workspace to a saved checkpoint id or label.")
    cp_rs.add_argument("checkpoint_id", help="Checkpoint id or unique label.")
    cp_rs.set_defaults(func=_cmd_checkpoint)

    cp_df = cp_sub.add_parser("diff", help="Show added/modified/deleted files vs a checkpoint.")
    cp_df.add_argument("checkpoint_id", help="Checkpoint id or unique label.")
    cp_df.set_defaults(func=_cmd_checkpoint)

    cp_ls = cp_sub.add_parser("list", help="List saved checkpoints.")
    cp_ls.add_argument("--json", action="store_true")
    cp_ls.set_defaults(func=_cmd_checkpoint)

    # `btls status`
    st_p = sub.add_parser("status", help="Inspect runs and costs in the current or given workflow tree.")
    st_p.add_argument("tree_dir", nargs="?", help="Tree directory (defaults to $BTLS_TREE_DIR or latest).")
    st_p.add_argument("--json", action="store_true", help="Output JSON.")
    st_p.set_defaults(func=_cmd_status)

    # `btls trace`
    tr_p = sub.add_parser("trace", help="Render ASCII execution tree of a self-orchestrated workflow.")
    tr_p.add_argument("tree_dir", nargs="?", help="Tree directory (defaults to $BTLS_TREE_DIR or latest).")
    tr_p.set_defaults(func=_cmd_trace)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
