"""Programmatic runtime SDK (`btls_sdk`) for agent-authored Python workflows.

Imported directly inside `bash` scripts or `btls py`:
    from btls_sdk import llm, agent, parallel, tools, traces, checkpoint, memory, state

Separation of Powers:
  - `tools` is read/discover/invoke only (Bandit-ranked shortcuts; exposures & outcomes are
    tracked automatically for the offline Metabolic Daemon).
  - `traces` searches raw archived trajectories & error->recovery pitfalls on demand.
  - `checkpoint` snapshots and rolls back workspace files for fast branch search.
  - `llm()` and `btls_tools.*` route over the host Unix socket so credentials stay isolated
    and shared tree budgets are enforced.
"""

from __future__ import annotations

import base64
import concurrent.futures
import contextvars
import json
import mimetypes
import os
import pickle
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

from .checkpoint import WorkspaceCheckpointer

T = TypeVar("T")
R = TypeVar("R")

_THREAD_BRIDGE = threading.local()


def push_bridge_context(sock_path: str, token: str, caller_run_id: str) -> None:
    """Thread-local bridge context so in-process RPC tools calling `btls_sdk.llm()` work cleanly."""
    stack: list[tuple[str, str, str]] = getattr(_THREAD_BRIDGE, "stack", [])
    stack.append((sock_path, token, caller_run_id))
    _THREAD_BRIDGE.stack = stack


def pop_bridge_context() -> None:
    stack: list[tuple[str, str, str]] = getattr(_THREAD_BRIDGE, "stack", [])
    if stack:
        stack.pop()


def _resolve_bridge_endpoint() -> tuple[str, str, str]:
    stack: list[tuple[str, str, str]] = getattr(_THREAD_BRIDGE, "stack", [])
    if stack:
        return stack[-1]
    sock_path = os.environ.get("BTLS_BRIDGE_SOCK")
    if not sock_path:
        raise RuntimeError(
            "BTLS_BRIDGE_SOCK is not set. Run inside a `btls` session to use ToolBridge RPC."
        )
    return (
        sock_path,
        os.environ.get("BTLS_BRIDGE_TOKEN", ""),
        os.environ.get("BTLS_RUN_ID", "root"),
    )


def _bridge_rpc(method: str, params: dict[str, Any] | None = None, timeout_s: float = 600.0) -> Any:
    sock_path, token, caller_run_id = _resolve_bridge_endpoint()
    req = {
        "token": token,
        "method": method,
        "params": params or {},
        "caller_run_id": caller_run_id,
    }
    payload = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        s.connect(sock_path)
        s.sendall(payload)
        chunks: list[bytes] = []
        while True:
            buf = s.recv(65536)
            if not buf:
                break
            chunks.append(buf)
            if b"\n" in buf:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError("Empty response from btls ToolBridgeServer")
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "ToolBridge RPC error")
    return resp.get("result")


def _active_tool_stack() -> tuple[str, ...]:
    """Return active `tools.<mod>` call stack propagated by `sitecustomize.py` via ContextVar."""
    var = getattr(sys, "_btls_tool_stack_var", None)
    if var is not None:
        try:
            val = var.get()
            if isinstance(val, tuple):
                return val
        except Exception:
            pass
    return ()


def llm(
    prompt: str,
    *,
    model: str | None = None,
    system: str | None = None,
    schema: dict[str, Any] | None = None,
    max_tokens: int = 4096,
    temperature: float | None = None,
    top_p: float | None = None,
) -> Any:
    """Invoke a stateless LLM operator billed to the shared tree budget.

    When `schema` is provided (JSON Schema or shorthand like `{"risk": "bool", "reason": "str"}`),
    returns the parsed JSON object directly. Otherwise returns plain text.
    """
    params: dict[str, Any] = {"prompt": prompt, "max_tokens": max_tokens}
    if model is not None:
        params["model"] = model
    if system is not None:
        params["system"] = system
    if schema is not None:
        params["schema"] = schema
    if temperature is not None:
        params["temperature"] = float(temperature)
    if top_p is not None:
        params["top_p"] = float(top_p)
    stack = _active_tool_stack()
    if stack:
        params["caller_tool"] = stack[-1]
        params["caller_tool_stack"] = list(stack)
    return _bridge_rpc("llm.call", params)


def agent(
    task: str,
    *,
    name: str | None = None,
    model: str | None = None,
    cwd: str | None = None,
    max_cost: float | None = None,
    max_turns: int | None = None,
    max_time: float | None = None,
    out: str | None = None,
) -> dict[str, Any]:
    """Spawn a full autonomous child `btls` agent inside the current orchestration tree."""
    btls_bin = shutil.which("btls")
    cmd = [btls_bin, "run", "--json"] if btls_bin else [sys.executable, "-m", "btls", "run", "--json"]
    if name:
        cmd.extend(["--name", name])
    if model:
        cmd.extend(["--model", model])
    if cwd:
        cmd.extend(["--cwd", cwd])
    if max_cost is not None:
        cmd.extend(["--max-cost", str(max_cost)])
    if max_turns is not None:
        cmd.extend(["--max-turns", str(max_turns)])
    if max_time is not None:
        cmd.extend(["--max-time", str(max_time)])
    if out:
        cmd.extend(["--out", out])
    cmd.append(task)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    stdout = proc.stdout.strip()
    if stdout:
        try:
            return json.loads(stdout)
        except Exception:
            pass
    raise RuntimeError(f"child btls run failed (exit {proc.returncode}): {(proc.stderr or stdout)[-600:]}")


def parallel(
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    max_workers: int = 8,
    return_exceptions: bool = False,
) -> list[Any]:
    """Order-preserving concurrent map for `llm()`, `agent()`, or `btls_tools.*` calls.

    Propagates Python `contextvars` into every worker thread so `sitecustomize.py` nested
    tool telemetry and `llm()` tool attribution stay intact across parallel fan-out.
    """
    seq = list(items)
    if not seq:
        return []
    workers = max(1, min(int(max_workers), len(seq)))
    results: list[Any] = [None] * len(seq)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        fut_to_idx: dict[concurrent.futures.Future[Any], int] = {}
        for idx, item in enumerate(seq):
            ctx = contextvars.copy_context()
            fut_to_idx[pool.submit(ctx.run, fn, item)] = idx
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            if return_exceptions:
                try:
                    results[idx] = fut.result()
                except Exception as exc:
                    results[idx] = exc
            else:
                results[idx] = fut.result()
    return results


class _ToolsClient:
    """Read-only on-demand shortcut discovery, documentation, invocation, and metabolic stats."""

    def namespaces(self) -> dict[str, int]:
        return _bridge_rpc("tools.namespaces", {})

    def list(self, namespace: str | None = None) -> list[dict[str, Any]]:
        return _bridge_rpc("tools.list", {"namespace": namespace})

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        return _bridge_rpc("tools.search", {"query": query, "limit": limit})

    def doc(self, full_name: str) -> dict[str, Any]:
        return _bridge_rpc("tools.doc", {"full_name": full_name})

    def call(self, full_name: str, **kwargs: Any) -> Any:
        if "." not in full_name:
            raise ValueError("full_name must be '<namespace>.<name>'")
        ns, name = full_name.split(".", 1)
        return _bridge_rpc("tools.call", {"namespace": ns, "name": name, "arguments": kwargs})


class _TracesClient:
    """On-demand read-only retrieval over Channel 2 (Raw Trajectory & Pitfall Archive)."""

    def search(self, query: str, *, limit: int = 5, verified_only: bool = False) -> list[dict[str, Any]]:
        return _bridge_rpc("traces.search", {"query": query, "limit": limit, "verified_only": verified_only})

    def read(self, trace_id: str) -> dict[str, Any]:
        return _bridge_rpc("traces.read", {"trace_id": trace_id})

    def pitfalls(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        return _bridge_rpc("traces.pitfalls", {"query": query, "limit": limit})

    def list(self, *, limit: int = 20, verified_only: bool = False) -> list[dict[str, Any]]:
        return _bridge_rpc("traces.list", {"limit": limit, "verified_only": verified_only})

    def stats(self) -> dict[str, Any]:
        return _bridge_rpc("traces.stats", {})


class _CheckpointClient:
    """OS-level workspace snapshot & rollback primitive for branch exploration."""

    @staticmethod
    def _engine() -> WorkspaceCheckpointer:
        workdir = Path(os.environ.get("BTLS_WORKDIR") or Path.cwd()).resolve()
        tree_dir = Path(os.environ.get("BTLS_TREE_DIR") or (workdir / ".btls" / "local")).resolve()
        return WorkspaceCheckpointer(workdir, tree_dir / "checkpoints")

    def save(self, label: str = "") -> dict[str, Any]:
        return self._engine().save(label=label)

    def restore(self, checkpoint_id: str) -> dict[str, Any]:
        return self._engine().restore(checkpoint_id)

    def list(self) -> list[dict[str, Any]]:
        return self._engine().list()

    def diff(self, checkpoint_id: str) -> dict[str, Any]:
        return self._engine().diff(checkpoint_id)


class _MemoryClient:
    """Ergonomic helper for editing `$BTLS_TRANSCRIPT` safely."""

    @staticmethod
    def _path() -> Path:
        p = os.environ.get("BTLS_TRANSCRIPT")
        if not p:
            raise RuntimeError("BTLS_TRANSCRIPT is not set.")
        return Path(p)

    def read(self) -> list[dict[str, Any]]:
        return json.loads(self._path().read_text(encoding="utf-8"))

    def write(self, items: list[dict[str, Any]]) -> None:
        target = self._path()
        raw = (json.dumps(items, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".transcript.", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
                fh.flush()
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def attach_image(self, image_path: str | Path, caption: str = "") -> None:
        """Encode an image as base64 and insert a provider-native image block into transcript.json."""
        img_p = Path(image_path).resolve()
        mime, _ = mimetypes.guess_type(str(img_p))
        mime = mime or "image/png"
        b64 = base64.b64encode(img_p.read_bytes()).decode("ascii")
        provider = os.environ.get("BTLS_PROVIDER", "openai_chat")
        items = self.read()
        if provider == "openai_responses":
            parts: list[dict[str, Any]] = []
            if caption:
                parts.append({"type": "input_text", "text": caption})
            parts.append({"type": "input_image", "image_url": f"data:{mime};base64,{b64}"})
            items.append({"role": "user", "content": parts})
        elif provider == "anthropic":
            parts = []
            if caption:
                parts.append({"type": "text", "text": caption})
            parts.append(
                {"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}}
            )
            items.append({"role": "user", "content": parts})
        elif provider == "gemini":
            parts = []
            if caption:
                parts.append({"text": caption})
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            items.append({"role": "user", "parts": parts})
        else:
            parts = []
            if caption:
                parts.append({"type": "text", "text": caption})
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            items.append({"role": "user", "content": parts})
        self.write(items)


class _StateClient:
    """Simple session-scoped key-value store for passing artifacts across bash commands."""

    @staticmethod
    def _dir() -> Path:
        base = os.environ.get("BTLS_SESSION") or os.environ.get("BTLS_TREE_DIR") or "."
        d = Path(base) / "state"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, key: str, value: Any) -> str:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
        d = self._dir()
        try:
            raw = json.dumps(value, ensure_ascii=False, indent=2)
            p = d / f"{safe}.json"
            p.write_text(raw + "\n", encoding="utf-8")
            (d / f"{safe}.pkl").unlink(missing_ok=True)
            return str(p)
        except TypeError:
            p = d / f"{safe}.pkl"
            p.write_bytes(pickle.dumps(value))
            (d / f"{safe}.json").unlink(missing_ok=True)
            return str(p)

    def load(self, key: str, default: Any = None) -> Any:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
        d = self._dir()
        jp = d / f"{safe}.json"
        if jp.is_file():
            return json.loads(jp.read_text(encoding="utf-8"))
        pp = d / f"{safe}.pkl"
        if pp.is_file():
            return pickle.loads(pp.read_bytes())
        return default

    def keys(self) -> list[str]:
        d = self._dir()
        return sorted({p.stem for p in d.iterdir() if p.suffix in (".json", ".pkl")})


tools = _ToolsClient()
traces = _TracesClient()
checkpoint = _CheckpointClient()
memory = _MemoryClient()
state = _StateClient()

__all__ = ["llm", "agent", "parallel", "tools", "traces", "checkpoint", "memory", "state"]
