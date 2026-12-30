"""Persistent per-session Python kernel (`btls py`) for stateful Programmatic Tool Calling.

Variables (`rows`, `df`, intermediate results) survive in RAM across turns without
serializing through the LLM context window. Pre-imports `btls_sdk`, mounted `btls_tools`,
and exposes the Librarian-maintained `tools/` package with automatic call telemetry.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import io
import json
import os
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any


def _summarize_value(val: Any) -> str:
    tname = type(val).__name__
    try:
        if isinstance(val, (list, tuple, set, dict)):
            return f"{tname}(len={len(val)})"
        if isinstance(val, (str, bytes)):
            return f"{tname}(len={len(val)})"
        shape = getattr(val, "shape", None)
        if shape is not None:
            return f"{tname}(shape={shape})"
    except Exception:
        pass
    r = repr(val)
    return f"{tname}: {r[:60]}" if len(r) > 60 else f"{tname}: {r}"


class PersistentPythonKernel:
    """In-process stateful execution engine backed by a Unix domain socket."""

    def __init__(self, *, workdir: Path, sock_path: Path, pylib_dir: Path | None = None) -> None:
        self.workdir = workdir
        self.sock_path = sock_path
        self.pylib_dir = pylib_dir
        self._lock = threading.Lock()
        self._server: socketserver.UnixStreamServer | None = None
        self._ns: dict[str, Any] = {}
        self._reserved_keys: set[str] = set()
        self._init_namespace()

    def _init_namespace(self) -> None:
        if self.pylib_dir and str(self.pylib_dir) not in sys.path:
            sys.path.insert(0, str(self.pylib_dir))
        tools_pkg_env = os.environ.get("BTLS_TOOLS_PKG")
        if tools_pkg_env:
            pkg_parent = str(Path(tools_pkg_env).resolve().parent)
            if pkg_parent not in sys.path:
                sys.path.insert(0, pkg_parent)
        os.chdir(self.workdir)
        from . import sdk

        self._ns = {
            "__name__": "__main__",
            "__builtins__": __builtins__,
            "json": json,
            "os": os,
            "Path": Path,
            "llm": sdk.llm,
            "agent": sdk.agent,
            "parallel": sdk.parallel,
            "tools": sdk.tools,
            "traces": sdk.traces,
            "checkpoint": sdk.checkpoint,
            "memory": sdk.memory,
            "state": sdk.state,
        }
        self._refresh_tool_modules()
        self._reserved_keys = set(self._ns.keys())

    def _refresh_tool_modules(self) -> None:
        if self.pylib_dir is not None:
            tools_pkg = self.pylib_dir / "btls_tools"
            if tools_pkg.is_dir():
                importlib.invalidate_caches()
                try:
                    if "btls_tools" in sys.modules:
                        pkg = importlib.reload(sys.modules["btls_tools"])
                    else:
                        pkg = importlib.import_module("btls_tools")
                    self._ns["btls_tools"] = pkg
                    active_ns = set(getattr(pkg, "NAMESPACES", []))
                    for mod_key in list(sys.modules.keys()):
                        if mod_key.startswith("btls_tools.") and mod_key not in ("btls_tools._client",):
                            ns_part = mod_key.split(".", 1)[1]
                            if ns_part not in active_ns:
                                del sys.modules[mod_key]
                                if getattr(self._ns.get(ns_part), "__name__", "") == mod_key:
                                    self._ns.pop(ns_part, None)
                    for ns_name in sorted(active_ns):
                        mod_name = f"btls_tools.{ns_name}"
                        if mod_name in sys.modules:
                            mod = importlib.reload(sys.modules[mod_name])
                        else:
                            mod = importlib.import_module(mod_name)
                        if ns_name not in self._ns or getattr(self._ns[ns_name], "__name__", "").startswith(
                            "btls_tools."
                        ):
                            self._ns[ns_name] = mod
                except Exception:
                    pass

    def execute(self, code: str) -> dict[str, Any]:
        with self._lock:
            self._refresh_tool_modules()
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            ok = True
            expr_repr: str | None = None
            try:
                tree = ast.parse(code, filename="<btls-py>", mode="exec")
                last_expr: ast.Expr | None = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last_expr = tree.body.pop()
                with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                    if tree.body:
                        exec(compile(tree, "<btls-py>", "exec"), self._ns, self._ns)
                    if last_expr is not None:
                        val = eval(compile(ast.Expression(last_expr.value), "<btls-py>", "eval"), self._ns, self._ns)
                        if val is not None:
                            self._ns["_"] = val
                            expr_repr = repr(val)
            except BaseException:
                ok = False
                traceback.print_exc(file=stderr_buf)

            out = stdout_buf.getvalue()
            err = stderr_buf.getvalue()
            if expr_repr is not None and not out.endswith(expr_repr + "\n"):
                out = f"{out}{expr_repr}\n" if out else f"{expr_repr}\n"
            return {"ok": ok, "stdout": out, "stderr": err}

    def list_vars(self) -> dict[str, str]:
        with self._lock:
            out: dict[str, str] = {}
            for k, v in sorted(self._ns.items()):
                if k.startswith("_") or k in self._reserved_keys:
                    continue
                if getattr(v, "__name__", "").startswith("btls_tools."):
                    continue
                out[k] = _summarize_value(v)
            return out

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._init_namespace()
            return {"ok": True, "message": "kernel namespace reset"}

    def serve_forever(self) -> None:
        if self.sock_path.exists():
            self.sock_path.unlink()
        kernel = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                raw = self.rfile.readline()
                if not raw:
                    return
                try:
                    req = json.loads(raw.decode("utf-8", errors="replace"))
                    op = req.get("op")
                    if op == "exec":
                        resp = kernel.execute(str(req.get("code") or ""))
                    elif op == "vars":
                        resp = {"ok": True, "vars": kernel.list_vars()}
                    elif op == "reset":
                        resp = kernel.reset()
                    elif op == "ping":
                        resp = {"ok": True, "pid": os.getpid()}
                    elif op == "shutdown":
                        resp = {"ok": True}
                        threading.Thread(target=self.server.shutdown, daemon=True).start()
                    else:
                        resp = {"ok": False, "stderr": f"unknown op: {op}"}
                except Exception as exc:
                    resp = {"ok": False, "stderr": f"{type(exc).__name__}: {exc}"}
                self.wfile.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()

        self._server = socketserver.UnixStreamServer(str(self.sock_path), _Handler)
        os.chmod(self.sock_path, 0o600)
        try:
            self._server.serve_forever()
        finally:
            self._server.server_close()
            if self.sock_path.exists():
                try:
                    self.sock_path.unlink()
                except OSError:
                    pass


def ensure_kernel_started(sock_path: Path, workdir: Path, pylib_dir: Path | None = None) -> None:
    """Lazily spawn a detached persistent Python kernel daemon for this session if not running."""
    if sock_path.exists():
        try:
            res = kernel_rpc(sock_path, {"op": "ping"}, timeout_s=2.0)
            if res.get("ok"):
                return
        except Exception:
            try:
                sock_path.unlink()
            except OSError:
                pass

    cmd = [
        sys.executable,
        "-m",
        "btls.pykernel",
        "--sock",
        str(sock_path),
        "--workdir",
        str(workdir),
    ]
    if pylib_dir is not None:
        cmd.extend(["--pylib", str(pylib_dir)])

    subprocess.Popen(
        cmd,
        cwd=str(workdir),
        env=dict(os.environ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                res = kernel_rpc(sock_path, {"op": "ping"}, timeout_s=1.0)
                if res.get("ok"):
                    return
            except Exception:
                pass
        time.sleep(0.05)
    raise RuntimeError(f"Timed out starting persistent btls Python kernel at {sock_path}")


def kernel_rpc(sock_path: Path, req: dict[str, Any], timeout_s: float = 600.0) -> dict[str, Any]:
    payload = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout_s)
        s.connect(str(sock_path))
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
        raise RuntimeError("Empty response from btls Python kernel")
    return json.loads(raw)


def shutdown_kernel(sock_path: Path) -> None:
    if not sock_path.exists():
        return
    try:
        kernel_rpc(sock_path, {"op": "shutdown"}, timeout_s=2.0)
    except Exception:
        pass
    try:
        sock_path.unlink()
    except OSError:
        pass


def make_kernel_socket_path(run_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_id)[:20]
    return Path(f"/tmp/btls_py_{os.getpid()}_{safe}_{secrets.token_hex(3)}.sock")


def _cli_main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sock", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--pylib", default=None)
    args = ap.parse_args()
    kernel = PersistentPythonKernel(
        workdir=Path(args.workdir).resolve(),
        sock_path=Path(args.sock),
        pylib_dir=Path(args.pylib).resolve() if args.pylib else None,
    )
    kernel.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
