"""Code-Mode Tool Bridge, MCP Stdio Compiler, Stateless `llm()` Operator & Raw Trace Search.

Clean host-side Unix-socket RPC server handling:
  1. External mounted Python modules (`--tools foo.py`) and MCP stdio servers (`--tools mcp.json`)
     compiled into typed Python stubs (`btls_tools/<ns>.py`) with zero JSON schema bloat.
  2. Stateless `btls_sdk.llm()` operator billed and capped under the shared `TreeLedger`.
  3. Optional read-only BM25 search over `TraceArchive` (`traces.search/pitfalls/read/list/stats`).
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import keyword
import os
import re
import secrets
import socketserver
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import infer_provider, resolve_api_base, resolve_api_key, resolve_pricing
from .ledger import TreeLedger
from .providers import create_adapter
from .sdk import pop_bridge_context, push_bridge_context
from .traces import TraceArchive


def _safe_ident(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    if keyword.iskeyword(cleaned):
        cleaned = f"{cleaned}_"
    return cleaned


def _py_type_from_schema(prop: dict[str, Any]) -> str:
    t = prop.get("type")
    mapping = {
        "string": "str",
        "integer": "int",
        "number": "float",
        "boolean": "bool",
        "array": "list[Any]",
        "object": "dict[str, Any]",
    }
    if isinstance(t, str):
        return mapping.get(t, "Any")
    if isinstance(t, list):
        parts = [mapping.get(x, "Any") for x in t if x != "null"]
        base = parts[0] if parts else "Any"
        return f"{base} | None" if "null" in t else base
    return "Any"


def _schema_from_callable(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    type_map = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }
    for pname, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        ann = param.annotation
        jtype = "string"
        if ann in type_map:
            jtype = type_map[ann]
        elif isinstance(ann, str):
            low = ann.lower()
            if "int" in low:
                jtype = "integer"
            elif "float" in low:
                jtype = "number"
            elif "bool" in low:
                jtype = "boolean"
            elif "list" in low:
                jtype = "array"
            elif "dict" in low:
                jtype = "object"
        entry: dict[str, Any] = {"type": jtype}
        if param.default is not inspect.Parameter.empty:
            entry["default"] = param.default
        else:
            required.append(pname)
        props[pname] = entry
    return {"type": "object", "properties": props, "required": required}


def _load_py_module(path: Path, mod_name: str) -> Any:
    if "btls_sdk" not in sys.modules:
        from . import sdk as _btls_sdk

        sys.modules["btls_sdk"] = _btls_sdk
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Python module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tool(
    *,
    namespace: str | None = None,
    name: str | None = None,
    description: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Optional decorator for marking Python functions in `--tools mytools.py` files."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        setattr(fn, "_btls_tool_meta", {"namespace": namespace, "name": name, "description": description})
        return fn

    return deco


@dataclass
class ToolEntry:
    namespace: str
    name: str
    description: str
    parameters: dict[str, Any]
    source: str  # "python" | "mcp"
    handler: Callable[[dict[str, Any]], Any]
    returns: str = "Any"
    raw_name: str | None = None
    source_path: str | None = None
    tags: list[str] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.namespace}.{self.name}"

    def signature_str(self) -> str:
        props = (self.parameters or {}).get("properties") or {}
        req = set((self.parameters or {}).get("required") or [])
        args: list[str] = []
        ordered = [k for k in props if k in req] + [k for k in props if k not in req]
        for pname in ordered:
            pdef = props[pname] if isinstance(props[pname], dict) else {}
            tstr = _py_type_from_schema(pdef)
            if pname in req:
                args.append(f"{pname}: {tstr}")
            else:
                default_val = pdef.get("default", None)
                args.append(f"{pname}: {tstr} = {default_val!r}")
        return f"{self.name}({', '.join(args)}) -> {self.returns}"

    def summary_dict(self) -> dict[str, Any]:
        return {
            "full_name": self.full_name,
            "signature": self.signature_str(),
            "description": self.description.splitlines()[0][:160] if self.description else "",
            "source": self.source,
            "tags": list(self.tags),
        }

    def doc_dict(self, stub_path: str | None = None) -> dict[str, Any]:
        return {
            "full_name": self.full_name,
            "namespace": self.namespace,
            "name": self.name,
            "signature": self.signature_str(),
            "description": self.description,
            "parameters": self.parameters,
            "source": self.source,
            "tags": list(self.tags),
            "stub_path": stub_path,
            "module_path": self.source_path,
        }


class MCPStdioClient:
    """Minimal stdlib-only MCP JSON-RPC 2.0 stdio client (supports newline-delimited & Content-Length)."""

    def __init__(self, server_name: str, command: str, args: list[str], env: dict[str, str] | None = None) -> None:
        self.server_name = server_name
        self.command = command
        self.args = list(args)
        self.env = dict(env or {})
        self._lock = threading.Lock()
        self._req_id = 0
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        merged_env = dict(os.environ)
        merged_env.update(self.env)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=merged_env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "btls", "version": "0.4.0"},
            },
        )
        self._notify("notifications/initialized", {})

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=2)
                except Exception:
                    pass

    def _send(self, msg: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        raw = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(raw)
        self._proc.stdin.flush()

    def _read_message(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP server '{self.server_name}' closed stdout")
            s = line.decode("utf-8", errors="replace").strip()
            if not s:
                continue
            if s.lower().startswith("content-length:"):
                length = int(s.split(":", 1)[1].strip())
                while True:
                    hdr = self._proc.stdout.readline()
                    if not hdr or hdr in (b"\r\n", b"\n"):
                        break
                body = self._proc.stdout.read(length)
                return json.loads(body.decode("utf-8", errors="replace"))
            if s.startswith("{"):
                return json.loads(s)

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        with self._lock:
            self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _request(self, method: str, params: dict[str, Any]) -> Any:
        with self._lock:
            self._req_id += 1
            rid = self._req_id
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            while True:
                msg = self._read_message()
                if msg.get("id") != rid:
                    continue
                if "error" in msg and msg["error"] is not None:
                    raise RuntimeError(f"MCP error ({self.server_name}/{method}): {msg['error']}")
                return msg.get("result")

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._request("tools/list", {})
        return list((res or {}).get("tools") or [])

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        res = self._request("tools/call", {"name": tool_name, "arguments": arguments})
        if isinstance(res, dict):
            if res.get("isError"):
                raise RuntimeError(f"MCP tool error: {res.get('content')}")
            content = res.get("content")
            if isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict):
                if content[0].get("type") == "text" and isinstance(content[0].get("text"), str):
                    txt = content[0]["text"]
                    try:
                        return json.loads(txt)
                    except Exception:
                        return txt
            return content if content is not None else res
        return res


class ToolRegistry:
    """Holds mounted external Python tools and MCP stdio servers."""

    def __init__(self) -> None:
        self._entries: dict[str, ToolEntry] = {}
        self._mcp_clients: list[MCPStdioClient] = []
        self._lock = threading.RLock()

    def register_entry(self, entry: ToolEntry) -> None:
        with self._lock:
            self._entries[entry.full_name] = entry

    def namespaces(self) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for e in self._entries.values():
                counts[e.namespace] = counts.get(e.namespace, 0) + 1
            return dict(sorted(counts.items()))

    def all_entries(self, namespace: str | None = None) -> list[ToolEntry]:
        with self._lock:
            items = list(self._entries.values())
        if namespace:
            items = [e for e in items if e.namespace == namespace]
        return sorted(items, key=lambda e: (e.namespace, e.name))

    def get(self, full_name: str) -> ToolEntry | None:
        with self._lock:
            return self._entries.get(full_name)

    def search(self, query: str, limit: int = 10) -> list[ToolEntry]:
        tokens = [t for t in re.findall(r"[a-z0-9_]+", query.lower()) if t]
        scored: list[tuple[float, ToolEntry]] = []
        for entry in self.all_entries():
            if not tokens:
                scored.append((1.0, entry))
                continue
            hay_name = f"{entry.namespace} {entry.name}".lower()
            hay_desc = entry.description.lower()
            hay_tags = " ".join(entry.tags).lower()
            hay_params = json.dumps(entry.parameters, ensure_ascii=False).lower()
            score = 0.0
            for tok in tokens:
                if tok in hay_name:
                    score += 4.0
                if tok in hay_tags:
                    score += 3.0
                if tok in hay_desc:
                    score += 2.0
                if tok in hay_params:
                    score += 1.0
            if score > 0:
                scored.append((score, entry))
        scored.sort(key=lambda pair: (-pair[0], pair[1].full_name))
        return [e for _, e in scored[:limit]]

    def load_python_file(self, path: Path) -> int:
        mod = _load_py_module(path, f"btls_ext_{_safe_ident(path.stem)}_{secrets.token_hex(2)}")
        default_ns = _safe_ident(getattr(mod, "NAMESPACE", path.stem))
        count = 0

        explicit = getattr(mod, "TOOLS", None)
        if isinstance(explicit, list):
            for item in explicit:
                if isinstance(item, ToolEntry):
                    self.register_entry(item)
                    count += 1
                elif callable(item):
                    count += self._register_py_callable(item, default_ns, str(path))
            return count
        if isinstance(explicit, dict):
            for ns_or_name, fn_or_dict in explicit.items():
                if isinstance(fn_or_dict, dict):
                    ns = _safe_ident(ns_or_name)
                    for fname, fn in fn_or_dict.items():
                        if callable(fn):
                            count += self._register_py_callable(fn, ns, str(path), override_name=fname)
                elif callable(fn_or_dict):
                    count += self._register_py_callable(fn_or_dict, default_ns, str(path), override_name=ns_or_name)
            return count

        decorated = []
        public_fns = []
        for attr_name, obj in vars(mod).items():
            if not callable(obj) or getattr(obj, "__module__", None) != mod.__name__:
                continue
            if hasattr(obj, "_btls_tool_meta"):
                decorated.append(obj)
            elif not attr_name.startswith("_") and inspect.isfunction(obj):
                public_fns.append(obj)

        for fn in decorated or public_fns:
            count += self._register_py_callable(fn, default_ns, str(path))
        return count

    def _register_py_callable(
        self,
        fn: Callable[..., Any],
        default_ns: str,
        source_path: str,
        override_name: str | None = None,
    ) -> int:
        meta = getattr(fn, "_btls_tool_meta", None) or {}
        ns = _safe_ident(meta.get("namespace") or default_ns)
        name = _safe_ident(override_name or meta.get("name") or fn.__name__)
        desc = (meta.get("description") or inspect.getdoc(fn) or f"Call {ns}.{name}.").strip()
        params = _schema_from_callable(fn)

        def _invoke(kwargs: dict[str, Any], _fn: Callable[..., Any] = fn) -> Any:
            return _fn(**kwargs)

        self.register_entry(
            ToolEntry(
                namespace=ns,
                name=name,
                description=desc,
                parameters=params,
                source="python",
                handler=_invoke,
                source_path=source_path,
            )
        )
        return 1

    def load_json_config(self, path: Path) -> int:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        count = 0
        for srv_name, srv_cfg in (cfg.get("mcpServers") or {}).items():
            client = MCPStdioClient(
                server_name=srv_name,
                command=str(srv_cfg["command"]),
                args=[str(a) for a in (srv_cfg.get("args") or [])],
                env={str(k): str(v) for k, v in (srv_cfg.get("env") or {}).items()},
            )
            client.start()
            self._mcp_clients.append(client)
            ns = _safe_ident(srv_name)
            for tdef in client.list_tools():
                raw_name = str(tdef["name"])
                py_name = _safe_ident(raw_name)
                desc = str(tdef.get("description") or f"MCP tool {srv_name}.{raw_name}")
                schema = tdef.get("inputSchema") or {"type": "object", "properties": {}}

                def _call(kwargs: dict[str, Any], _c: MCPStdioClient = client, _rn: str = raw_name) -> Any:
                    return _c.call_tool(_rn, kwargs)

                self.register_entry(
                    ToolEntry(
                        namespace=ns,
                        name=py_name,
                        description=desc,
                        parameters=schema,
                        source="mcp",
                        handler=_call,
                        raw_name=raw_name,
                        source_path=str(path),
                    )
                )
                count += 1
        return count

    def load_source(self, source: str) -> int:
        p = Path(source).resolve()
        if p.suffix == ".py":
            return self.load_python_file(p)
        if p.suffix == ".json":
            return self.load_json_config(p)
        raise ValueError(f"Unsupported tool source (expected .py or .json): {source}")

    def close(self) -> None:
        for client in self._mcp_clients:
            client.close()
        self._mcp_clients.clear()


_CLIENT_STUB_CODE = '''"""Auto-generated Unix-socket RPC client for btls_tools (Code Mode)."""
from __future__ import annotations

import json
import os
import socket
from typing import Any


def rpc_call(method: str, params: dict[str, Any] | None = None) -> Any:
    sock_path = os.environ.get("BTLS_BRIDGE_SOCK")
    if not sock_path:
        raise RuntimeError("BTLS_BRIDGE_SOCK is not set; btls_tools must run inside a btls session.")
    token = os.environ.get("BTLS_BRIDGE_TOKEN", "")
    req = {
        "token": token,
        "method": method,
        "params": params or {},
        "caller_run_id": os.environ.get("BTLS_RUN_ID", "root"),
    }
    payload = (json.dumps(req, ensure_ascii=False) + "\\n").encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(600.0)
        s.connect(sock_path)
        s.sendall(payload)
        chunks: list[bytes] = []
        while True:
            buf = s.recv(65536)
            if not buf:
                break
            chunks.append(buf)
            if b"\\n" in buf:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError("Empty response from btls ToolBridgeServer")
    resp = json.loads(raw)
    if not resp.get("ok"):
        raise RuntimeError(resp.get("error") or "ToolBridge RPC error")
    return resp.get("result")
'''


def compile_tool_stubs(registry: ToolRegistry, pylib_dir: Path) -> Path:
    """Compile mounted external/MCP tools into `<pylib_dir>/btls_tools/`."""
    pkg_dir = pylib_dir / "btls_tools"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "_client.py").write_text(_CLIENT_STUB_CODE, encoding="utf-8")

    by_ns: dict[str, list[ToolEntry]] = {}
    manifest: dict[str, Any] = {"namespaces": {}, "tools": {}}
    for entry in registry.all_entries():
        by_ns.setdefault(entry.namespace, []).append(entry)
        manifest["namespaces"][entry.namespace] = manifest["namespaces"].get(entry.namespace, 0) + 1

    for existing in pkg_dir.glob("*.py"):
        if existing.name in ("__init__.py", "_client.py"):
            continue
        if existing.stem not in by_ns:
            try:
                existing.unlink()
            except OSError:
                pass

    for ns, entries in sorted(by_ns.items()):
        lines = [
            f'"""Auto-generated Code-Mode Python module for namespace `{ns}`."""',
            "from __future__ import annotations",
            "from typing import Any",
            "from ._client import rpc_call as _rpc_call",
            "",
        ]
        for e in entries:
            props = (e.parameters or {}).get("properties") or {}
            req = set((e.parameters or {}).get("required") or [])
            ordered = [k for k in props if k in req] + [k for k in props if k not in req]

            sig_parts: list[str] = []
            kw_entries: list[str] = []
            for pname in ordered:
                safe_p = _safe_ident(pname)
                pdef = props[pname] if isinstance(props[pname], dict) else {}
                tstr = _py_type_from_schema(pdef)
                if pname in req:
                    sig_parts.append(f"{safe_p}: {tstr}")
                    kw_entries.append(f"{pname!r}: {safe_p}")
                else:
                    default_val = pdef.get("default", None)
                    sig_parts.append(f"{safe_p}: {tstr} = {default_val!r}")
                    kw_entries.append(f"{pname!r}: {safe_p}")

            doc_lines = [e.description.strip() or f"Call {e.full_name}."]
            if props:
                doc_lines.append("")
                doc_lines.append("Args:")
                for pname in ordered:
                    pdef = props[pname] if isinstance(props[pname], dict) else {}
                    pdesc = pdef.get("description") or _py_type_from_schema(pdef)
                    doc_lines.append(f"    {pname}: {pdesc}")
            doc_str = "\n".join(doc_lines).replace('"""', '\\"\\"\\"')

            lines.append(f"def {e.name}({', '.join(sig_parts)}) -> Any:")
            lines.append(f'    """{doc_str}"""')
            if kw_entries:
                lines.append(f"    _args = {{{', '.join(kw_entries)}}}")
                lines.append("    _args = {k: v for k, v in _args.items() if v is not None}")
            else:
                lines.append("    _args = {}")
            lines.append(
                f"    return _rpc_call('tools.call', {{'namespace': {ns!r}, 'name': {e.name!r}, 'arguments': _args}})"
            )
            lines.append("")

            mod_file = pkg_dir / f"{ns}.py"
            manifest["tools"][e.full_name] = e.doc_dict(stub_path=str(mod_file))

        (pkg_dir / f"{ns}.py").write_text("\n".join(lines), encoding="utf-8")

    init_lines = [
        '"""Auto-generated btls_tools package (Code Mode)."""',
        "from __future__ import annotations",
        f"NAMESPACES = {sorted(by_ns.keys())!r}",
    ]
    for ns in sorted(by_ns):
        init_lines.append(f"from . import {ns} as {ns}")
    init_lines.append("")
    (pkg_dir / "__init__.py").write_text("\n".join(init_lines), encoding="utf-8")
    (pkg_dir / "_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return pkg_dir


def _normalize_schema_hint(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object"}
    if "type" in schema or "properties" in schema:
        return schema
    shorthand_map = {
        "str": "string",
        "string": "string",
        "int": "integer",
        "integer": "integer",
        "float": "number",
        "number": "number",
        "bool": "boolean",
        "boolean": "boolean",
        "list": "array",
        "array": "array",
        "dict": "object",
        "object": "object",
    }
    props: dict[str, Any] = {}
    for k, v in schema.items():
        if isinstance(v, str):
            props[k] = {"type": shorthand_map.get(v.lower(), "string")}
        elif isinstance(v, dict):
            props[k] = _normalize_schema_hint(v)
        elif isinstance(v, list) and v:
            props[k] = {"type": "array", "items": {"type": shorthand_map.get(str(v[0]).lower(), "string")}}
        else:
            props[k] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props.keys())}


def _extract_json_value(text: str) -> Any:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except Exception:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        i = raw.find(open_c)
        j = raw.rfind(close_c)
        if i != -1 and j > i:
            try:
                return json.loads(raw[i : j + 1])
            except Exception:
                pass
    raise ValueError(f"LLM did not return valid JSON: {text[:300]}")


class _ThreadingUnixStreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class ToolBridgeServer:
    """Host-side Unix-socket RPC server for external tools, MCP, `llm()` ops, and raw trace search."""

    def __init__(
        self,
        *,
        tree_dir: Path,
        pylib_dir: Path,
        registry: ToolRegistry,
        ledger: TreeLedger,
        default_provider: str,
        default_model: str,
        default_api_base: str,
        default_api_key: str,
        stream: bool = True,
        tree_max_cost_usd: float | None = None,
        deadline_ts: float | None = None,
        workdir: Path | None = None,
        traces: TraceArchive | None = None,
    ) -> None:
        self.tree_dir = tree_dir
        self.pylib_dir = pylib_dir
        self.registry = registry
        self.ledger = ledger
        self.default_provider = default_provider
        self.default_model = default_model
        self.default_api_base = default_api_base
        self.default_api_key = default_api_key
        self.stream = stream
        self.tree_max_cost_usd = tree_max_cost_usd
        self.deadline_ts = deadline_ts
        self.workdir = workdir
        self.traces = traces

        self.socket_path = Path(f"/tmp/btls_bridge_{os.getpid()}_{secrets.token_hex(4)}.sock")
        self.token = secrets.token_hex(16)
        self._server: _ThreadingUnixStreamServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        compile_tool_stubs(self.registry, self.pylib_dir)
        if self.socket_path.exists():
            self.socket_path.unlink()
        bridge = self

        class _Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                raw = self.rfile.readline()
                if not raw:
                    return
                try:
                    req = json.loads(raw.decode("utf-8", errors="replace"))
                    if req.get("token") != bridge.token:
                        resp = {"ok": False, "error": "unauthorized bridge token"}
                    else:
                        result = bridge.dispatch(
                            str(req.get("method") or ""),
                            dict(req.get("params") or {}),
                            caller_run_id=str(req.get("caller_run_id") or "root"),
                        )
                        resp = {"ok": True, "result": result}
                except Exception as exc:
                    resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                encoded = (json.dumps(resp, ensure_ascii=False, default=str) + "\n").encode("utf-8")
                try:
                    self.wfile.write(encoded)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        self._server = _ThreadingUnixStreamServer(str(self.socket_path), _Handler)
        os.chmod(self.socket_path, 0o600)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass
        self.registry.close()

    def dispatch(self, method: str, params: dict[str, Any], *, caller_run_id: str) -> Any:
        if method == "tools.namespaces":
            return self.registry.namespaces()

        if method == "tools.list":
            ns = params.get("namespace")
            entries = self.registry.all_entries(namespace=str(ns) if ns else None)
            return [e.summary_dict() for e in entries]

        if method == "tools.search":
            q = str(params.get("query") or "")
            limit = int(params.get("limit") or 10)
            return [e.summary_dict() for e in self.registry.search(q, limit=limit)]

        if method == "tools.doc":
            fname = str(params.get("full_name") or "")
            entry = self.registry.get(fname)
            if entry is None:
                raise KeyError(f"tool '{fname}' not found")
            stub = str(self.pylib_dir / "btls_tools" / f"{entry.namespace}.py")
            return entry.doc_dict(stub_path=stub)

        if method == "tools.call":
            ns = str(params.get("namespace") or "")
            name = str(params.get("name") or "")
            args = dict(params.get("arguments") or {})
            full = f"{ns}.{name}"
            entry = self.registry.get(full)
            if entry is None:
                self.ledger.record_tool_call(full_name=full, ok=False)
                raise KeyError(f"tool '{full}' not found")

            push_bridge_context(str(self.socket_path), self.token, caller_run_id)
            try:
                out = entry.handler(args)
                self.ledger.record_tool_call(full_name=full, ok=True)
                return out
            except Exception:
                self.ledger.record_tool_call(full_name=full, ok=False)
                raise
            finally:
                pop_bridge_context()

        if method == "traces.search":
            if self.traces is None:
                return []
            return self.traces.search(
                str(params.get("query") or ""),
                limit=int(params.get("limit") or 5),
                verified_only=bool(params.get("verified_only", False)),
            )

        if method == "traces.read":
            if self.traces is None:
                raise KeyError("No trace archive configured for this session.")
            rec = self.traces.get_trace(str(params.get("trace_id") or ""))
            if rec is None:
                raise KeyError(f"trace '{params.get('trace_id')}' not found")
            return rec

        if method == "traces.pitfalls":
            if self.traces is None:
                return []
            return self.traces.search_pitfalls(
                str(params.get("query") or ""),
                limit=int(params.get("limit") or 5),
            )

        if method == "traces.list":
            if self.traces is None:
                return []
            return self.traces.list_traces(
                limit=int(params.get("limit") or 20),
                verified_only=bool(params.get("verified_only", False)),
            )

        if method == "traces.stats":
            if self.traces is None:
                return {"total_traces": 0}
            return self.traces.stats()

        if method == "llm.call":
            return self._handle_llm_call(params, caller_run_id=caller_run_id)

        raise ValueError(f"Unknown ToolBridge method: {method}")

    def _handle_llm_call(self, params: dict[str, Any], *, caller_run_id: str) -> Any:
        b_status, b_reason = self.ledger.check_boundaries(
            run_id=caller_run_id,
            max_cost_usd=None,
            tree_max_cost_usd=self.tree_max_cost_usd,
            deadline_ts=self.deadline_ts,
        )
        if b_status is not None:
            raise RuntimeError(f"Budget/time boundary reached ({b_status}): {b_reason}")

        prompt = str(params.get("prompt") or "")
        if not prompt:
            raise ValueError("llm() prompt must be non-empty")
        model = str(params.get("model") or self.default_model)
        if params.get("provider"):
            provider = str(params["provider"])
        elif model != self.default_model:
            provider = infer_provider(model)
        else:
            provider = self.default_provider
        if params.get("api_base"):
            api_base = str(params["api_base"])
        elif provider != self.default_provider:
            api_base = resolve_api_base(provider)
        else:
            api_base = self.default_api_base
        api_key = (
            self.default_api_key
            if (provider == self.default_provider and self.default_api_key)
            else resolve_api_key(provider)
        )
        max_tokens = int(params.get("max_tokens") or 4096)
        temperature = float(params["temperature"]) if params.get("temperature") is not None else None
        top_p = float(params["top_p"]) if params.get("top_p") is not None else None
        caller_tool = str(params.get("caller_tool") or "") or None
        raw_stack = params.get("caller_tool_stack")
        caller_tool_stack = [str(s) for s in raw_stack if s] if isinstance(raw_stack, list) else None
        schema = params.get("schema")
        sys_prompt = str(
            params.get("system")
            or "You are a precise stateless function operator. Answer directly and concisely."
        )

        json_mode = False
        norm_schema: dict[str, Any] | None = None
        if schema is not None:
            json_mode = True
            norm_schema = _normalize_schema_hint(schema)
            sys_prompt += (
                "\nReturn ONLY a single valid JSON object matching this schema (no markdown prose):\n"
                + json.dumps(norm_schema, ensure_ascii=False)
            )

        adapter = create_adapter(
            provider=provider,
            model=model,
            api_base=api_base,
            api_key=api_key,
            max_tokens=max_tokens,
            stream=self.stream,
        )
        pricing = resolve_pricing(model)
        messages = [adapter.make_user_message(prompt)]
        resp = adapter.call(
            system_prompt=sys_prompt,
            messages=messages,
            tools=[],
            json_mode=json_mode,
            temperature=temperature,
            top_p=top_p,
        )

        def _bill(r: Any) -> None:
            cost = (
                pricing.cost_usd(
                    input_tokens=r.usage.input_tokens,
                    cached_input_tokens=r.usage.cached_input_tokens,
                    cache_write_tokens=r.usage.cache_write_tokens,
                    output_tokens=r.usage.output_tokens,
                )
                if pricing is not None
                else 0.0
            )
            self.ledger.record_llm_op(
                caller_run_id=caller_run_id,
                model=model,
                input_tokens=r.usage.input_tokens,
                cached_input_tokens=r.usage.cached_input_tokens,
                cache_write_tokens=r.usage.cache_write_tokens,
                output_tokens=r.usage.output_tokens,
                cost_usd=cost,
                caller_tool=caller_tool,
                caller_tool_stack=caller_tool_stack,
            )

        _bill(resp)
        if schema is None:
            return resp.text

        try:
            return _extract_json_value(resp.text)
        except Exception:
            repair_prompt = (
                "Your previous output was not valid JSON. Convert it strictly into a single valid JSON object "
                f"matching schema {json.dumps(norm_schema, ensure_ascii=False)}:\n\n{resp.text[:3000]}"
            )
            resp2 = adapter.call(
                system_prompt="Return ONLY valid JSON.",
                messages=[adapter.make_user_message(repair_prompt)],
                tools=[],
                json_mode=True,
                temperature=0.0,
            )
            _bill(resp2)
            return _extract_json_value(resp2.text)
