"""Local ThreadingHTTPServer simulating native LLM API endpoints for offline tests."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

HandlerFn = Callable[[str, dict[str, str], dict[str, Any]], tuple[int, dict[str, Any]]]


class FakeLLMServer:
    """In-process threaded HTTP server capturing every request and delegating to a handler."""

    def __init__(self, handler: HandlerFn) -> None:
        self._handler = handler
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _ReqHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.requests.append({"path": self.path, "headers": hdrs, "body": body})
                try:
                    status, resp = parent._handler(self.path, hdrs, body)
                except BaseException as exc:
                    status = 400
                    resp = {"error": {"message": f"FakeLLMServer handler error: {type(exc).__name__}: {exc}"}}
                encoded = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _ReqHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> FakeLLMServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def chat_tool_reply(
    command: str,
    *,
    call_id: str = "call_1",
    timeout_s: int | None = None,
    prompt_tokens: int = 1000,
    cached_tokens: int = 200,
    completion_tokens: int = 150,
) -> dict[str, Any]:
    args: dict[str, Any] = {"command": command}
    if timeout_s is not None:
        args["timeout_s"] = timeout_s
    return {
        "id": f"chatcmpl_{call_id}",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps(args),
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }


def chat_text_reply(
    text: str,
    *,
    prompt_tokens: int = 1000,
    cached_tokens: int = 400,
    completion_tokens: int = 120,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl_final",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": text},
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
        },
    }
