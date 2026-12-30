"""Tests for SSE streaming and automatic fallbacks across all 4 native providers."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

from btls.prompt import bash_tool_schema
from btls.providers import create_adapter


class _FakeSSEServer:
    """Local HTTP server capable of returning text/event-stream or application/json."""

    def __init__(self, handler: Callable[[str, dict[str, str], dict[str, Any]], tuple[int, str, str]]) -> None:
        self._handler = handler
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""
        self.requests: list[dict[str, Any]] = []

    def __enter__(self) -> "_FakeSSEServer":
        outer = self

        class _Req(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                body = json.loads(raw) if raw else {}
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                outer.requests.append({"path": self.path, "headers": hdrs, "body": body})
                status, ctype, payload = outer._handler(self.path, hdrs, body)
                data = payload.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Req)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        if self._thread:
            self._thread.join(timeout=3)


class TestSSEStreaming(unittest.TestCase):
    def test_openai_chat_sse_with_reasoning_tool_call_and_usage(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str, str]:
            self.assertEqual(path, "/v1/chat/completions")
            self.assertTrue(body.get("stream"))
            self.assertEqual(body.get("stream_options"), {"include_usage": True})
            chunks = [
                {"choices": [{"delta": {"role": "assistant", "reasoning_content": "think "}}]},
                {"choices": [{"delta": {"reasoning_content": "carefully", "content": "Running "}}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "now.",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_sse_1",
                                        "type": "function",
                                        "function": {"name": "bash", "arguments": '{"com'},
                                    }
                                ],
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": 'mand": "echo hi"}'}}
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 500,
                        "completion_tokens": 80,
                        "prompt_tokens_details": {"cached_tokens": 200},
                    },
                },
            ]
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return 200, "text/event-stream; charset=utf-8", sse

        with _FakeSSEServer(handler) as srv:
            adapter = create_adapter(
                provider="openai_chat",
                model="deepseek-flash",
                api_base=srv.base_url,
                api_key="test",
                stream=True,
            )
            resp = adapter.call(
                system_prompt="sys",
                messages=[adapter.make_user_message("hi")],
                tool_spec=bash_tool_schema(),
            )
            self.assertEqual(resp.text, "Running now.")
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].id, "call_sse_1")
            self.assertEqual(resp.tool_calls[0].arguments, {"command": "echo hi"})
            self.assertEqual(resp.assistant_items[0].get("reasoning_content"), "think carefully")
            self.assertEqual(resp.usage.input_tokens, 500)
            self.assertEqual(resp.usage.cached_input_tokens, 200)
            self.assertEqual(resp.usage.output_tokens, 80)

    def test_openai_chat_stream_options_400_fallback(self) -> None:
        calls = 0

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str, str]:
            nonlocal calls
            calls += 1
            if "stream_options" in body:
                return 400, "application/json", json.dumps({"error": {"message": "unknown field: stream_options"}})
            sse = (
                f"data: {json.dumps({'choices': [{'delta': {'content': 'fallback ok'}, 'finish_reason': 'stop'}]})}\n\n"
                "data: [DONE]\n\n"
            )
            return 200, "text/event-stream", sse

        with _FakeSSEServer(handler) as srv:
            adapter = create_adapter(
                provider="openai_chat",
                model="deepseek-flash",
                api_base=srv.base_url,
                api_key="test",
                stream=True,
            )
            resp = adapter.call(system_prompt="sys", messages=[adapter.make_user_message("hi")], tools=[])
            self.assertEqual(resp.text, "fallback ok")
            self.assertEqual(calls, 2)

    def test_openai_responses_sse(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str, str]:
            self.assertEqual(path, "/v1/responses")
            self.assertTrue(body.get("stream"))
            completed = {
                "type": "response.completed",
                "response": {
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "fc_stream",
                            "name": "bash",
                            "arguments": json.dumps({"command": "pwd"}),
                        }
                    ],
                    "usage": {
                        "input_tokens": 320,
                        "output_tokens": 45,
                        "input_tokens_details": {"cached_tokens": 120},
                    },
                },
            }
            sse = f"event: response.completed\ndata: {json.dumps(completed)}\n\n"
            return 200, "text/event-stream", sse

        with _FakeSSEServer(handler) as srv:
            adapter = create_adapter(
                provider="openai_responses",
                model="gpt-5",
                api_base=srv.base_url,
                api_key="test",
                stream=True,
            )
            resp = adapter.call(
                system_prompt="sys",
                messages=[adapter.make_user_message("hi")],
                tool_spec=bash_tool_schema(),
            )
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].id, "fc_stream")
            self.assertEqual(resp.tool_calls[0].arguments, {"command": "pwd"})
            self.assertEqual(resp.usage.input_tokens, 320)
            self.assertEqual(resp.usage.cached_input_tokens, 120)

    def test_anthropic_sse(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str, str]:
            self.assertEqual(path, "/v1/messages")
            self.assertTrue(body.get("stream"))
            events = [
                (
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "usage": {
                                "input_tokens": 100,
                                "cache_read_input_tokens": 250,
                                "cache_creation_input_tokens": 50,
                            }
                        },
                    },
                ),
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                ),
                (
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Checking"}},
                ),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {}},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "input_json_delta", "partial_json": '{"command": "ls"}'},
                    },
                ),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use"},
                        "usage": {"output_tokens": 60},
                    },
                ),
            ]
            sse = "".join(f"event: {ev}\ndata: {json.dumps(d)}\n\n" for ev, d in events)
            return 200, "text/event-stream", sse

        with _FakeSSEServer(handler) as srv:
            adapter = create_adapter(
                provider="anthropic",
                model="claude-sonnet-4",
                api_base=srv.base_url,
                api_key="test",
                stream=True,
            )
            resp = adapter.call(
                system_prompt="sys",
                messages=[adapter.make_user_message("hi")],
                tool_spec=bash_tool_schema(),
            )
            self.assertEqual(resp.text, "Checking")
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].arguments, {"command": "ls"})
            self.assertEqual(resp.usage.input_tokens, 400)
            self.assertEqual(resp.usage.cached_input_tokens, 250)
            self.assertEqual(resp.usage.output_tokens, 60)

    def test_gemini_sse(self) -> None:
        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, str, str]:
            self.assertEqual(path, "/v1/models/gemini-2.5-pro:streamGenerateContent?alt=sse")
            chunks = [
                {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello "}]}}]},
                {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"text": "world"},
                                    {"functionCall": {"id": "g_sse", "name": "bash", "args": {"command": "date"}}},
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 700,
                        "cachedContentTokenCount": 100,
                        "candidatesTokenCount": 40,
                        "thoughtsTokenCount": 20,
                    },
                },
            ]
            sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
            return 200, "text/event-stream", sse

        with _FakeSSEServer(handler) as srv:
            adapter = create_adapter(
                provider="gemini",
                model="gemini-2.5-pro",
                api_base=srv.base_url,
                api_key="test",
                stream=True,
            )
            resp = adapter.call(
                system_prompt="sys",
                messages=[adapter.make_user_message("hi")],
                tool_spec=bash_tool_schema(),
            )
            self.assertEqual(resp.text, "Hello world")
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].arguments, {"command": "date"})
            self.assertEqual(resp.usage.input_tokens, 700)
            self.assertEqual(resp.usage.output_tokens, 60)


if __name__ == "__main__":
    unittest.main()
