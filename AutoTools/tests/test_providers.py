"""Wire-level tests for all 4 native provider adapters against local HTTP server."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from btls.agent import AgentRunner
from btls.config import RunConfig
from tests.fake_server import FakeLLMServer, chat_text_reply, chat_tool_reply


class TestAllNativeProviders(unittest.TestCase):
    def _run_two_turn(self, provider: str, model: str, handler: Any) -> tuple[Any, list[dict[str, Any]]]:
        with FakeLLMServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = RunConfig(
                model=model,
                provider=provider,
                api_base=srv.base_url,
                api_key="test-key",
                workdir=root,
                session_dir=root / "tree" / "runs" / "root",
                tree_dir=root / "tree",
                run_id="root",
                reasoning_effort="high",
                stream=False,
                quiet=True,
            )
            res = AgentRunner(cfg).run("compute 6*7 via bash")
            return res, srv.requests

    def test_openai_responses_protocol(self) -> None:
        turn = 0

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal turn
            turn += 1
            self.assertEqual(path, "/v1/responses")
            self.assertEqual(len(body["tools"]), 1)
            self.assertEqual(body["tools"][0]["name"], "bash")
            self.assertEqual(body["reasoning"], {"effort": "high"})
            if turn == 1:
                return 200, {
                    "status": "completed",
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "fc_42",
                            "name": "bash",
                            "arguments": json.dumps({"command": "echo $((6*7))"}),
                        }
                    ],
                    "usage": {
                        "input_tokens": 800,
                        "output_tokens": 100,
                        "input_tokens_details": {"cached_tokens": 200},
                    },
                }
            # Verify function_call_output contains 42 and [meter]
            last = body["input"][-1]
            self.assertEqual(last["type"], "function_call_output")
            self.assertIn("42", last["output"])
            self.assertIn("[meter]", last["output"])
            return 200, {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Answer is 42"}],
                    }
                ],
                "usage": {
                    "input_tokens": 1200,
                    "output_tokens": 50,
                    "input_tokens_details": {"cached_tokens": 800},
                },
            }

        res, reqs = self._run_two_turn("openai_responses", "gpt-5", handler)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.final_text, "Answer is 42")
        self.assertEqual(len(reqs), 2)
        self.assertGreater(res.cost_usd, 0.0)

    def test_openai_chat_protocol(self) -> None:
        turn = 0

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal turn
            turn += 1
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(len(body["tools"]), 1)
            if turn == 1:
                return 200, chat_tool_reply("echo $((6*7))", call_id="c42")
            last = body["messages"][-1]
            self.assertEqual(last["role"], "tool")
            self.assertIn("42", last["content"])
            return 200, chat_text_reply("42!")

        res, _ = self._run_two_turn("openai_chat", "deepseek-reasoner", handler)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.final_text, "42!")

    def test_anthropic_protocol(self) -> None:
        turn = 0

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal turn
            turn += 1
            self.assertEqual(path, "/v1/messages")
            self.assertEqual(headers.get("x-api-key"), "test-key")
            self.assertEqual(len(body["tools"]), 1)
            if turn == 1:
                return 200, {
                    "content": [
                        {"type": "tool_use", "id": "tu_42", "name": "bash", "input": {"command": "echo $((6*7))"}}
                    ],
                    "stop_reason": "tool_use",
                    "usage": {
                        "input_tokens": 400,
                        "cache_read_input_tokens": 300,
                        "cache_creation_input_tokens": 100,
                        "output_tokens": 90,
                    },
                }
            last = body["messages"][-1]
            self.assertEqual(last["role"], "user")
            self.assertIn("42", last["content"][0]["content"])
            return 200, {
                "content": [{"type": "text", "text": "Anthropic says 42"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 200, "cache_read_input_tokens": 600, "output_tokens": 40},
            }

        res, _ = self._run_two_turn("anthropic", "claude-opus-5-5", handler)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.final_text, "Anthropic says 42")
        self.assertEqual(res.input_tokens, 400 + 300 + 100 + 200 + 600)
        self.assertEqual(res.cached_input_tokens, 900)
        self.assertEqual(res.cache_write_tokens, 100)

    def test_gemini_protocol(self) -> None:
        turn = 0

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            nonlocal turn
            turn += 1
            self.assertEqual(path, "/v1/models/gemini-2.5-pro:generateContent")
            self.assertEqual(headers.get("x-goog-api-key"), "test-key")
            if turn == 1:
                return 200, {
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "role": "model",
                                "parts": [
                                    {"functionCall": {"id": "g1", "name": "bash", "args": {"command": "echo $((6*7))"}}}
                                ],
                            },
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 900,
                        "cachedContentTokenCount": 300,
                        "candidatesTokenCount": 60,
                        "thoughtsTokenCount": 40,
                    },
                }
            last = body["contents"][-1]
            fr = last["parts"][0]["functionResponse"]
            self.assertEqual(fr["name"], "bash")
            self.assertIn("42", fr["response"]["output"])
            return 200, {
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Gemini says 42"}],
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 30},
            }

        res, _ = self._run_two_turn("gemini", "gemini-2.5-pro", handler)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.final_text, "Gemini says 42")
        self.assertEqual(res.output_tokens, 130)


if __name__ == "__main__":
    unittest.main()
