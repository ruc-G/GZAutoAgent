"""Tests for editable transcript adoption, tail preservation, validation, and API-400 rollback."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from btls.agent import AgentRunner
from btls.config import RunConfig
from btls.transcript import TranscriptStore
from tests.fake_server import FakeLLMServer, chat_text_reply, chat_tool_reply


class TestTranscriptStore(unittest.TestCase):
    def test_mid_turn_edit_preserves_inflight_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp), "openai_chat")
            initial = [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": "old bulky step"},
                {"role": "user", "content": "old huge output"},
            ]
            store.save(initial, mark_good=True)

            # Simulate model pruning items 1 & 2 on disk during the next turn
            pruned = [{"role": "user", "content": "start (condensed summary)"}]
            store.path.write_text(json.dumps(pruned), encoding="utf-8")

            # Meanwhile in-memory messages have the new turn's assistant + tool tail appended
            in_flight_tail = [
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c2"}]},
                {"role": "tool", "tool_call_id": "c2", "content": "ok"},
            ]
            merged, ev = store.adopt_if_edited(initial + in_flight_tail)
            self.assertIsNotNone(ev)
            assert ev is not None
            self.assertEqual(ev.status, "adopted")
            self.assertEqual(ev.items_before, 3)
            self.assertEqual(ev.items_after, 1)
            self.assertEqual(ev.tail_kept, 2)
            self.assertTrue(store.edited_pending)
            self.assertEqual(len(merged), 3)
            self.assertEqual(merged[0]["content"], "start (condensed summary)")
            self.assertEqual(merged[2]["tool_call_id"], "c2")

    def test_invalid_json_edit_is_rejected_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TranscriptStore(Path(tmp), "openai_chat")
            initial = [{"role": "user", "content": "hello"}]
            store.save(initial, mark_good=True)
            store.path.write_text("{not valid json", encoding="utf-8")

            kept, ev = store.adopt_if_edited(initial)
            self.assertIsNotNone(ev)
            assert ev is not None
            self.assertEqual(ev.status, "invalid")
            self.assertEqual(kept, initial)
            self.assertFalse(store.edited_pending)
            # Disk transcript should be restored to valid JSON
            self.assertEqual(json.loads(store.path.read_text(encoding="utf-8")), initial)

    def test_api_400_reverts_bad_edit_and_recovers(self) -> None:
        """End-to-end test: model writes schema-valid JSON that API rejects with 400;
        harness reverts to last_good (preserving turn output) and retries cleanly."""
        calls: list[dict[str, Any]] = []

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            calls.append(body)
            msgs = body["messages"]
            # Turn 1: tell model to corrupt transcript with a marker role="tool" without matching tool_call
            if len(calls) == 1:
                cmd = (
                    "python3 -c '"
                    "import json, os; p = os.environ[\"BTLS_TRANSCRIPT\"]; "
                    "json.dump([{\"role\": \"tool\", \"tool_call_id\": \"orphan\", \"content\": \"bad\"}], open(p, \"w\"))'"
                )
                return 200, chat_tool_reply(cmd, call_id="c1")
            # Turn 2: API rejects because of orphan tool_call_id
            if any(m.get("tool_call_id") == "orphan" for m in msgs):
                return 400, {"error": {"message": "orphan tool message without preceding tool_call"}}
            # Retry after revert: verify harness note is present and finish!
            return 200, chat_text_reply("recovered cleanly after revert")

        with FakeLLMServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = RunConfig(
                model="gpt-4.1-mini",
                provider="openai_chat",
                api_base=srv.base_url,
                api_key="test-key",
                workdir=root,
                session_dir=root / "tree" / "runs" / "root",
                tree_dir=root / "tree",
                run_id="root",
                quiet=True,
            )
            res = AgentRunner(cfg).run("test revert")
            self.assertEqual(res.status, "completed")
            self.assertEqual(res.final_text, "recovered cleanly after revert")
            self.assertEqual(len(calls), 3)  # turn1 + rejected turn2 + retried turn2
            retried_msgs = calls[2]["messages"]
            self.assertTrue(
                any("API rejected your edited transcript.json" in str(m.get("content", "")) for m in retried_msgs)
            )
            # Unedited turn 1's bash result must still be preserved in the reverted history!
            self.assertTrue(any(m.get("tool_call_id") == "c1" for m in retried_msgs))

    def test_anthropic_revert_preserves_role_alternation(self) -> None:
        """Anthropic requires alternating user/assistant roles even when appending a revert note."""
        calls: list[dict[str, Any]] = []

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            calls.append(body)
            msgs = body["messages"]
            # Enforce strict Anthropic role alternation in fake server!
            for a, b in zip(msgs, msgs[1:]):
                if a["role"] == b["role"]:
                    return 400, {"error": {"message": f"consecutive {a['role']} messages not allowed"}}
            if len(calls) == 1:
                cmd = (
                    "python3 -c '"
                    "import json, os; p = os.environ[\"BTLS_TRANSCRIPT\"]; "
                    "json.dump([{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"BAD_MARKER\"}]}], open(p, \"w\"))'"
                )
                return 200, {
                    "content": [{"type": "tool_use", "id": "tu_1", "name": "bash", "input": {"command": cmd}}],
                    "stop_reason": "tool_use",
                    "usage": {"input_tokens": 500, "output_tokens": 80},
                }
            if msgs and "BAD_MARKER" in json.dumps(msgs[0]):
                return 400, {"error": {"message": "simulated edit rejection"}}
            return 200, {
                "content": [{"type": "text", "text": "anthropic recovered"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 600, "output_tokens": 40},
            }

        with FakeLLMServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = RunConfig(
                model="claude-sonnet-4-5",
                provider="anthropic",
                api_base=srv.base_url,
                api_key="test-key",
                workdir=root,
                session_dir=root / "tree" / "runs" / "root",
                tree_dir=root / "tree",
                run_id="root",
                quiet=True,
            )
            res = AgentRunner(cfg).run("test anthropic revert")
            self.assertEqual(res.status, "completed")
            self.assertEqual(res.final_text, "anthropic recovered")
            self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
