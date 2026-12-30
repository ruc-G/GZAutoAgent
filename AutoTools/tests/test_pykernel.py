"""Tests for the persistent stateful Python kernel (`btls py`)."""

from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

from btls.agent import AgentRunner
from btls.config import RunConfig
from tests.fake_server import FakeLLMServer, chat_text_reply, chat_tool_reply


class TestPersistentPyKernel(unittest.TestCase):
    def test_variables_persist_across_turns_with_tools_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_py = root / "data_tools.py"
            tools_py.write_text(
                textwrap.dedent(
                    """\
                    from btls.toolbridge import tool

                    @tool(namespace="store", description="Fetch 100 synthetic rows.")
                    def fetch_rows() -> list[dict]:
                        return [{"id": i, "val": i * 3} for i in range(1, 101)]
                    """
                ),
                encoding="utf-8",
            )

            turn = 0
            py_sock_seen: list[str] = []

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal turn
                turn += 1
                if turn == 1:
                    # Turn 1: Fetch rows into RAM in persistent kernel without dumping 100 rows to stdout!
                    cmd = (
                        'echo "SOCK=$BTLS_PY_SOCK" && '
                        'btls py -c "rows = store.fetch_rows(); print(len(rows))"'
                    )
                    return 200, chat_tool_reply(cmd, call_id="p1")
                if turn == 2:
                    last = body["messages"][-1]["content"]
                    self.assertIn("100", last)
                    for line in last.splitlines():
                        if line.startswith("SOCK="):
                            py_sock_seen.append(line.split("=", 1)[1].strip())
                    # Turn 2: `rows` is STILL in RAM! Compute sum & inspect `--vars`
                    cmd = (
                        'btls py -c "total = sum(r[\'val\'] for r in rows); print(\'TOTAL=\', total)" && '
                        "btls py --vars --json"
                    )
                    return 200, chat_tool_reply(cmd, call_id="p2")
                if turn == 3:
                    last = body["messages"][-1]["content"]
                    self.assertIn("TOTAL= 15150", last)
                    self.assertIn('"rows": "list(len=100)"', last)
                    self.assertIn('"total": "int: 15150"', last)
                    # Turn 3: `--reset` clears RAM variables
                    cmd = "btls py --reset && btls py --vars --json"
                    return 200, chat_tool_reply(cmd, call_id="p3")
                last = body["messages"][-1]["content"]
                self.assertIn("{}", last)
                return 200, chat_text_reply("Kernel verified: total=15150")

            with FakeLLMServer(handler) as srv:
                cfg = RunConfig(
                    model="deepseek-flash",
                    provider="openai_chat",
                    api_base=srv.base_url,
                    api_key="test-key",
                    workdir=root,
                    session_dir=root / "tree" / "runs" / "root",
                    tree_dir=root / "tree",
                    run_id="root",
                    tool_sources=[str(tools_py)],
                    quiet=True,
                )
                res = AgentRunner(cfg).run("Use btls py across turns.")

            self.assertEqual(res.status, "completed")
            self.assertEqual(res.turns, 4)
            self.assertEqual(res.tool_calls_count, 1)
            # Kernel socket MUST be cleaned up automatically after run exits
            self.assertEqual(len(py_sock_seen), 1)
            self.assertFalse(Path(py_sock_seen[0]).exists())


if __name__ == "__main__":
    unittest.main()
