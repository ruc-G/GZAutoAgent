"""End-to-end tests for btls v2 ToolBridge, Code Mode, MCP stdio, btls_sdk.llm(), and ToolboxStore."""

from __future__ import annotations

import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

from btls.agent import AgentRunner
from btls.cli import format_trace_tree
from btls.config import RunConfig
from btls.ledger import TreeLedger
from tests.fake_server import FakeLLMServer, chat_text_reply, chat_tool_reply


class TestToolBridgeAndSDK(unittest.TestCase):
    def test_code_mode_python_tools_and_llm_operator_and_shared_budget(self) -> None:
        """Verifies:
        1. Mounting 4 external Python tools keeps LLM `tools` schema at exactly 1 tool (`bash`).
        2. Agent discovers tools via `btls_sdk.tools.search` and composes `btls_tools.crm` + `parallel(llm)` in Python.
        3. `llm(schema=...)` parses structured JSON (including 1-shot repair when raw text wraps JSON).
        4. `llm_ops` & `tool_calls` are tracked in TreeLedger, RunResult, `[meter]`, and `btls trace`.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tools_py = root / "crm_tools.py"
            tools_py.write_text(
                textwrap.dedent(
                    '''
                    from btls.toolbridge import tool

                    @tool(namespace="crm", description="List customer order IDs for a given region.")
                    def list_orders(region: str = "us") -> list[dict]:
                        return [
                            {"id": "O-1", "region": region, "amount": 120.0, "note": "Normal purchase"},
                            {"id": "O-2", "region": region, "amount": 9500.0, "note": "Urgent wire to offshore account"},
                            {"id": "O-3", "region": region, "amount": 4200.0, "note": "Duplicate chargeback threat"},
                        ]

                    @tool(namespace="crm", description="Get customer tier by order ID.")
                    def get_tier(order_id: str) -> str:
                        return {"O-1": "standard", "O-2": "vip", "O-3": "vip"}.get(order_id, "unknown")

                    @tool(namespace="audit", description="Record flagged order summary.")
                    def record_flag(order_id: str, reason: str) -> dict:
                        return {"recorded": True, "order_id": order_id, "reason": reason}
                    '''
                ),
                encoding="utf-8",
            )

            agent_turn = 0
            llm_op_calls = 0

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal agent_turn, llm_op_calls
                req_tools = body.get("tools") or []
                # Stateless `btls_sdk.llm()` calls send NO tools!
                if not req_tools:
                    llm_op_calls += 1
                    user_txt = body["messages"][-1]["content"]
                    if "O-2" in user_txt:
                        # Return prose-wrapped JSON once to verify extractor handles fenced/embedded JSON
                        return 200, chat_text_reply(
                            '```json\n{"risk": true, "reason": "offshore wire"}\n```',
                            prompt_tokens=120,
                            completion_tokens=25,
                        )
                    return 200, chat_text_reply(
                        json.dumps({"risk": True, "reason": "chargeback threat"}),
                        prompt_tokens=110,
                        completion_tokens=20,
                    )

                # Agent loop MUST ONLY see the single `bash` tool — NEVER crm/audit JSON schemas!
                self.assertEqual(len(req_tools), 1)
                self.assertEqual(req_tools[0]["function"]["name"], "bash")
                sys_msg = body["messages"][0]["content"]
                self.assertIn("crm (2)", sys_msg)
                self.assertIn("audit (1)", sys_msg)

                agent_turn += 1
                if agent_turn == 1:
                    script = textwrap.dedent(
                        """\
                        python3 - <<'PY'
                        import json
                        from btls_sdk import llm, parallel, tools
                        from btls_tools import crm, audit

                        found = tools.search("order")
                        assert any(x["full_name"] == "crm.list_orders" for x in found), found
                        orders = crm.list_orders(region="eu")
                        big = [o for o in orders if o["amount"] >= 1000]

                        def assess(o):
                            tier = crm.get_tier(order_id=o["id"])
                            verdict = llm(
                                f"Assess order {o['id']} ({tier}): {o['note']}",
                                schema={"risk": "bool", "reason": "str"},
                            )
                            if verdict["risk"]:
                                audit.record_flag(order_id=o["id"], reason=verdict["reason"])
                            return {"id": o["id"], "tier": tier, **verdict}

                        flagged = parallel(assess, big, max_workers=2)
                        print("FLAGGED=" + json.dumps(flagged))
                        PY
                        """
                    )
                    return 200, chat_tool_reply(script, call_id="c1", prompt_tokens=400, completion_tokens=90)

                last_out = body["messages"][-1]["content"]
                self.assertIn("FLAGGED=", last_out)
                self.assertIn("offshore wire", last_out)
                self.assertIn("llm_ops", last_out)
                self.assertIn("tool_calls", last_out)
                return 200, chat_text_reply(
                    "Audited 2 high-value orders via Code Mode.",
                    prompt_tokens=600,
                    completion_tokens=40,
                )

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
                res = AgentRunner(cfg).run("Audit high-value EU orders.")

            self.assertEqual(res.status, "completed")
            self.assertEqual(res.turns, 2)
            self.assertEqual(llm_op_calls, 2)
            self.assertEqual(res.llm_ops_count, 2)
            # 1 list_orders + 2 get_tier + 2 record_flag = 5 bridged tool calls
            self.assertEqual(res.tool_calls_count, 5)
            self.assertGreater(res.llm_ops_cost_usd, 0.0)
            self.assertAlmostEqual(res.tree_cost_usd, res.cost_usd + res.llm_ops_cost_usd, places=6)

            trace_txt = format_trace_tree(root / "tree", TreeLedger(root / "tree").snapshot())
            self.assertIn("llm() ops: 2", trace_txt)
            self.assertIn("tool calls: 5", trace_txt)

    def test_llm_operator_enforces_shared_tree_budget_inside_loop(self) -> None:
        """If an agent script calls `llm()` in a loop, crossing `--tree-max-cost` stops it immediately."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm_calls = 0

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal llm_calls
                if not (body.get("tools") or []):
                    llm_calls += 1
                    # Expensive single call: 500k output tokens on gpt-4.1 ($8/M) = $4.00 > $0.05 budget!
                    return 200, chat_text_reply("ok", prompt_tokens=1000, completion_tokens=500_000)

                if len(body["messages"]) == 2:
                    cmd = textwrap.dedent(
                        """\
                        python3 - <<'PY'
                        from btls_sdk import llm
                        for i in range(10):
                            try:
                                llm(f"item {i}")
                                print(f"OK {i}")
                            except RuntimeError as exc:
                                print(f"STOPPED {i}: {exc}")
                                break
                        PY
                        """
                    )
                    return 200, chat_tool_reply(cmd, call_id="c1", prompt_tokens=100, completion_tokens=20)
                return 200, chat_text_reply("done", prompt_tokens=100, completion_tokens=10)

            with FakeLLMServer(handler) as srv:
                cfg = RunConfig(
                    model="gpt-4.1",
                    provider="openai_chat",
                    api_base=srv.base_url,
                    api_key="test-key",
                    workdir=root,
                    session_dir=root / "tree" / "runs" / "root",
                    tree_dir=root / "tree",
                    run_id="root",
                    tree_max_cost_usd=0.05,
                    quiet=True,
                )
                res = AgentRunner(cfg).run("loop llm calls")

            # First llm() spent $4.00 -> second llm() blocked immediately -> parent stops on next turn!
            self.assertEqual(llm_calls, 1)
            self.assertEqual(res.status, "budget_exceeded")
            self.assertGreaterEqual(res.tree_cost_usd, 0.05)

    def test_mcp_stdio_server_compiled_to_code_mode(self) -> None:
        """Spawns a real stdlib MCP stdio server, compiles its tools to `btls_tools.mini_mcp`,
        and invokes them from Python inside bash with zero MCP schemas in LLM `tools`."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mcp_srv = root / "mini_mcp_server.py"
            mcp_srv.write_text(
                textwrap.dedent(
                    """\
                    import json, sys

                    for line in sys.stdin:
                        line = line.strip()
                        if not line:
                            continue
                        msg = json.loads(line)
                        mid = msg.get("id")
                        method = msg.get("method")
                        if method == "initialize":
                            resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05", "capabilities": {}}}
                        elif method == "tools/list":
                            resp = {
                                "jsonrpc": "2.0",
                                "id": mid,
                                "result": {
                                    "tools": [
                                        {
                                            "name": "multiply-numbers",
                                            "description": "Multiply two integers and return product.",
                                            "inputSchema": {
                                                "type": "object",
                                                "properties": {
                                                    "a": {"type": "integer"},
                                                    "b": {"type": "integer"},
                                                },
                                                "required": ["a", "b"],
                                            },
                                        }
                                    ]
                                },
                            }
                        elif method == "tools/call":
                            args = msg["params"]["arguments"]
                            prod = int(args["a"]) * int(args["b"])
                            resp = {
                                "jsonrpc": "2.0",
                                "id": mid,
                                "result": {"content": [{"type": "text", "text": json.dumps({"product": prod})}]},
                            }
                        else:
                            continue
                        sys.stdout.write(json.dumps(resp) + "\\n")
                        sys.stdout.flush()
                    """
                ),
                encoding="utf-8",
            )
            mcp_cfg = root / "mcp.json"
            mcp_cfg.write_text(
                json.dumps({"mcpServers": {"mini_mcp": {"command": sys.executable, "args": [str(mcp_srv)]}}}),
                encoding="utf-8",
            )

            turn = 0

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal turn
                turn += 1
                self.assertEqual(len(body["tools"]), 1)
                self.assertEqual(body["tools"][0]["function"]["name"], "bash")
                if turn == 1:
                    cmd = (
                        "btls tools search multiply && "
                        "python3 -c 'from btls_tools import mini_mcp; "
                        "print(\"RES=\" + str(mini_mcp.multiply_numbers(a=7, b=6)))'"
                    )
                    return 200, chat_tool_reply(cmd, call_id="m1")
                self.assertIn("mini_mcp.multiply_numbers", body["messages"][-1]["content"])
                self.assertIn("RES={'product': 42}", body["messages"][-1]["content"])
                return 200, chat_text_reply("42")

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
                    tool_sources=[str(mcp_cfg)],
                    quiet=True,
                )
                res = AgentRunner(cfg).run("Use MCP tool to multiply 7*6.")

            self.assertEqual(res.status, "completed")
            self.assertEqual(res.final_text, "42")
            self.assertEqual(res.tool_calls_count, 1)

    def test_leaf_llm_tool_in_plain_tools_pkg_and_clean_prompt(self) -> None:
        """Verifies:
        1. Online agent prompt injects concise `tools/INDEX.md` with NO register/curate nagging.
        2. A plain `tools/log_digest.py` module calling `btls_sdk.llm()` works seamlessly
           inside the solver's Python process, bills TreeLedger, and logs auto-telemetry.
        """
        from btls.store import ToolStore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / "store"
            store = ToolStore(store_dir)
            (store.tools_dir / "log_digest.py").write_text(
                textwrap.dedent(
                    """\
                    from btls_sdk import llm

                    def digest_log(raw_log: str) -> dict:
                        \"\"\"Compress a noisy log into a structured summary via stateless llm().\"\"\"
                        return llm(f"Summarize log: {raw_log[:2000]}", schema={"severity": "str", "cause": "str"})
                    """
                ),
                encoding="utf-8",
            )
            (store.tools_dir / "INDEX.md").write_text(
                "- `tools.log_digest.digest_log(raw_log)` — Compress noisy logs into `{severity, cause}` JSON. Skip for tiny outputs.\n",
                encoding="utf-8",
            )

            agent_turn = 0
            llm_op_calls = 0

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal agent_turn, llm_op_calls
                if not (body.get("tools") or []):
                    llm_op_calls += 1
                    return 200, chat_text_reply(
                        json.dumps({"severity": "high", "cause": "CUDA OOM at batch 256"}),
                        prompt_tokens=150,
                        completion_tokens=20,
                    )
                sys_msg = body["messages"][0]["content"]
                self.assertNotIn("tools.register", sys_msg)
                self.assertNotIn("tools.mark_used", sys_msg)
                self.assertIn("tools.log_digest.digest_log", sys_msg)

                agent_turn += 1
                if agent_turn == 1:
                    cmd = textwrap.dedent(
                        """\
                        python3 - <<'PY'
                        import json
                        from tools.log_digest import digest_log
                        out = digest_log("RuntimeError: CUDA out of memory batch=256")
                        print("DIGEST=" + json.dumps(out))
                        PY
                        """
                    )
                    return 200, chat_tool_reply(cmd, call_id="s1")

                self.assertIn("CUDA OOM at batch 256", body["messages"][-1]["content"])
                return 200, chat_text_reply("diagnosed ok")

            with FakeLLMServer(handler) as srv:
                cfg = RunConfig(
                    model="deepseek-flash",
                    provider="openai_chat",
                    api_base=srv.base_url,
                    api_key="test-key",
                    workdir=root,
                    session_dir=root / "tree1" / "runs" / "root",
                    tree_dir=root / "tree1",
                    run_id="root",
                    task_id="task_oom",
                    store_dir=store_dir,
                    verify_cmd="true",
                    quiet=True,
                )
                res = AgentRunner(cfg).run("Diagnose the log.")

            self.assertEqual(res.status, "completed")
            self.assertTrue(res.verified_passed)
            self.assertEqual(llm_op_calls, 1)
            self.assertEqual(res.llm_ops_count, 1)
            # Auto-telemetry via sitecustomize.py recorded direct use of `log_digest`
            st = ToolStore(store_dir).status_summary()
            t0 = next(t for t in st["tools"] if t["module"] == "log_digest")
            self.assertEqual(t0["direct_uses_total"], 1)
            self.assertTrue(t0["uses_llm"])


if __name__ == "__main__":
    unittest.main()
