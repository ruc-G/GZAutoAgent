"""End-to-end tests for self-orchestrated workflows via bash CLI and host guardrails."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from btls.cli import format_trace_tree
from btls.ledger import TreeLedger
from tests.fake_server import FakeLLMServer, chat_text_reply, chat_tool_reply

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")


def _run_btls(args: list[str], *, cwd: Path, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{SRC_DIR}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else SRC_DIR
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-m", "btls", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


class TestSelfOrchestratedWorkflow(unittest.TestCase):
    def test_parallel_fanout_staged_pipeline_and_transcript_pruning(self) -> None:
        """Root agent dynamically decides via bash to:
        1. Spawn two parallel child workers (`shard-a`, `shard-b`) writing to $BTLS_ARTIFACTS
        2. Inspect `btls status --json`
        3. Spawn a staged `verifier` child + prune its own $BTLS_TRANSCRIPT mid-turn
        4. Produce final synthesized output
        """

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            msgs = body["messages"]
            user_prompt = msgs[1]["content"] if len(msgs) > 1 else ""
            tool_turns = sum(1 for m in msgs if m.get("role") == "tool")

            # Child worker: shard-a
            if "SHARD_ALPHA" in user_prompt:
                if tool_turns == 0:
                    return 200, chat_tool_reply("wc -l data_alpha.txt", call_id="a1")
                return 200, chat_text_reply("alpha_lines=3")

            # Child worker: shard-b
            if "SHARD_BETA" in user_prompt:
                if tool_turns == 0:
                    return 200, chat_tool_reply("wc -l data_beta.txt", call_id="b1")
                return 200, chat_text_reply("beta_lines=5")

            # Child worker: verifier stage
            if "VERIFY_STAGE" in user_prompt:
                if tool_turns == 0:
                    return 200, chat_tool_reply('cat "$BTLS_ARTIFACTS/a.txt" "$BTLS_ARTIFACTS/b.txt"', call_id="v1")
                return 200, chat_text_reply("VERIFIED_TOTAL=8")

            # Root orchestrator
            if tool_turns == 0:
                fanout_cmd = (
                    'btls run --name shard-a --out "$BTLS_ARTIFACTS/a.txt" "SHARD_ALPHA count lines" &\n'
                    'btls run --name shard-b --out "$BTLS_ARTIFACTS/b.txt" "SHARD_BETA count lines" &\n'
                    "wait\n"
                    "btls status --json"
                )
                return 200, chat_tool_reply(fanout_cmd, call_id="r1")

            last_tool_out = msgs[-1]["content"]
            if "adopted edited transcript.json" in last_tool_out:
                # Turn 3 (after mid-turn pruning!): only system + user0 + turn2 assistant + turn2 tool = 4!
                self.assertEqual(len(msgs), 4)
                self.assertIn("VERIFIED_TOTAL=8", last_tool_out)
                return 200, chat_text_reply("Workflow complete: VERIFIED_TOTAL=8")

            # Turn 2: verify parent meter already sees children & tree cost!
            self.assertIn("tree $", last_tool_out)
            self.assertIn("2 done", last_tool_out)
            stage2_and_prune = (
                'btls run --name verifier --out "$BTLS_ARTIFACTS/v.txt" "VERIFY_STAGE check shards"\n'
                'cat "$BTLS_ARTIFACTS/v.txt"\n'
                'python3 -c \'import json, os; p=os.environ["BTLS_TRANSCRIPT"]; '
                'd=json.load(open(p)); json.dump([d[0]], open(p, "w"))\''
            )
            return 200, chat_tool_reply(stage2_and_prune, call_id="r2")

        with FakeLLMServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "data_alpha.txt").write_text("1\n2\n3\n", encoding="utf-8")
            (work / "data_beta.txt").write_text("1\n2\n3\n4\n5\n", encoding="utf-8")
            tree_dir = work / "my_tree"

            proc = _run_btls(
                [
                    "run",
                    "--provider",
                    "openai_chat",
                    "--model",
                    "gpt-4.1-mini",
                    "--api-base",
                    srv.base_url,
                    "--api-key",
                    "test-key",
                    "--tree-dir",
                    str(tree_dir),
                    "--tree-max-cost",
                    "5.0",
                    "--json",
                    "Orchestrate alpha + beta count and verify total",
                ],
                cwd=work,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}\nstdout={proc.stdout}")
            result = json.loads(proc.stdout)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["final_text"], "Workflow complete: VERIFIED_TOTAL=8")
            self.assertEqual(result["transcript_edits"], 1)
            self.assertGreater(result["tree_cost_usd"], result["cost_usd"])

            # Verify ledger hierarchy
            ledger = TreeLedger(tree_dir)
            snap = ledger.snapshot()
            runs = snap["runs"]
            self.assertEqual(set(runs.keys()), {"root", "shard-a", "shard-b", "verifier"})
            for child in ("shard-a", "shard-b", "verifier"):
                self.assertEqual(runs[child]["parent_run_id"], "root")
                self.assertEqual(runs[child]["depth"], 1)
                self.assertEqual(runs[child]["status"], "completed")

            # Verify `btls trace` renders cleanly
            trace_text = format_trace_tree(tree_dir, snap)
            self.assertIn("root [completed]", trace_text)
            self.assertIn("shard-a [completed]", trace_text)
            self.assertIn("verifier [completed]", trace_text)

    def test_max_depth_guardrail_blocks_runaway_recursion(self) -> None:
        """With --max-depth 1, depth 0 -> depth 1 succeeds, but depth 1 -> depth 2 fails fast
        with exit code 2 (max_depth_exceeded) before making any API call."""
        api_calls_by_prompt: list[str] = []

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            msgs = body["messages"]
            prompt = msgs[1]["content"]
            api_calls_by_prompt.append(prompt)
            tool_turns = sum(1 for m in msgs if m.get("role") == "tool")

            if prompt == "ROOT_TASK":
                if tool_turns == 0:
                    return 200, chat_tool_reply('btls run --name child "CHILD_TASK"', call_id="r1")
                return 200, chat_text_reply("root done")

            if prompt == "CHILD_TASK":
                if tool_turns == 0:
                    # Child attempts to spawn grandchild (depth 2 > max_depth 1)
                    return 200, chat_tool_reply(
                        'btls run --name grandchild "GRANDCHILD_TASK"; echo RC=$?',
                        call_id="c1",
                    )
                self.assertIn("RC=2", msgs[-1]["content"])
                return 200, chat_text_reply("child observed depth block")

            raise AssertionError(f"Grandchild should never reach API! prompt={prompt}")

        with FakeLLMServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            tree_dir = work / "depth_tree"
            proc = _run_btls(
                [
                    "run",
                    "--provider",
                    "openai_chat",
                    "--model",
                    "gpt-4.1-mini",
                    "--api-base",
                    srv.base_url,
                    "--api-key",
                    "test-key",
                    "--tree-dir",
                    str(tree_dir),
                    "--max-depth",
                    "1",
                    "--json",
                    "ROOT_TASK",
                ],
                cwd=work,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn("GRANDCHILD_TASK", api_calls_by_prompt)
            snap = TreeLedger(tree_dir).snapshot()
            self.assertEqual(snap["runs"]["grandchild"]["status"], "max_depth_exceeded")

    def test_shared_tree_budget_stops_parent_after_expensive_child(self) -> None:
        """If a child burns past the shared --tree-max-cost ceiling, the parent stops on next check."""

        def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            msgs = body["messages"]
            prompt = msgs[1]["content"]
            tool_turns = sum(1 for m in msgs if m.get("role") == "tool")
            if prompt == "EXPENSIVE_CHILD":
                # gpt-6-astra pricing: $10/M in, $50/M out -> 100k in + 20k out = $2.00
                return 200, chat_text_reply("spent $2", prompt_tokens=100_000, cached_tokens=0, completion_tokens=20_000)
            if tool_turns == 0:
                return 200, chat_tool_reply('btls run --name big "EXPENSIVE_CHILD"', call_id="r1")
            return 200, chat_text_reply("should not reach turn 2")

        with FakeLLMServer(handler) as srv, tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            tree_dir = work / "budget_tree"
            proc = _run_btls(
                [
                    "run",
                    "--provider",
                    "openai_chat",
                    "--model",
                    "gpt-6-astra",
                    "--api-base",
                    srv.base_url,
                    "--api-key",
                    "test-key",
                    "--tree-dir",
                    str(tree_dir),
                    "--tree-max-cost",
                    "1.00",
                    "--json",
                    "BUDGET_ROOT",
                ],
                cwd=work,
            )
            self.assertEqual(proc.returncode, 2, msg=proc.stdout + proc.stderr)
            res = json.loads(proc.stdout)
            self.assertEqual(res["status"], "budget_exceeded")
            self.assertGreaterEqual(res["tree_cost_usd"], 1.00)


if __name__ == "__main__":
    unittest.main()
