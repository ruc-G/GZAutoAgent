"""End-to-end tests for btls v0.4 ToolStore, Auto-Telemetry, Commit Gate, Offline Maintainer, and BatchRunner."""

from __future__ import annotations

import json
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

from btls.agent import AgentRunner
from btls.batch import BatchConfig, BatchRunner, BatchTask, load_tasks_jsonl
from btls.checkpoint import WorkspaceCheckpointer
from btls.config import RunConfig
from btls.store import ToolStore, maintain_tools, maybe_auto_maintain
from btls.tools_pkg import analyze_tools_package, ensure_tools_package_skeleton, validate_tools_commit
from btls.traces import TraceArchive
from tests.fake_server import FakeLLMServer, chat_text_reply, chat_tool_reply


class TestStoreAndBatch(unittest.TestCase):
    def test_workspace_checkpoint_save_diff_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            (ws / "main.py").write_text("print('v1')\n", encoding="utf-8")
            (ws / "sub").mkdir()
            (ws / "sub" / "cfg.json").write_text('{"lr": 0.01}\n', encoding="utf-8")
            big = ws / "big.bin"
            big.write_bytes(b"x" * 2048)

            cp = WorkspaceCheckpointer(ws, root / "tree" / "checkpoints", max_file_bytes=1024)
            snap = cp.save(label="baseline")
            self.assertEqual(snap["file_count"], 2)
            self.assertEqual(snap["skipped_count"], 1)

            (ws / "main.py").write_text("print('broken v2')\n", encoding="utf-8")
            (ws / "sub" / "cfg.json").unlink()
            (ws / "stray.py").write_text("junk\n", encoding="utf-8")

            diff = cp.diff("baseline")
            self.assertEqual(diff["added"], ["stray.py"])
            self.assertEqual(diff["modified"], ["main.py"])
            self.assertEqual(diff["deleted"], ["sub/cfg.json"])

            rest = cp.restore("baseline")
            self.assertEqual(rest["restored_count"], 2)
            self.assertEqual(rest["removed_count"], 1)
            self.assertEqual((ws / "main.py").read_text(encoding="utf-8"), "print('v1')\n")
            self.assertEqual((ws / "sub" / "cfg.json").read_text(encoding="utf-8"), '{"lr": 0.01}\n')
            self.assertFalse((ws / "stray.py").exists())
            self.assertTrue(big.is_file())

    def test_sitecustomize_auto_telemetry_direct_vs_nested_and_used_by(self) -> None:
        """Verifies zero-overhead auto-telemetry distinguishes direct calls to composite C
        vs nested calls C -> A & B, and builds `used_by: ['combo']` dependency protection."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / "store"
            ws = root / "ws"
            ws.mkdir()

            store = ToolStore(store_dir)
            # Primitive A
            (store.tools_dir / "clean_vals.py").write_text(
                "def clean_vals(xs):\n    return [float(x) for x in xs if x is not None]\n",
                encoding="utf-8",
            )
            # Primitive B
            (store.tools_dir / "summarize_vals.py").write_text(
                "def summarize_vals(xs):\n    return {'n': len(xs), 'mean': sum(xs)/len(xs)}\n",
                encoding="utf-8",
            )
            # Composite C freely importing A and B with branching
            (store.tools_dir / "combo_stats.py").write_text(
                textwrap.dedent(
                    """\
                    from tools.clean_vals import clean_vals
                    from tools.summarize_vals import summarize_vals

                    def run_combo(raw_xs, fallback_mean=0.0):
                        cleaned = clean_vals(raw_xs)
                        if not cleaned:
                            return {"n": 0, "mean": fallback_mean}
                        return summarize_vals(cleaned)
                    """
                ),
                encoding="utf-8",
            )
            (store.tools_dir / "INDEX.md").write_text(
                "- `tools.clean_vals.clean_vals(xs)` — Drop Nones & cast to float.\n"
                "- `tools.summarize_vals.summarize_vals(xs)` — Compute n and mean.\n"
                "- `tools.combo_stats.run_combo(raw_xs)` — Clean + summarize in one call.\n",
                encoding="utf-8",
            )

            turn = 0

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal turn
                turn += 1
                self.assertIn("tools.combo_stats.run_combo", body["messages"][0]["content"])
                if turn == 1:
                    cmd = textwrap.dedent(
                        """\
                        python3 - <<'PY'
                        import json
                        from tools.combo_stats import run_combo
                        out = run_combo([1, None, 3, 5])
                        print("COMBO=" + json.dumps(out))
                        PY
                        """
                    )
                    return 200, chat_tool_reply(cmd, call_id="c1")
                self.assertIn('"mean": 3.0', body["messages"][-1]["content"])
                return 200, chat_text_reply("combo ok")

            with FakeLLMServer(handler) as srv:
                cfg = RunConfig(
                    model="deepseek-flash",
                    provider="openai_chat",
                    api_base=srv.base_url,
                    api_key="test-key",
                    workdir=ws,
                    session_dir=root / "t1" / "runs" / "root",
                    tree_dir=root / "t1",
                    run_id="root",
                    task_id="task_combo",
                    store_dir=store_dir,
                    verify_cmd="true",
                    quiet=True,
                )
                res = AgentRunner(cfg).run("Run combo stats.")
            self.assertEqual(res.status, "completed")

            _, telem_md, telem_json = store.build_maintainer_brief()
            by_mod = {t["module"]: t for t in telem_json["tools"]}
            # Direct call recorded on combo_stats; nested calls recorded on clean_vals & summarize_vals!
            self.assertEqual(by_mod["combo_stats"]["direct_uses_total"], 1)
            self.assertEqual(by_mod["combo_stats"]["nested_uses_total"], 0)
            self.assertEqual(by_mod["clean_vals"]["direct_uses_total"], 0)
            self.assertEqual(by_mod["clean_vals"]["nested_uses_total"], 1)
            self.assertEqual(by_mod["summarize_vals"]["direct_uses_total"], 0)
            self.assertEqual(by_mod["summarize_vals"]["nested_uses_total"], 1)
            # Static `used_by` dependency protection prevents Librarian from deleting A or B!
            self.assertEqual(by_mod["clean_vals"]["used_by"], ["combo_stats"])
            self.assertEqual(by_mod["summarize_vals"]["used_by"], ["combo_stats"])
            self.assertTrue(by_mod["clean_vals"]["protected_dependency"])
            self.assertEqual(by_mod["combo_stats"]["composition_depth"], 1)
            self.assertIn("combo_stats", telem_md)

    def test_commit_gate_guardrails_used_by_llm_nesting_depth_and_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = root / "before" / "tools"
            staged = root / "staged" / "tools"
            snaps = root / "snapshots"
            ensure_tools_package_skeleton(before)
            ensure_tools_package_skeleton(staged)
            (snaps / "task_1").mkdir(parents=True)
            (snaps / "task_2").mkdir(parents=True)

            # 1. Broken import (`used_by` violation: composite imports deleted module `dep_a`)
            (staged / "comp.py").write_text("from tools.dep_a import f\ndef run(): return f()\n", encoding="utf-8")
            (staged / "INDEX.md").write_text("- `tools.comp`\n", encoding="utf-8")
            (staged / "tests" / "test_comp.py").write_text("# uses task_1 and task_2\n", encoding="utf-8")
            g1 = validate_tools_commit(before_tools_dir=before, staged_tools_dir=staged, snapshots_dir=snaps)
            self.assertFalse(g1.ok)
            self.assertTrue(any("missing module 'tools.dep_a'" in e for e in g1.errors), g1.errors)

            # 2. LLM-in-LLM nesting MUST be blocked!
            (staged / "dep_a.py").write_text(
                "from btls_sdk import llm\ndef f(x): return llm(x)\n", encoding="utf-8"
            )
            (staged / "comp.py").write_text(
                "from btls_sdk import llm\nfrom tools.dep_a import f\ndef run(x): return llm(f(x))\n",
                encoding="utf-8",
            )
            g2 = validate_tools_commit(before_tools_dir=before, staged_tools_dir=staged, snapshots_dir=snaps)
            self.assertFalse(g2.ok)
            self.assertTrue(any("LLM-in-LLM nesting forbidden" in e for e in g2.errors), g2.errors)

            # 3. Deterministic glue above a leaf `llm()` tool IS allowed by AST check!
            (staged / "comp.py").write_text(
                "from tools.dep_a import f\ndef run(x): return {'out': f(x)}\n", encoding="utf-8"
            )
            an3 = analyze_tools_package(staged)
            self.assertEqual(an3.llm_nesting_violations, [])
            self.assertTrue(an3.modules["dep_a"].uses_llm)
            self.assertFalse(an3.modules["comp"].uses_llm)

            # 4. Depth > 3 violation (d4 -> d3 -> d2 -> d1 -> d0 = depth 4)
            deep = root / "deep" / "tools"
            ensure_tools_package_skeleton(deep)
            (deep / "d0.py").write_text("def fn(): return 1\n", encoding="utf-8")
            for i in range(1, 5):
                (deep / f"d{i}.py").write_text(
                    f"from tools.d{i-1} import fn as prev\ndef fn(): return prev() + 1\n", encoding="utf-8"
                )
            an_deep = analyze_tools_package(deep, max_depth=3)
            self.assertTrue(any("composition depth 4 > 3" in e for e in an_deep.depth_violations), an_deep.depth_violations)

            # 5. Per-batch change limit (> max_changes_per_batch=2) & real-snapshot replay check
            many = root / "many" / "tools"
            ensure_tools_package_skeleton(many)
            for i in range(3):
                (many / f"m{i}.py").write_text("def run(): return 1\n", encoding="utf-8")
            (many / "INDEX.md").write_text("- m0\n- m1\n- m2\n", encoding="utf-8")
            (many / "tests" / "test_fake.py").write_text("assert 1 == 1\n", encoding="utf-8")
            g5 = validate_tools_commit(
                before_tools_dir=before,
                staged_tools_dir=many,
                snapshots_dir=snaps,
                max_changes_per_batch=2,
            )
            self.assertFalse(g5.ok)
            self.assertTrue(any("exceeds per-batch limit 2" in e for e in g5.errors), g5.errors)
            self.assertTrue(any("real historical task snapshots" in e for e in g5.errors), g5.errors)

    def test_full_store_batch_librarian_repair_and_next_batch_reuse(self) -> None:
        """Full end-to-end Store maintenance cycle:
        1. Batch 1 solves 2 tasks (saving real CSV workspace snapshots & pitfalls).
        2. Offline Librarian Agent wakes up -> initial commit lacks replay test -> Commit Gate
           rejects -> automatic 1-shot repair adds real-snapshot replay test -> Gate passes & commits!
        3. Batch 2 solves task_3: prompt automatically includes `tools/INDEX.md`, solver imports &
           uses the Librarian's tool, and telemetry records real direct usage!
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / "store"

            # Run 2 tasks in Batch 1 with real CSV data
            for tid, rows in [("task_alpha", "id,val\n1,10\n2,\n"), ("task_beta", "id,val\n1,5\n2,15\n3,\n")]:
                ws = root / f"ws_{tid}"
                (ws / "data").mkdir(parents=True)
                (ws / "data" / "train.csv").write_text(rows, encoding="utf-8")
                t = 0

                def _make_handler(_tid: str):
                    nonlocal t
                    t = 0

                    def h(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                        nonlocal t
                        t += 1
                        if t == 1:
                            # Hit an intentional error on task_alpha so pitfalls appear in Batch Digest!
                            if _tid == "task_alpha":
                                return 200, chat_tool_reply("python3 -c \"raise ValueError('bad_csv_na')\"", call_id="e1")
                            return 200, chat_tool_reply("echo 'ok' > done.txt", call_id="b1")
                        if t == 2 and _tid == "task_alpha":
                            return 200, chat_tool_reply("echo 'ok' > done.txt", call_id="a2")
                        return 200, chat_text_reply(f"solved {_tid}")

                    return h

                with FakeLLMServer(_make_handler(tid)) as srv:
                    r = AgentRunner(
                        RunConfig(
                            model="deepseek-flash",
                            provider="openai_chat",
                            api_base=srv.base_url,
                            api_key="test-key",
                            workdir=ws,
                            session_dir=root / f"tr_{tid}" / "runs" / "root",
                            tree_dir=root / f"tr_{tid}",
                            run_id="root",
                            task_id=tid,
                            store_dir=store_dir,
                            verify_cmd="test -f done.txt",
                            quiet=True,
                        )
                    ).run(f"Inspect data/train.csv for {tid}.")
                self.assertEqual(r.status, "completed")
                self.assertTrue(r.verified_passed)

            # Verify snapshots are preserved & pitfalls captured
            self.assertTrue((store_dir / "snapshots" / "task_alpha" / "data" / "train.csv").is_file())
            self.assertTrue((store_dir / "snapshots" / "task_beta" / "data" / "train.csv").is_file())

            # Wake offline Librarian Maintainer Agent:
            # First run forgets replay test -> Commit Gate rejects -> 1-shot repair fixes it!
            lib_calls = 0

            def lib_handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal lib_calls
                lib_calls += 1
                msgs = body["messages"]
                user_first = msgs[1]["content"]
                if "Commit Gate REJECTED" in user_first:
                    if len(msgs) == 2:
                        # Repair pass: add real-snapshot replay test against task_alpha & task_beta!
                        cmd = textwrap.dedent(
                            """\
                            cat > tools/tests/test_csv_probe.py <<'PY'
                            import os
                            from pathlib import Path
                            from tools.csv_probe import probe_csv

                            snaps = Path(os.environ["BTLS_SNAPSHOTS_DIR"])
                            r1 = probe_csv(snaps / "task_alpha" / "data" / "train.csv")
                            r2 = probe_csv(snaps / "task_beta" / "data" / "train.csv")
                            assert r1["rows"] == 2 and r1["empty_cells"] == 1, r1
                            assert r2["rows"] == 3 and r2["empty_cells"] == 1, r2
                            print("REPLAY_OK", r1, r2)
                            PY
                            PYTHONPATH=. python3 tools/tests/test_csv_probe.py
                            """
                        )
                        return 200, chat_tool_reply(cmd, call_id="rep1")
                    self.assertIn("REPLAY_OK", msgs[-1]["content"])
                    return 200, chat_text_reply("Added real-snapshot replay test for csv_probe.")

                # Initial pass: inspect digest, create csv_probe + INDEX.md, intentionally omit tests!
                if len(msgs) == 2:
                    cmd = textwrap.dedent(
                        """\
                        grep -q "task_alpha" BATCH_DIGEST.md && grep -q "bad_csv_na" BATCH_DIGEST.md
                        cat > tools/csv_probe.py <<'PY'
                        import csv
                        from pathlib import Path

                        def probe_csv(path) -> dict:
                            \"\"\"Count rows, columns, and empty cells in any CSV file.\"\"\"
                            with open(Path(path), newline="", encoding="utf-8") as fh:
                                reader = csv.DictReader(fh)
                                cols = list(reader.fieldnames or [])
                                rows = 0
                                empty = 0
                                for row in reader:
                                    rows += 1
                                    empty += sum(1 for v in row.values() if v is None or str(v).strip() == "")
                            return {"rows": rows, "cols": cols, "empty_cells": empty}
                        PY
                        cat > tools/INDEX.md <<'MD'
                        # Tools Index
                        - `tools.csv_probe.probe_csv(path)` — Returns `{rows, cols, empty_cells}` for any CSV. Skip for non-CSV binary files.
                        MD
                        """
                    )
                    return 200, chat_tool_reply(cmd, call_id="lib1")
                return 200, chat_text_reply("Created csv_probe.")

            with FakeLLMServer(lib_handler) as srv:
                mres = maintain_tools(
                    store_dir,
                    model="deepseek-flash",
                    provider="openai_chat",
                    api_base=srv.base_url,
                    api_key="test-key",
                    quiet=True,
                )

            self.assertTrue(mres.committed, mres.to_dict())
            self.assertTrue(mres.repair_attempted)
            self.assertEqual(mres.gate.added, ["csv_probe"])
            self.assertEqual(mres.gate.tests_passed, 1)
            self.assertTrue((store_dir / "tools" / "csv_probe.py").is_file())

            # Batch 2 (task_gamma): solver automatically sees INDEX.md and uses `tools.csv_probe`!
            ws3 = root / "ws_gamma"
            (ws3 / "data").mkdir(parents=True)
            (ws3 / "data" / "train.csv").write_text("id,val\n1,7\n2,8\n3,\n4,\n", encoding="utf-8")
            t3 = 0

            def h3(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal t3
                t3 += 1
                sys_msg = body["messages"][0]["content"]
                self.assertIn("tools.csv_probe.probe_csv", sys_msg)
                self.assertIn("Past trajectory archive (2 traces)", sys_msg)
                if t3 == 1:
                    cmd = textwrap.dedent(
                        """\
                        python3 - <<'PY'
                        import json
                        from tools.csv_probe import probe_csv
                        from btls_sdk import traces
                        info = probe_csv("data/train.csv")
                        pfs = traces.pitfalls("bad_csv_na")
                        assert len(pfs) == 1, pfs
                        print("GAMMA=" + json.dumps(info))
                        PY
                        """
                    )
                    return 200, chat_tool_reply(cmd, call_id="g1")
                self.assertIn('"empty_cells": 2', body["messages"][-1]["content"])
                return 200, chat_text_reply("solved gamma with store tool!")

            with FakeLLMServer(h3) as srv3:
                r3 = AgentRunner(
                    RunConfig(
                        model="deepseek-flash",
                        provider="openai_chat",
                        api_base=srv3.base_url,
                        api_key="test-key",
                        workdir=ws3,
                        session_dir=root / "tr_gamma" / "runs" / "root",
                        tree_dir=root / "tr_gamma",
                        run_id="root",
                        task_id="task_gamma",
                        store_dir=store_dir,
                        verify_cmd="true",
                        quiet=True,
                    )
                ).run("Inspect data/train.csv for gamma.")
            self.assertEqual(r3.status, "completed")

            st = ToolStore(store_dir).status_summary()
            self.assertEqual(st["batches_completed"], 1)
            self.assertEqual(st["active_tools"], 1)
            self.assertEqual(st["tools"][0]["module"], "csv_probe")
            self.assertEqual(st["tools"][0]["direct_uses_total"], 1)
            self.assertEqual(TraceArchive(store_dir).stats()["total_traces"], 3)

    def test_batch_runner_parallel_batches_resume_bounded_snapshots_and_leakfree_ood(self) -> None:
        """Tests core `BatchRunner` in `src/btls/batch.py`:
        - JSONL ingestion with `{ws_q}` & `{hidden_dir_q}` `setup_cmd`/`verify_cmd`
        - Parallel batch execution (`concurrency=2`) + automatic offline Librarian maintenance
        - Strictly leak-free held-out OOD `eval_curve.jsonl` (never enters snapshots/state/traces)
        - Bounded `snapshots/` pruning (`max_snapshots=3`)
        - Resumability (`resume=True` skips completed tasks and extends the store cleanly)
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / "store"
            tasks_jsonl = root / "tasks.jsonl"
            ood_jsonl = root / "heldout.jsonl"

            def _make_row(tid: str, nums: list[int], expected: int) -> dict[str, Any]:
                data_csv = "v\\n" + "\\n".join(str(x) for x in nums) + "\\n"
                return {
                    "task_id": tid,
                    "family": "sum_csv",
                    "tier": 1,
                    "prompt": f"Sum values in data/nums.csv for {tid} and write integer to ans.txt.",
                    "setup_cmd": (
                        f"mkdir -p {{ws_q}}/data && printf '{data_csv}' > {{ws_q}}/data/nums.csv && "
                        f"echo '{expected}' > {{hidden_dir_q}}/expected.txt"
                    ),
                    "verify_cmd": (
                        "python3 -c \"import json, pathlib; "
                        "got=pathlib.Path('{ws}/ans.txt').read_text().strip() if pathlib.Path('{ws}/ans.txt').is_file() else ''; "
                        "exp=pathlib.Path('{hidden_dir}/expected.txt').read_text().strip(); "
                        "ok=(got==exp); print(json.dumps({'passed': ok, 'score': 1.0 if ok else 0.0}))\""
                    ),
                }

            all_train_rows = [
                _make_row("trn_01", [1, 2, 3], 6),
                _make_row("trn_02", [4, 5, 6], 15),
                _make_row("trn_03", [10, 20], 30),
                _make_row("trn_04", [7, 8, 9], 24),
            ]
            ood_rows = [
                _make_row("ood_01", [100, 200], 300),
                _make_row("ood_02", [11, 22, 33], 66),
            ]
            tasks_jsonl.write_text("\n".join(json.dumps(r) for r in all_train_rows) + "\n", encoding="utf-8")
            ood_jsonl.write_text("\n".join(json.dumps(r) for r in ood_rows) + "\n", encoding="utf-8")

            train_tasks = load_tasks_jsonl(tasks_jsonl)
            ood_tasks = load_tasks_jsonl(ood_jsonl)
            self.assertEqual(len(train_tasks), 4)
            self.assertEqual(len(ood_tasks), 2)

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                msgs = body["messages"]
                sys_msg = msgs[0]["content"]
                # Librarian Agent path
                if "You are the Tool Library Maintainer" in sys_msg:
                    if len(msgs) == 2:
                        # Create `tools/csv_sum.py` on batch 1, noop on later batches
                        cmd = textwrap.dedent(
                            """\
                            if [ ! -f tools/csv_sum.py ]; then
                              cat > tools/csv_sum.py <<'PY'
                            from pathlib import Path
                            def sum_nums_csv(path) -> int:
                                lines = [s.strip() for s in Path(path).read_text(encoding='utf-8').splitlines()[1:] if s.strip()]
                                return sum(int(x) for x in lines)
                            PY
                              cat > tools/INDEX.md <<'MD'
                            # Tools Index
                            - `tools.csv_sum.sum_nums_csv(path)` — Sum integer column in a single-column CSV. Skip for multi-column tables.
                            MD
                              cat > tools/tests/test_csv_sum.py <<'PY'
                            import os
                            from pathlib import Path
                            from tools.csv_sum import sum_nums_csv
                            snaps = sorted(p for p in Path(os.environ["BTLS_SNAPSHOTS_DIR"]).iterdir() if p.is_dir())
                            assert len(snaps) >= 2, snaps
                            for sp in snaps[:2]:
                                val = sum_nums_csv(sp / "data" / "nums.csv")
                                assert isinstance(val, int) and val > 0
                            PY
                              PYTHONPATH=. python3 tools/tests/test_csv_sum.py
                            else
                              PYTHONPATH=. python3 tools/tests/test_csv_sum.py
                            fi
                            """
                        )
                        return 200, chat_tool_reply(cmd, call_id="lib_c1")
                    return 200, chat_text_reply("Maintained tools/csv_sum.py.")

                # Online Solver Agent path: if `tools.csv_sum` is in INDEX.md, import & use it!
                if len(msgs) == 2:
                    if "tools.csv_sum.sum_nums_csv" in sys_msg:
                        cmd = (
                            "python3 -c \"from tools.csv_sum import sum_nums_csv; "
                            "open('ans.txt','w').write(str(sum_nums_csv('data/nums.csv')))\""
                        )
                    else:
                        cmd = (
                            "python3 -c \"xs=[int(s) for s in open('data/nums.csv').read().splitlines()[1:] if s.strip()]; "
                            "open('ans.txt','w').write(str(sum(xs)))\""
                        )
                    return 200, chat_tool_reply(cmd, call_id="sol_c1")
                return 200, chat_text_reply("done")

            with FakeLLMServer(handler) as srv:
                cfg = BatchConfig(
                    store_dir=store_dir,
                    model="deepseek-flash",
                    provider="openai_chat",
                    api_base=srv.base_url,
                    api_key="test-key",
                    batch_size=2,
                    concurrency=2,
                    eval_every=1,
                    max_snapshots=3,
                    stream=False,
                    quiet=True,
                )
                summary = BatchRunner(cfg).run(train_tasks, heldout_tasks=ood_tasks)

                self.assertEqual(summary.batches_executed, 2)
                self.assertEqual(summary.tasks_executed, 4)
                self.assertEqual(summary.tasks_skipped, 0)
                self.assertEqual(summary.passed, 4)
                self.assertEqual(summary.active_tools, 1)

                # OOD eval curve should have Batch 0 (0 tools, 0% adoption), Batch 1 (1 tool, 100% adoption), Batch 2!
                self.assertEqual([pt["batch"] for pt in summary.eval_curve], [0, 1, 2])
                self.assertEqual(summary.eval_curve[0]["active_tools"], 0)
                self.assertEqual(summary.eval_curve[0]["tool_adoption_rate"], 0.0)
                self.assertEqual(summary.eval_curve[1]["active_tools"], 1)
                self.assertEqual(summary.eval_curve[1]["tool_adoption_rate"], 1.0)
                self.assertEqual(summary.eval_curve[1]["pass_rate"], 1.0)

                # Strict zero-leakage check: held-out tasks MUST NOT exist in state.json, snapshots/, or traces!
                st = ToolStore(store_dir).snapshot_state()
                self.assertNotIn("ood_01", st["tasks"])
                self.assertNotIn("ood_02", st["tasks"])
                snap_names = sorted(d.name for d in (store_dir / "snapshots").iterdir() if d.is_dir())
                self.assertNotIn("ood_01", snap_names)
                self.assertNotIn("ood_02", snap_names)
                # Bounded snapshot pruning: 4 training tasks with max_snapshots=3 -> <= 3 snapshots kept!
                self.assertLessEqual(len(snap_names), 3, snap_names)
                trace_tids = {t["task_id"] for t in TraceArchive(store_dir).list_traces(limit=50)}
                self.assertNotIn("ood_01", trace_tids)
                self.assertNotIn("ood_02", trace_tids)

                # Resume test: add 2 more tasks and re-run with resume=True -> skips first 4!
                extra_tasks = [
                    *train_tasks,
                    BatchTask.from_dict(_make_row("trn_05", [2, 8], 10)),
                    BatchTask.from_dict(_make_row("trn_06", [9, 1], 10)),
                ]
                summary2 = BatchRunner(cfg).run(extra_tasks, heldout_tasks=ood_tasks)
                self.assertEqual(summary2.tasks_skipped, 4)
                self.assertEqual(summary2.tasks_executed, 2)
                self.assertEqual(summary2.batches_executed, 1)
                self.assertEqual([pt["batch"] for pt in summary2.eval_curve], [0, 1, 2, 3])

    def test_auto_maintain_every_and_leaf_llm_commit_gate(self) -> None:
        """Verifies `--auto-maintain-every 2` on `AgentRunner` AND commit-gate temporary bridge for leaf `llm()` tools."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / "store"

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                msgs = body["messages"]
                sys_msg = msgs[0]["content"]
                # Stateless `btls_sdk.llm()` call from inside leaf tool replay test!
                if "You are the Tool Library Maintainer" not in sys_msg and "bash" not in json.dumps(body.get("tools") or []):
                    return 200, chat_text_reply("LLM_LEAF_SUMMARY_OK")

                if "You are the Tool Library Maintainer" in sys_msg:
                    if len(msgs) == 2:
                        cmd = textwrap.dedent(
                            """\
                            cat > tools/peek_llm.py <<'PY'
                            from pathlib import Path
                            from btls_sdk import llm
                            def summarize_file(path) -> str:
                                txt = Path(path).read_text(encoding='utf-8')[:200]
                                return llm(f"Summarize: {txt}")
                            PY
                            cat > tools/INDEX.md <<'MD'
                            # Tools Index
                            - `tools.peek_llm.summarize_file(path)` — Leaf LLM summarizer for messy files. Skip for simple numeric CSVs.
                            MD
                            cat > tools/tests/test_peek_llm.py <<'PY'
                            import os
                            from pathlib import Path
                            from tools.peek_llm import summarize_file
                            snaps = sorted(p for p in Path(os.environ["BTLS_SNAPSHOTS_DIR"]).iterdir() if p.is_dir())
                            assert len(snaps) >= 2
                            for sp in snaps[:2]:
                                out = summarize_file(sp / "note.txt")
                                assert "LLM_LEAF_SUMMARY_OK" in out, out
                            PY
                            """
                        )
                        return 200, chat_tool_reply(cmd, call_id="m1")
                    return 200, chat_text_reply("Created leaf LLM tool peek_llm.")

                # Online solver task
                if len(msgs) == 2:
                    return 200, chat_tool_reply("echo ok > done.txt", call_id="s1")
                return 200, chat_text_reply("solved")

            with FakeLLMServer(handler) as srv:
                res_list = []
                for idx in (1, 2):
                    ws = root / f"ws_{idx}"
                    ws.mkdir()
                    (ws / "note.txt").write_text(f"hello from task {idx}\n", encoding="utf-8")
                    r = AgentRunner(
                        RunConfig(
                            model="deepseek-flash",
                            provider="openai_chat",
                            api_base=srv.base_url,
                            api_key="test-key",
                            workdir=ws,
                            session_dir=root / f"t_{idx}" / "runs" / "root",
                            tree_dir=root / f"t_{idx}",
                            run_id="root",
                            task_id=f"auto_t{idx}",
                            store_dir=store_dir,
                            verify_cmd="test -f done.txt",
                            auto_maintain_every=2,
                            stream=False,
                            quiet=True,
                        )
                    ).run(f"Solve task {idx}")
                    res_list.append(r)

            # Task 1 does NOT trigger auto-maintain; Task 2 DOES, and leaf `llm()` tool passes Commit Gate!
            self.assertNotIn("auto_maintained", res_list[0].store_record or {})
            am = (res_list[1].store_record or {}).get("auto_maintained")
            self.assertIsNotNone(am)
            self.assertTrue(am["committed"], am)
            self.assertEqual(am["gate"]["added"], ["peek_llm"])
            self.assertEqual(am["gate"]["tests_passed"], 1)
            st = ToolStore(store_dir).status_summary()
            self.assertEqual(st["active_tools"], 1)
            self.assertTrue(st["tools"][0]["uses_llm"])

    def test_api_outage_aborts_batch_cleanly_without_poisoning_store(self) -> None:
        """If the API endpoint refuses connections during a batch, BatchRunner aborts cleanly
        WITHOUT marking tasks done in state.json or writing fake 0.0 points to eval_curve.jsonl."""
        from btls.providers import ProviderError

        class _OutageAdapter:
            def make_user_message(self, text: str) -> dict[str, Any]:
                return {"role": "user", "content": text}

            def call(self, **kwargs: Any) -> Any:
                raise ProviderError("Network/stream error: Connection refused", retryable=True)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / "store"
            tasks = [BatchTask(task_id=f"outage_t{i}", prompt=f"Task {i}") for i in (1, 2)]
            cfg = BatchConfig(
                store_dir=store_dir,
                model="deepseek-flash",
                provider="openai_chat",
                api_base="http://127.0.0.1:1/v1",
                api_key="test-key",
                batch_size=2,
                concurrency=2,
                eval_every=1,
                stream=False,
                quiet=True,
            )
            with self.assertRaises(RuntimeError) as ctx:
                BatchRunner(cfg, solver_adapter_factory=lambda _t, _h: _OutageAdapter()).run(
                    tasks, heldout_tasks=[BatchTask(task_id="ood_1", prompt="OOD 1")]
                )
            self.assertIn("outage", str(ctx.exception).lower())
            st = ToolStore(store_dir).snapshot_state()
            self.assertEqual(st["tasks"], {})
            self.assertFalse((store_dir / "eval_curve.jsonl").exists())

    def test_telemetry_filters_self_calls_and_tracks_cli_nested_plus_loc_and_failure_memory(self) -> None:
        """Verifies Run-2 hardening:
        1. Intra-module self-calls (e.g. tight loop `tools.leaf.outer -> tools.leaf.inner`) are NOT counted as direct.
        2. `python -m tools.wrapper` calling `tools.leaf` records `leaf` as `nested=True` (via `__spec__.name`), not `direct`.
        3. Commit Gate enforces `max_tool_lines` (rejects new/growing bloat, allows shrinking legacy bloat with warning)
           and rejects active tools missing from `INDEX.md`.
        4. `TOOL_TELEMETRY.md` surfaces LOC, test runtimes, task-level counts, and recent Commit Gate rejections,
           and `repair_prompt` explicitly passes `python_exe`.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store_dir = root / "store"
            ws = root / "ws"
            ws.mkdir()

            store = ToolStore(store_dir)
            # Leaf module with an internal tight loop calling a public helper 50 times
            (store.tools_dir / "leaf.py").write_text(
                textwrap.dedent(
                    """\
                    def score_step(x):
                        return x + 1

                    def solve(n):
                        total = 0
                        for i in range(n):
                            total += score_step(i)
                        return total
                    """
                ),
                encoding="utf-8",
            )
            # CLI wrapper module invoked via `python -m tools.cli_wrap`
            (store.tools_dir / "cli_wrap.py").write_text(
                textwrap.dedent(
                    """\
                    from tools.leaf import solve

                    def run():
                        return solve(50)

                    if __name__ == "__main__":
                        print("WRAP_OUT=" + str(run()))
                    """
                ),
                encoding="utf-8",
            )
            (store.tools_dir / "INDEX.md").write_text(
                "- `tools.leaf.solve(n)` — Sum helper.\n- `tools.cli_wrap` — CLI entry.\n",
                encoding="utf-8",
            )

            turn = 0

            def h_solve(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal turn
                turn += 1
                if turn == 1:
                    return 200, chat_tool_reply("python3 -m tools.cli_wrap", call_id="w1")
                self.assertIn("WRAP_OUT=1275", body["messages"][-1]["content"])
                return 200, chat_text_reply("ok")

            with FakeLLMServer(h_solve) as srv:
                res = AgentRunner(
                    RunConfig(
                        model="deepseek-flash",
                        provider="openai_chat",
                        api_base=srv.base_url,
                        api_key="test-key",
                        workdir=ws,
                        session_dir=root / "t_wrap" / "runs" / "root",
                        tree_dir=root / "t_wrap",
                        run_id="root",
                        task_id="task_wrap",
                        store_dir=store_dir,
                        verify_cmd="true",
                        quiet=True,
                    )
                ).run("Run cli_wrap.")
            self.assertEqual(res.status, "completed")

            _, telem_md, telem_json = store.build_maintainer_brief(max_tool_lines=20, test_timeout_s=30)
            by_mod = {t["module"]: t for t in telem_json["tools"]}
            # `leaf.solve` was called ONLY via `python -m tools.cli_wrap` -> nested=1, direct=0 (50x score_step self-calls filtered!)
            self.assertEqual(by_mod["leaf"]["direct_uses_total"], 0)
            self.assertEqual(by_mod["leaf"]["nested_uses_total"], 1)
            self.assertEqual(by_mod["leaf"]["direct_tasks_total"], 0)
            self.assertEqual(by_mod["leaf"]["nested_tasks_total"], 1)
            self.assertGreater(by_mod["leaf"]["lines"], 0)
            # `cli_wrap` captured as direct CLI invocation (1 task)
            self.assertEqual(by_mod["cli_wrap"]["direct_tasks_total"], 1)
            self.assertIn("LOC", telem_md)

            # Commit Gate: LOC cap + missing INDEX.md coverage + legacy shrink ratchet
            before = root / "before_loc" / "tools"
            staged = root / "staged_loc" / "tools"
            snaps = root / "snaps_loc"
            ensure_tools_package_skeleton(before)
            ensure_tools_package_skeleton(staged)
            (snaps / "s1").mkdir(parents=True)
            (snaps / "s2").mkdir(parents=True)

            # 1) New module exceeding max_tool_lines=15 & missing from INDEX.md -> BOTH rejected as errors!
            big_code = "def fn():\n" + "".join(f"    x{i} = {i}\n" for i in range(20)) + "    return x0\n"
            (staged / "bloated.py").write_text(big_code, encoding="utf-8")
            (staged / "INDEX.md").write_text("# Tools Index\n- nothing here\n", encoding="utf-8")
            (staged / "tests" / "test_bloated.py").write_text("# s1 s2\nassert True\n", encoding="utf-8")
            g_big = validate_tools_commit(
                before_tools_dir=before,
                staged_tools_dir=staged,
                snapshots_dir=snaps,
                max_tool_lines=15,
            )
            self.assertFalse(g_big.ok)
            self.assertTrue(any("max 15" in e for e in g_big.errors), g_big.errors)
            self.assertTrue(any("missing from tools/INDEX.md" in e for e in g_big.errors), g_big.errors)

            # 2) Pre-existing bloated file (22 lines) shrunk to 18 lines (still > 15) -> allowed with warning!
            (before / "bloated.py").write_text(big_code, encoding="utf-8")
            shrunk_code = "def fn():\n" + "".join(f"    x{i} = {i}\n" for i in range(16)) + "    return x0\n"
            (staged / "bloated.py").write_text(shrunk_code, encoding="utf-8")
            (staged / "INDEX.md").write_text("# Tools Index\n- `tools.bloated.fn()` — ok\n", encoding="utf-8")
            g_shrink = validate_tools_commit(
                before_tools_dir=before,
                staged_tools_dir=staged,
                snapshots_dir=snaps,
                max_tool_lines=15,
            )
            self.assertTrue(g_shrink.ok, g_shrink.errors)
            self.assertTrue(any("shrank" in w for w in g_shrink.warnings), g_shrink.warnings)
            self.assertIn("test_bloated.py", g_shrink.test_durations)

            # 3) Test failure memory + python_exe in repair_prompt
            seen_repair_prompt = ""

            def lib_fail_handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal seen_repair_prompt
                msgs = body["messages"]
                if "Commit Gate REJECTED" in msgs[1]["content"]:
                    seen_repair_prompt = msgs[1]["content"]
                    return 200, chat_text_reply("still failing")
                if len(msgs) == 2:
                    cmd = "cat > tools/ghost.py <<'PY'\ndef g(): return 1\nPY\n"
                    return 200, chat_tool_reply(cmd, call_id="gh1")
                return 200, chat_text_reply("added ghost without index or test")

            with FakeLLMServer(lib_fail_handler) as srv_l:
                mres = maintain_tools(
                    store_dir,
                    model="deepseek-flash",
                    provider="openai_chat",
                    api_base=srv_l.base_url,
                    api_key="test-key",
                    python_exe="/custom/bin/python3",
                    quiet=True,
                )
            self.assertFalse(mres.committed)
            self.assertIn("/custom/bin/python3", seen_repair_prompt)

            # Next brief MUST surface the rejection reason in both BATCH_DIGEST.md and TOOL_TELEMETRY.md!
            digest_next, telem_next, telem_next_json = store.build_maintainer_brief()
            self.assertIn("Previous maintenance commit was REJECTED", digest_next)
            self.assertIn("Recent Commit Gate Rejections", telem_next)
            self.assertTrue(len(telem_next_json["recent_gate_failures"]) >= 1)

    def test_nested_llm_tools_parallel_telemetry_class_methods_and_clean_pitfalls(self) -> None:
        """Verifies all AIRS-Bench pre-flight fixes:
        1. `max_llm_nesting_depth > 0` permits nested LLM tools (`outer_llm -> inner_llm`) while still
           blocking deeper chains exceeding the cap, and tracks `llm_depth`.
        2. `sitecustomize.py` tracks nested calls across `btls_sdk.parallel()` threads via ContextVar
           AND instruments public methods on classes.
        3. `TreeLedger` + `ToolStore` attribute `llm()` ops & cost to the calling `tools.<mod>` with stack depth.
        4. `sdk.llm(temperature=0.7)` forwards sampling temperature to the provider.
        5. `BATCH_DIGEST.md` pitfalls strip `[meter]` footers and show real stderr error lines.
        6. `max_changes_per_batch=5` allows modifying up to 5 modules simultaneously.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            before = root / "before" / "tools"
            staged = root / "staged" / "tools"
            snaps = root / "snaps"
            ensure_tools_package_skeleton(before)
            ensure_tools_package_skeleton(staged)
            (snaps / "s1").mkdir(parents=True)
            (snaps / "s2").mkdir(parents=True)

            # 1. Nested LLM tools: L1 -> L2 allowed with max_llm_nesting_depth=1, L3 blocked
            (staged / "llm_leaf.py").write_text(
                "from btls_sdk import llm\n"
                "class LeafSolver:\n"
                "    def solve(self, q):\n"
                "        return llm(f'leaf:{q}', temperature=0.7)\n",
                encoding="utf-8",
            )
            (staged / "llm_meta.py").write_text(
                "from btls_sdk import llm, parallel\n"
                "from tools.llm_leaf import LeafSolver\n"
                "def solve_batch(qs):\n"
                "    solver = LeafSolver()\n"
                "    drafts = parallel(solver.solve, qs, max_workers=2)\n"
                "    return llm('judge:' + '|'.join(drafts), temperature=0.2)\n",
                encoding="utf-8",
            )
            (staged / "llm_top.py").write_text(
                "from btls_sdk import llm\n"
                "from tools.llm_meta import solve_batch\n"
                "def plan_and_solve(qs):\n"
                "    return llm('final:' + solve_batch(qs))\n",
                encoding="utf-8",
            )
            an_ok = analyze_tools_package(staged, max_depth=4, max_llm_nesting_depth=2)
            self.assertEqual(an_ok.llm_nesting_violations, [])
            self.assertEqual(an_ok.modules["llm_leaf"].llm_depth, 1)
            self.assertEqual(an_ok.modules["llm_meta"].llm_depth, 2)
            self.assertEqual(an_ok.modules["llm_top"].llm_depth, 3)

            an_block = analyze_tools_package(staged, max_depth=4, max_llm_nesting_depth=1)
            self.assertTrue(
                any("llm_top has LLM nesting depth 3 > max allowed 2" in e for e in an_block.llm_nesting_violations),
                an_block.llm_nesting_violations,
            )

            # 6. max_changes_per_batch=5 permits 4 simultaneous modules
            (staged / "helper_a.py").write_text("def a(): return 1\n", encoding="utf-8")
            (staged / "INDEX.md").write_text(
                "- llm_leaf\n- llm_meta\n- llm_top\n- helper_a\n", encoding="utf-8"
            )
            (staged / "tests" / "test_all.py").write_text("# s1 s2\nassert True\n", encoding="utf-8")
            g_multi = validate_tools_commit(
                before_tools_dir=before,
                staged_tools_dir=staged,
                snapshots_dir=snaps,
                max_changes_per_batch=5,
                max_llm_nesting_depth=2,
            )
            self.assertTrue(g_multi.ok, g_multi.errors)

            # 2-5. End-to-end runtime test: parallel nested LLM tool + class method + temperature + clean pitfall
            store_dir = root / "store"
            ws = root / "ws"
            ws.mkdir()
            store = ToolStore(store_dir)
            (store.tools_dir / "llm_leaf.py").write_text(
                (staged / "llm_leaf.py").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (store.tools_dir / "llm_meta.py").write_text(
                (staged / "llm_meta.py").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (store.tools_dir / "INDEX.md").write_text(
                "- `tools.llm_leaf.LeafSolver().solve(q)`\n- `tools.llm_meta.solve_batch(qs)`\n",
                encoding="utf-8",
            )

            seen_temps: list[Any] = []
            turn = 0

            def handler(path: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                nonlocal turn
                if not (body.get("tools") or []):
                    seen_temps.append(body.get("temperature"))
                    user_txt = body["messages"][-1]["content"]
                    return 200, chat_text_reply(f"ANS({user_txt})", prompt_tokens=50, completion_tokens=10)
                turn += 1
                if turn == 1:
                    return 200, chat_tool_reply(
                        "python3 -c \"raise ValueError('boom_real_error_42')\"",
                        call_id="c1",
                    )
                if turn == 2:
                    cmd = (
                        "python3 -c \"from tools.llm_meta import solve_batch; "
                        "print('OUT=' + solve_batch(['q1', 'q2']))\""
                    )
                    return 200, chat_tool_reply(cmd, call_id="c2")
                return 200, chat_text_reply("all done")

            with FakeLLMServer(handler) as srv:
                cfg = RunConfig(
                    model="deepseek-flash",
                    provider="openai_chat",
                    api_base=srv.base_url,
                    api_key="test-key",
                    workdir=ws,
                    session_dir=root / "t_llm" / "runs" / "root",
                    tree_dir=root / "t_llm",
                    run_id="root",
                    task_id="t_nested_llm",
                    store_dir=store_dir,
                    verify_cmd="true",
                    quiet=True,
                )
                res = AgentRunner(cfg).run("Run nested llm tool.")

            self.assertEqual(res.status, "completed")
            self.assertEqual(res.llm_ops_count, 3)
            self.assertIn(0.7, seen_temps)
            self.assertIn(0.2, seen_temps)

            digest_md, telem_md, telem_json = store.build_maintainer_brief(max_llm_nesting_depth=2)
            # Clean pitfall: shows ValueError, NEVER `[meter]`!
            self.assertIn("ValueError: boom_real_error_42", digest_md)
            self.assertNotIn("→ `[meter]", digest_md)

            by_mod = {t["module"]: t for t in telem_json["tools"]}
            # llm_meta called directly; LeafSolver.solve called NESTED across parallel() threads!
            self.assertEqual(by_mod["llm_meta"]["direct_uses_total"], 1)
            self.assertEqual(by_mod["llm_leaf"]["nested_uses_total"], 2)
            self.assertEqual(by_mod["llm_leaf"]["direct_uses_total"], 0)
            # Per-tool LLM attribution tracked for both outer and nested inner tool!
            self.assertEqual(by_mod["llm_meta"]["llm_ops_total"], 1)
            self.assertEqual(by_mod["llm_leaf"]["llm_ops_total"], 2)
            self.assertEqual(by_mod["llm_leaf"]["llm_nested_ops_total"], 2)
            self.assertEqual(by_mod["llm_meta"]["llm_depth"], 2)
            self.assertIn("LLM(d2/1op)", telem_md)


if __name__ == "__main__":
    unittest.main()
