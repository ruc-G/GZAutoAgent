"""Tests for concurrent file-locked TreeLedger accounting and boundary enforcement."""

from __future__ import annotations

import concurrent.futures
import tempfile
import time
import unittest
from pathlib import Path

from btls.ledger import TreeLedger


class TestTreeLedger(unittest.TestCase):
    def test_concurrent_allocation_and_cost_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = TreeLedger(Path(tmp))
            root_id = ledger.allocate_run_id(parent_run_id=None, name="root")
            ledger.register_run(
                run_id=root_id,
                parent_run_id=None,
                name="root",
                depth=0,
                model="gpt-4.1",
                provider="openai_chat",
                workdir=tmp,
                session_dir=tmp,
                prompt_preview="root task",
            )
            ledger.record_turn(
                run_id=root_id,
                turns=1,
                transcript_edits=0,
                context_tokens=100,
                input_tokens=1000,
                cached_input_tokens=0,
                cache_write_tokens=0,
                output_tokens=100,
                cost_usd=0.10,
            )

            def spawn_worker(idx: int) -> str:
                rid = ledger.allocate_run_id(parent_run_id=root_id, name="worker")
                ledger.register_run(
                    run_id=rid,
                    parent_run_id=root_id,
                    name="worker",
                    depth=1,
                    model="gpt-4.1-mini",
                    provider="openai_chat",
                    workdir=tmp,
                    session_dir=tmp,
                    prompt_preview=f"task {idx}",
                )
                ledger.record_turn(
                    run_id=rid,
                    turns=2,
                    transcript_edits=0,
                    context_tokens=200,
                    input_tokens=500,
                    cached_input_tokens=100,
                    cache_write_tokens=0,
                    output_tokens=50,
                    cost_usd=0.05,
                )
                ledger.finish_run(run_id=rid, status="completed", result_preview="ok")
                return rid

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                ids = list(ex.map(spawn_worker, range(12)))

            self.assertEqual(len(set(ids)), 12)
            summary = ledger.summary_for(root_id)
            self.assertEqual(summary.total_runs, 13)
            self.assertEqual(summary.done_children, 12)
            self.assertAlmostEqual(summary.tree_cost_usd, 0.10 + 12 * 0.05, places=6)

    def test_boundaries_cost_and_deadline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = TreeLedger(Path(tmp))
            ledger.register_run(
                run_id="root",
                parent_run_id=None,
                name="root",
                depth=0,
                model="m",
                provider="openai_chat",
                workdir=tmp,
                session_dir=tmp,
                prompt_preview="p",
            )
            ledger.record_turn(
                run_id="root",
                turns=1,
                transcript_edits=0,
                context_tokens=10,
                input_tokens=10,
                cached_input_tokens=0,
                cache_write_tokens=0,
                output_tokens=10,
                cost_usd=0.50,
            )
            st, _ = ledger.check_boundaries(
                run_id="root", max_cost_usd=0.40, tree_max_cost_usd=2.0, deadline_ts=None
            )
            self.assertEqual(st, "budget_exceeded")

            st2, _ = ledger.check_boundaries(
                run_id="root", max_cost_usd=None, tree_max_cost_usd=0.45, deadline_ts=None
            )
            self.assertEqual(st2, "budget_exceeded")

            st3, _ = ledger.check_boundaries(
                run_id="root", max_cost_usd=None, tree_max_cost_usd=None, deadline_ts=time.time() - 1
            )
            self.assertEqual(st3, "time_exceeded")


if __name__ == "__main__":
    unittest.main()
