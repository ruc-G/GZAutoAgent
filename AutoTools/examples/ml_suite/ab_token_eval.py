"""Paired A/B token & efficiency ablation: Bare model (0 tools) vs Evolved ToolStore on untouched OOD tasks."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any

from btls.batch import BatchConfig, BatchRunner, load_tasks_jsonl
from btls.store import ToolStore


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--store", required=True, help="Evolved ToolStore directory (read-only tools/).")
    p.add_argument("--heldout", required=True, help="Path to heldout.jsonl.")
    p.add_argument("--start", type=int, default=12, help="Start index in heldout.jsonl (default 12 = untouched ood013+).")
    p.add_argument("--limit", type=int, default=18, help="Number of tasks to evaluate (default 18).")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--max-turns", type=int, default=40)
    p.add_argument("--max-time", type=float, default=240.0)
    p.add_argument("-p", "--provider", default="openai_chat")
    p.add_argument("--api-base", required=True)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--out", required=True, help="Output JSON report path.")
    args = p.parse_args()

    all_tasks = load_tasks_jsonl(Path(args.heldout))
    tasks = all_tasks[args.start : args.start + args.limit]
    if not tasks:
        raise SystemExit("No tasks selected.")

    evolved_store = ToolStore(Path(args.store).resolve())
    with tempfile.TemporaryDirectory(prefix="btls_bare_store_") as bare_tmp:
        bare_store = ToolStore(Path(bare_tmp))

        def _make_runner(store_dir: Path) -> BatchRunner:
            return BatchRunner(
                BatchConfig(
                    store_dir=store_dir,
                    model=args.model,
                    provider=args.provider,
                    api_base=args.api_base,
                    max_turns=args.max_turns,
                    max_time_s=args.max_time,
                    concurrency=args.concurrency,
                    stream=True,
                    quiet=True,
                )
            )

        bare_runner = _make_runner(bare_store.root)
        evolved_runner = _make_runner(evolved_store.root)

        # Interleave (bare, evolved) jobs per task so both arms experience identical API & CPU load!
        jobs: list[tuple[str, int, Any]] = []
        for idx, t in enumerate(tasks):
            jobs.append(("bare", idx, t))
            jobs.append(("evolved", idx, t))

        results: dict[str, dict[str, dict[str, Any]]] = {"bare": {}, "evolved": {}}

        def _exec(arm: str, task: Any) -> tuple[str, dict[str, Any]]:
            if arm == "bare":
                row = bare_runner._run_one_task(task, store=bare_store, is_heldout=True)
            else:
                row = evolved_runner._run_one_task(task, store=evolved_store, is_heldout=True)
            return arm, row

        print(f"Running paired interleaved A/B on {len(tasks)} untouched OOD tasks ({len(jobs)} runs, concurrency={args.concurrency})...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futs = [pool.submit(_exec, arm, t) for arm, _, t in jobs]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                arm, row = fut.result()
                results[arm][row["task_id"]] = row
                done += 1
                in_k = row["input_tokens"] / 1e3
                un_k = (row["input_tokens"] - row["cached_input_tokens"]) / 1e3
                out_k = row["output_tokens"] / 1e3
                print(
                    f"  [{done:2d}/{len(jobs)}] [{arm:<7}] {row['task_id']:<32} "
                    f"pass={str(row['passed']):<5} score={row['score']:.4f} turns={row['turns']:>2} "
                    f"time={row['elapsed_s']:5.1f}s in={in_k:5.1f}k un={un_k:4.1f}k out={out_k:4.1f}k "
                    f"cost=${row['cost_usd']:.4f} tools={row['tools_used']}",
                    flush=True,
                )

    paired = []
    for t in tasks:
        b = results["bare"][t.task_id]
        e = results["evolved"][t.task_id]
        paired.append({"task_id": t.task_id, "family": t.family, "bare": b, "evolved": e})

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        n_pass = sum(1 for r in rows if r["passed"])
        tot_in = sum(r["input_tokens"] for r in rows)
        tot_ca = sum(r["cached_input_tokens"] for r in rows)
        tot_un = tot_in - tot_ca
        tot_out = sum(r["output_tokens"] for r in rows)
        tot_tok = tot_in + tot_out
        tot_cost = sum(r["cost_usd"] for r in rows)
        return {
            "n": len(rows),
            "passed": n_pass,
            "pass_rate": round(n_pass / n, 4),
            "mean_score": round(sum(r["score"] for r in rows) / n, 4),
            "mean_turns": round(sum(r["turns"] for r in rows) / n, 2),
            "median_turns": round(statistics.median([r["turns"] for r in rows]), 2),
            "mean_elapsed_s": round(sum(r["elapsed_s"] for r in rows) / n, 2),
            "mean_input_tokens": round(tot_in / n, 1),
            "mean_cached_tokens": round(tot_ca / n, 1),
            "mean_uncached_tokens": round(tot_un / n, 1),
            "mean_output_tokens": round(tot_out / n, 1),
            "mean_total_tokens": round(tot_tok / n, 1),
            "median_total_tokens": round(statistics.median([r["input_tokens"] + r["output_tokens"] for r in rows]), 1),
            "mean_cost_usd": round(tot_cost / n, 6),
            "total_cost_usd": round(tot_cost, 6),
            "tokens_per_pass": round(tot_tok / n_pass, 1) if n_pass else None,
            "output_tokens_per_pass": round(tot_out / n_pass, 1) if n_pass else None,
            "cost_per_pass": round(tot_cost / n_pass, 6) if n_pass else None,
        }

    bare_rows = [p["bare"] for p in paired]
    evolved_rows = [p["evolved"] for p in paired]
    both_pass = [p for p in paired if p["bare"]["passed"] and p["evolved"]["passed"]]

    report = {
        "store": str(evolved_store.root),
        "model": args.model,
        "n_tasks": len(paired),
        "bare": _agg(bare_rows),
        "evolved": _agg(evolved_rows),
        "both_passed_subset": {
            "n": len(both_pass),
            "task_ids": [p["task_id"] for p in both_pass],
            "bare": _agg([p["bare"] for p in both_pass]) if both_pass else None,
            "evolved": _agg([p["evolved"] for p in both_pass]) if both_pass else None,
        },
        "paired": paired,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== PAIRED A/B SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "paired"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
