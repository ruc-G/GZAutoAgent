#!/usr/bin/env python3
"""Run the 120-task / 30-batch GPU MLE-bench Evolution Experiment + Leak-Free Official OOD Curve."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from btls.batch import BatchConfig, BatchRunner, load_tasks_jsonl
from btls.store import ToolStore


def _load_api_key(explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    env_k = os.environ.get("BTLS_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if env_k:
        return env_k.strip()
    raise SystemExit("error: set BTLS_API_KEY or OPENAI_API_KEY (or pass --api-key)")


def run_paired_ab(
    *,
    store_dir: Path,
    ood_tasks: list[Any],
    cfg_kwargs: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Strictly interleaved paired Bare (0 tools) vs Evolved ToolStore A/B on all 12 Official MLE-bench OOD tasks."""
    evolved_store = ToolStore(store_dir)
    with tempfile.TemporaryDirectory(prefix="btls_mle_bare_") as bare_tmp:
        bare_store = ToolStore(Path(bare_tmp))
        bare_runner = BatchRunner(BatchConfig(store_dir=bare_store.root, **cfg_kwargs))
        evo_runner = BatchRunner(BatchConfig(store_dir=evolved_store.root, **cfg_kwargs))

        jobs: list[tuple[str, Any]] = []
        for t in ood_tasks:
            jobs.append(("bare", t))
            jobs.append(("evolved", t))

        results: dict[str, dict[str, dict[str, Any]]] = {"bare": {}, "evolved": {}}

        def _exec(arm: str, task: Any) -> tuple[str, dict[str, Any]]:
            if arm == "bare":
                return arm, bare_runner._run_one_task(task, store=bare_store, is_heldout=True)
            return arm, evo_runner._run_one_task(task, store=evolved_store, is_heldout=True)

        conc = int(cfg_kwargs.get("concurrency", 4))
        print(f"\n=== Paired Interleaved Bare vs Evolved A/B on {len(ood_tasks)} Official MLE-bench OOD Competitions ===", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(_exec, arm, t) for arm, t in jobs]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                arm, row = fut.result()
                results[arm][row["task_id"]] = row
                done += 1
                print(
                    f"  [{done:2d}/{len(jobs)}] [{arm:<7}] {row['task_id']:<44} "
                    f"medal={str(row.get('medal')):<18} pct={row['score']:.3f} turns={row['turns']:>2} "
                    f"time={row['elapsed_s']:5.1f}s cost=${row['cost_usd']:.4f} tools={row['tools_used']}",
                    flush=True,
                )

    paired = [{"task_id": t.task_id, "family": t.family, "bare": results["bare"][t.task_id], "evolved": results["evolved"][t.task_id]} for t in ood_tasks]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        tot_in = sum(r["input_tokens"] for r in rows)
        tot_ca = sum(r["cached_input_tokens"] for r in rows)
        tot_out = sum(r["output_tokens"] for r in rows)
        tot_cost = sum(r["cost_usd"] for r in rows)
        medals: dict[str, int] = {}
        for r in rows:
            m = str(r.get("medal") or "none")
            medals[m] = medals.get(m, 0) + 1
        return {
            "n": len(rows),
            "valid_rate": round(sum(1 for r in rows if r.get("valid_submission")) / n, 4),
            "above_median_rate": round(sum(1 for r in rows if r.get("above_median")) / n, 4),
            "any_medal_rate": round(sum(1 for r in rows if r.get("any_medal")) / n, 4),
            "medal_counts": medals,
            "mean_percentile_score": round(sum(r["score"] for r in rows) / n, 4),
            "mean_turns": round(sum(r["turns"] for r in rows) / n, 2),
            "mean_elapsed_s": round(sum(r["elapsed_s"] for r in rows) / n, 2),
            "mean_total_tokens": round((tot_in + tot_out) / n, 1),
            "mean_uncached_tokens": round((tot_in - tot_ca) / n, 1),
            "mean_output_tokens": round(tot_out / n, 1),
            "mean_cost_usd": round(tot_cost / n, 6),
            "total_cost_usd": round(tot_cost, 6),
        }

    report = {
        "store": str(store_dir),
        "model": cfg_kwargs["model"],
        "n_ood": len(paired),
        "bare": _agg([p["bare"] for p in paired]),
        "evolved": _agg([p["evolved"] for p in paired]),
        "paired": paired,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== PAIRED OFFICIAL MLE-BENCH OOD A/B SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "paired"}, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", default=str(REPO_ROOT / "output" / "mlebench_gpu_evo"))
    ap.add_argument("--store", default=str(REPO_ROOT / "output" / "mlebench_gpu_evo" / "store_gpu120"))
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--librarian-model", default=None, help="Optional stronger model for Librarian (e.g. deepseek-v4-pro).")
    ap.add_argument("--api-base", default=os.environ.get("BTLS_API_BASE", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--python", default=str(REPO_ROOT / ".venv-mle" / "bin" / "python"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--gpus", default="0,0,1,1", help="GPU slot list for workers (default 2 per A100-80GB).")
    ap.add_argument("--max-time", type=float, default=360.0)
    ap.add_argument("--heldout-max-time", type=float, default=480.0)
    ap.add_argument("--cmd-timeout", type=int, default=240)
    ap.add_argument("--max-turns", type=int, default=45)
    ap.add_argument("--max-tools", type=int, default=16)
    ap.add_argument("--max-changes", type=int, default=2)
    ap.add_argument("--max-tool-lines", type=int, default=400)
    ap.add_argument("--test-timeout", type=int, default=90)
    ap.add_argument("--max-snapshots", type=int, default=64)
    ap.add_argument("--librarian-max-turns", type=int, default=45)
    ap.add_argument("--librarian-max-time", type=float, default=420.0)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--heldout-limit", type=int, default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--run-ab", action="store_true", help="Also run final paired interleaved Bare vs Evolved A/B.")
    args = ap.parse_args()

    api_key = _load_api_key(args.api_key)
    suite_dir = Path(args.suite_dir).resolve()
    store_dir = Path(args.store).resolve()
    tasks = load_tasks_jsonl(suite_dir / "curriculum.jsonl", limit=args.limit)
    ood_tasks = load_tasks_jsonl(suite_dir / "ood_mlebench.jsonl", limit=args.heldout_limit)

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    cache_root = Path("/tmp/mlebench_cache")
    torch_lib = Path(os.path.abspath(args.python)).parent.parent / "lib" / "python3.12" / "site-packages" / "torch" / "lib"
    prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
    ld_path = f"{torch_lib}:{prev_ld}" if (torch_lib.is_dir() and prev_ld) else (str(torch_lib) if torch_lib.is_dir() else prev_ld)
    extra_env = {
        "HF_HOME": str(cache_root / "hf"),
        "TORCH_HOME": str(cache_root / "torch"),
        "TIMM_CACHE_DIR": str(cache_root / "torch"),
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "16",
        "MKL_NUM_THREADS": "16",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }
    if ld_path:
        extra_env["LD_LIBRARY_PATH"] = ld_path

    shared_kwargs: dict[str, Any] = dict(
        model=args.model,
        provider="openai_chat",
        api_base=args.api_base,
        api_key=api_key,
        librarian_model=args.librarian_model or args.model,
        librarian_provider="openai_chat",
        librarian_api_base=args.api_base,
        librarian_api_key=api_key,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        max_turns=args.max_turns,
        max_time_s=args.max_time,
        heldout_max_time_s=args.heldout_max_time,
        cmd_timeout_s=args.cmd_timeout,
        verify_timeout_s=180,
        max_active_tools=args.max_tools,
        max_changes_per_batch=args.max_changes,
        max_composition_depth=3,
        max_tool_lines=args.max_tool_lines,
        test_timeout_s=args.test_timeout,
        max_snapshots=args.max_snapshots,
        librarian_max_turns=args.librarian_max_turns,
        librarian_max_time_s=args.librarian_max_time,
        eval_every=args.eval_every,
        eval_final=True,
        resume=not args.fresh,
        fresh=args.fresh,
        python_exe=os.path.abspath(args.python),
        gpu_ids=gpu_ids,
        extra_env=extra_env,
        stream=True,
        quiet=False,
    )

    print(
        f"Launching GPU MLE-bench Evolution: curriculum={len(tasks)} tasks, "
        f"ood_official_mlebench={len(ood_tasks)} tasks, batch_size={args.batch_size}, "
        f"concurrency={args.concurrency}, gpus={gpu_ids}, model={args.model}, "
        f"librarian_model={shared_kwargs['librarian_model']}",
        flush=True,
    )
    t0 = time.time()
    summary = BatchRunner(BatchConfig(store_dir=store_dir, **shared_kwargs)).run(tasks, heldout_tasks=ood_tasks)
    elapsed_h = (time.time() - t0) / 3600.0
    (store_dir / "batch_summary.json").write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"\nEvolution finished in {elapsed_h:.2f}h: {json.dumps(summary.to_dict(), indent=2)[:1500]}", flush=True)

    if args.run_ab:
        ab_kwargs = dict(shared_kwargs)
        ab_kwargs["eval_every"] = 0
        run_paired_ab(
            store_dir=store_dir,
            ood_tasks=ood_tasks,
            cfg_kwargs=ab_kwargs,
            out_path=store_dir / "ab_mlebench_ood.json",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
