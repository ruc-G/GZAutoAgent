#!/usr/bin/env python3
"""Run Full 20-Task AIRS-Bench Evolution + Paired Bare vs Evolved A/B Evaluation."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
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
    tasks: list[Any],
    cfg_kwargs: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    """Strictly interleaved Bare (0 tools) vs Evolved final ToolStore A/B across all 20 AIRS-Bench tasks."""
    evolved_store = ToolStore(store_dir)
    partial_path = out_path.with_suffix(".partial.jsonl")

    # Support resuming partial A/B runs cleanly
    results: dict[str, dict[str, dict[str, Any]]] = {"bare": {}, "evolved": {}}
    if partial_path.is_file():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if rec.get("arm") in results and rec.get("task_id"):
                    results[rec["arm"]][rec["task_id"]] = rec["row"]
            except Exception:
                continue

    with tempfile.TemporaryDirectory(prefix="btls_airs_bare_") as bare_tmp:
        bare_store = ToolStore(Path(bare_tmp))
        bare_runner = BatchRunner(BatchConfig(store_dir=bare_store.root, **cfg_kwargs))
        evo_runner = BatchRunner(BatchConfig(store_dir=evolved_store.root, **cfg_kwargs))

        jobs: list[tuple[str, Any]] = []
        for t in tasks:
            if t.task_id not in results["bare"]:
                jobs.append(("bare", t))
            if t.task_id not in results["evolved"]:
                jobs.append(("evolved", t))

        def _exec(arm: str, task: Any) -> tuple[str, dict[str, Any]]:
            if arm == "bare":
                return arm, bare_runner._run_one_task(task, store=bare_store, is_heldout=True)
            return arm, evo_runner._run_one_task(task, store=evolved_store, is_heldout=True)

        conc = int(cfg_kwargs.get("concurrency", 2))
        print(
            f"\n=== Paired Interleaved Bare vs Evolved A/B on {len(tasks)} AIRS-Bench Tasks "
            f"(pending={len(jobs)}/{len(tasks)*2}) ===",
            flush=True,
        )
        if jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(_exec, arm, t) for arm, t in jobs]
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    arm, row = fut.result()
                    results[arm][row["task_id"]] = row
                    done += 1
                    with open(partial_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"arm": arm, "task_id": row["task_id"], "row": row}, ensure_ascii=False) + "\n")
                    print(
                        f"  [{done:2d}/{len(jobs)}] [{arm:<7}] {row['task_id']:<52} "
                        f"valid={str(row['passed']):<5} ns={row['score']:.4f} raw={row.get('raw_metric')} "
                        f"turns={row['turns']:>2} llm_ops={row.get('llm_ops_count', 0):>3} "
                        f"cost=${row['cost_usd']:.4f} tools={row['tools_used']}",
                        flush=True,
                    )

    paired = [
        {
            "task_id": t.task_id,
            "family": t.family,
            "metadata": t.metadata,
            "bare": results["bare"][t.task_id],
            "evolved": results["evolved"][t.task_id],
        }
        for t in tasks
    ]

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        tot_in = sum(int(r.get("input_tokens") or 0) for r in rows)
        tot_ca = sum(int(r.get("cached_input_tokens") or 0) for r in rows)
        tot_out = sum(int(r.get("output_tokens") or 0) for r in rows)
        tot_cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        tot_llm_ops = sum(int(r.get("llm_ops_count") or 0) for r in rows)
        tot_llm_cost = sum(float(r.get("llm_ops_cost_usd") or 0.0) for r in rows)
        return {
            "n": len(rows),
            "valid_rate": round(sum(1 for r in rows if r.get("passed")) / n, 4),
            "mean_normalized_score": round(sum(float(r.get("score") or 0.0) for r in rows) / n, 4),
            "beats_sota_count": sum(1 for r in rows if float(r.get("score") or 0.0) >= 1.0),
            "tool_adoption_rate": round(sum(1 for r in rows if int(r.get("tool_direct_calls") or 0) > 0) / n, 4),
            "mean_turns": round(sum(int(r.get("turns") or 0) for r in rows) / n, 2),
            "mean_elapsed_s": round(sum(float(r.get("elapsed_s") or 0.0) for r in rows) / n, 2),
            "mean_total_tokens": round((tot_in + tot_out) / n, 1),
            "mean_uncached_tokens": round((tot_in - tot_ca) / n, 1),
            "mean_output_tokens": round(tot_out / n, 1),
            "total_llm_ops": tot_llm_ops,
            "total_llm_ops_cost_usd": round(tot_llm_cost, 6),
            "mean_cost_usd": round(tot_cost / n, 6),
            "total_cost_usd": round(tot_cost, 6),
        }

    report = {
        "store": str(store_dir),
        "model": cfg_kwargs["model"],
        "n_tasks": len(paired),
        "bare": _agg([p["bare"] for p in paired]),
        "evolved": _agg([p["evolved"] for p in paired]),
        "paired": paired,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== PAIRED AIRS-BENCH BARE VS EVOLVED SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "paired"}, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--airs-dir", default=str(REPO_ROOT / "output" / "airs_bench"))
    ap.add_argument("--store", default=str(REPO_ROOT / "output" / "airs_bench" / "store_airs20"))
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--librarian-model", default=None)
    ap.add_argument("--api-base", default=os.environ.get("BTLS_API_BASE", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--python", default=str(REPO_ROOT / ".venv-mle" / "bin" / "python"))
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--gpus", default="0,1", help="1 dedicated A100-80GB per worker.")
    ap.add_argument("--max-time", type=float, default=600.0)
    ap.add_argument("--cmd-timeout", type=int, default=300)
    ap.add_argument("--verify-timeout", type=int, default=600)
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--max-cost", type=float, default=0.80, help="Per-task shared tree cost cap (USD).")
    ap.add_argument("--max-tools", type=int, default=18)
    ap.add_argument("--max-changes", type=int, default=6, help="Allow modifying multiple tools per batch.")
    ap.add_argument("--max-composition-depth", type=int, default=4)
    ap.add_argument("--max-llm-depth", type=int, default=3, help="Allow nested LLM tools up to chain depth 4.")
    ap.add_argument("--max-tool-lines", type=int, default=500)
    ap.add_argument("--test-timeout", type=int, default=90)
    ap.add_argument("--max-snapshots", type=int, default=32)
    ap.add_argument("--librarian-max-turns", type=int, default=35)
    ap.add_argument("--librarian-max-time", type=float, default=360.0)
    ap.add_argument("--librarian-max-cost", type=float, default=0.50)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--run-ab", action="store_true", help="Also run paired Bare vs Evolved A/B across all 20 tasks.")
    ap.add_argument("--ab-only", action="store_true", help="Skip evolution and only run paired A/B on existing store.")
    args = ap.parse_args()

    api_key = _load_api_key(args.api_key)
    airs_dir = Path(args.airs_dir).resolve()
    store_dir = Path(args.store).resolve()
    tasks = load_tasks_jsonl(airs_dir / "tasks_all20.jsonl", limit=args.limit)

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    cache_root = Path("/tmp/airsbench_models_cache")
    torch_lib = Path(os.path.abspath(args.python)).parent.parent / "lib" / "python3.12" / "site-packages" / "torch" / "lib"
    prev_ld = os.environ.get("LD_LIBRARY_PATH", "")
    ld_path = f"{torch_lib}:{prev_ld}" if (torch_lib.is_dir() and prev_ld) else (str(torch_lib) if torch_lib.is_dir() else prev_ld)
    extra_env = {
        "HF_HOME": str(cache_root / "hf"),
        "TORCH_HOME": str(cache_root / "torch"),
        "TIMM_CACHE_DIR": str(cache_root / "torch"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "BTLS_STRIP_PROXY": "1",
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
        max_cost_usd=args.max_cost,
        max_depth=3,
        cmd_timeout_s=args.cmd_timeout,
        verify_timeout_s=args.verify_timeout,
        max_active_tools=args.max_tools,
        max_changes_per_batch=args.max_changes,
        max_composition_depth=args.max_composition_depth,
        max_llm_nesting_depth=args.max_llm_depth,
        max_tool_lines=args.max_tool_lines,
        test_timeout_s=args.test_timeout,
        max_snapshots=args.max_snapshots,
        librarian_max_turns=args.librarian_max_turns,
        librarian_max_time_s=args.librarian_max_time,
        librarian_max_cost_usd=args.librarian_max_cost,
        eval_every=0,
        eval_final=False,
        resume=not args.fresh,
        fresh=args.fresh,
        python_exe=os.path.abspath(args.python),
        gpu_ids=gpu_ids,
        extra_env=extra_env,
        stream=True,
        quiet=False,
    )

    if not args.ab_only:
        print(
            f"Launching Full AIRS-Bench Evolution: tasks={len(tasks)}, batch_size={args.batch_size}, "
            f"concurrency={args.concurrency}, gpus={gpu_ids}, model={args.model}, "
            f"librarian_model={shared_kwargs['librarian_model']}, max_changes={args.max_changes}, "
            f"max_llm_depth={args.max_llm_depth}, max_time={args.max_time}s, max_cost=${args.max_cost}",
            flush=True,
        )
        t0 = time.time()
        summary = BatchRunner(BatchConfig(store_dir=store_dir, **shared_kwargs)).run(tasks)
        elapsed_h = (time.time() - t0) / 3600.0
        (store_dir / "batch_summary.json").write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
        print(
            f"\nEvolution finished in {elapsed_h:.2f}h: "
            f"valid={summary.pass_rate*100:.1f}% mean_ns={summary.mean_score:.4f} "
            f"active_tools={summary.active_tools} "
            f"cost=${summary.solver_cost_usd + summary.librarian_cost_usd:.4f}",
            flush=True,
        )

    if args.run_ab or args.ab_only:
        run_paired_ab(
            store_dir=store_dir,
            tasks=tasks,
            cfg_kwargs=shared_kwargs,
            out_path=store_dir / "ab_airs20.json",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
