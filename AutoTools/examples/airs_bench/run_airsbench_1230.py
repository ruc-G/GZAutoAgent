#!/usr/bin/env python3
"""btls实验1230: 2 Strict Zero-Contact OOD + 30-Batch Random-Sampled Evolution over 18 Train Tasks.

Design:
- Strict Held-out OOD (2 tasks, ZERO contact during evolution, never in snapshots/traces/state):
    1. CoreferenceResolutionWinograndeAccuracy (NLP commonsense reasoning, 1,267 items, 5.1 MB)
    2. U0MolecularPropertyPredictionQm9MeanAbsoluteError (Molecular ML, 198.1 MB, 3D array cols)
- Training Pool (remaining 18 official AIRS-Bench tasks):
    - 30 batches x 2 distinct tasks per batch = 60 training task runs (reproducible seed=1230).
    - Uses multi-epoch shuffled sampling with replacement across batches so every training task
      appears 3-4 times with varied batch partners, giving Librarian 30 full evolution cycles.
- Periodic Strict OOD Checkpoints:
    - Evaluates the 2 strict OOD tasks at B0, B5, B10, B15, B20, B25, B30 (`eval_every=5`).
- Post-Evolution Multi-Trial Strict OOD A/B:
    - Runs 3 independent strictly interleaved Bare (0 tools) vs Evolved final ToolStore trials
      on the 2 OOD tasks (6 Bare vs 6 Evolved = 12 runs) to reduce single-run variance.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from btls.batch import BatchConfig, BatchRunner, BatchTask, load_tasks_jsonl
from btls.store import ToolStore

OOD_TASK_NAMES: tuple[str, ...] = (
    "CoreferenceResolutionWinograndeAccuracy",
    "U0MolecularPropertyPredictionQm9MeanAbsoluteError",
)


def _load_api_key(explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    env_k = os.environ.get("BTLS_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if env_k:
        return env_k.strip()
    raise SystemExit("error: set BTLS_API_KEY or OPENAI_API_KEY (or pass --api-key)")


def _patch_verify_timeout(cmd: str | None, timeout_s: int) -> str | None:
    if not cmd:
        return cmd
    return re.sub(r"--timeout\s+\d+", f"--timeout {int(timeout_s)}", cmd)


def build_1230_split(
    all_tasks: list[BatchTask],
    *,
    num_batches: int = 30,
    batch_size: int = 2,
    seed: int = 1230,
    verify_timeout_s: int = 180,
) -> tuple[list[BatchTask], list[BatchTask], dict[str, Any]]:
    """Split 20 tasks into 2 strict OOD + 18 train pool, and sample `num_batches` random pairs."""
    ood_set = set(OOD_TASK_NAMES)
    ood_base: list[BatchTask] = []
    train_pool: list[BatchTask] = []
    for t in all_tasks:
        name = str((t.metadata or {}).get("airs_task_name") or "")
        t_patched = BatchTask(
            task_id=t.task_id,
            prompt=t.prompt,
            family=t.family,
            tier=t.tier,
            setup_cmd=t.setup_cmd,
            verify_cmd=_patch_verify_timeout(t.verify_cmd, verify_timeout_s),
            metadata=dict(t.metadata or {}),
        )
        if name in ood_set:
            ood_base.append(t_patched)
        else:
            train_pool.append(t_patched)

    assert len(ood_base) == 2, f"Expected 2 OOD tasks, got {len(ood_base)}"
    assert len(train_pool) == 18, f"Expected 18 train tasks, got {len(train_pool)}"

    # Balanced random sampling with replacement across batches (distinct within each batch):
    # Fill complete random shuffled epochs of all 18 train tasks, then randomly draw any remainder.
    rng = random.Random(seed)
    total_slots = num_batches * batch_size
    stream_base: list[BatchTask] = []
    while len(stream_base) < total_slots:
        epoch = list(train_pool)
        rng.shuffle(epoch)
        # Prevent adjacent duplicate across epoch boundary if batch_size==2
        if stream_base and len(stream_base) % batch_size == 1 and epoch[0].task_id == stream_base[-1].task_id:
            epoch[0], epoch[-1] = epoch[-1], epoch[0]
        stream_base.extend(epoch)
    stream_base = stream_base[:total_slots]

    # Verify every single batch has distinct tasks
    for off in range(0, total_slots, batch_size):
        chunk = stream_base[off : off + batch_size]
        assert len({c.task_id for c in chunk}) == len(chunk), f"Duplicate inside batch {off // batch_size + 1}"

    train_stream: list[BatchTask] = []
    schedule_rows: list[dict[str, Any]] = []
    occ_counter: Counter[str] = Counter()
    for idx, base_t in enumerate(stream_base):
        bnum = idx // batch_size + 1
        slot = idx % batch_size + 1
        occ_counter[base_t.task_id] += 1
        occ = occ_counter[base_t.task_id]
        run_tid = f"b{bnum:02d}_s{slot}_{base_t.task_id}"
        meta = dict(base_t.metadata)
        meta["base_task_id"] = base_t.task_id
        meta["occurrence"] = occ
        meta["scheduled_batch"] = bnum
        train_stream.append(
            BatchTask(
                task_id=run_tid,
                prompt=base_t.prompt,
                family=base_t.family,
                tier=bnum,
                setup_cmd=base_t.setup_cmd,
                verify_cmd=base_t.verify_cmd,
                metadata=meta,
            )
        )
        schedule_rows.append(
            {
                "batch": bnum,
                "slot": slot,
                "run_task_id": run_tid,
                "base_task_id": base_t.task_id,
                "airs_task_name": meta.get("airs_task_name"),
                "family": base_t.family,
                "occurrence": occ,
            }
        )

    manifest = {
        "experiment": "btls_1230",
        "seed": seed,
        "num_batches": num_batches,
        "batch_size": batch_size,
        "total_train_runs": len(train_stream),
        "ood_tasks": [
            {
                "task_id": t.task_id,
                "airs_task_name": t.metadata.get("airs_task_name"),
                "family": t.family,
                "metric": t.metadata.get("metric"),
                "sota": t.metadata.get("sota"),
            }
            for t in ood_base
        ],
        "train_pool_counts": {t.task_id: occ_counter[t.task_id] for t in train_pool},
        "schedule": schedule_rows,
    }
    return train_stream, ood_base, manifest


def run_paired_ood_ab(
    *,
    store_dir: Path,
    ood_tasks: list[BatchTask],
    cfg_kwargs: dict[str, Any],
    trials: int,
    out_path: Path,
) -> dict[str, Any]:
    """Strictly interleaved multi-trial Bare vs Evolved A/B on the 2 held-out OOD tasks."""
    evolved_store = ToolStore(store_dir)
    partial_path = out_path.with_suffix(".partial.jsonl")

    # Keyed by (arm, trial_idx, task_id)
    results: dict[str, dict[str, dict[str, Any]]] = {"bare": {}, "evolved": {}}
    if partial_path.is_file():
        for line in partial_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if rec.get("arm") in results and rec.get("key"):
                    results[rec["arm"]][rec["key"]] = rec["row"]
            except Exception:
                continue

    with tempfile.TemporaryDirectory(prefix="btls_1230_bare_") as bare_tmp:
        bare_store = ToolStore(Path(bare_tmp))
        bare_runner = BatchRunner(BatchConfig(store_dir=bare_store.root, **cfg_kwargs))
        evo_runner = BatchRunner(BatchConfig(store_dir=evolved_store.root, **cfg_kwargs))

        jobs: list[tuple[str, int, str, BatchTask]] = []
        for tr in range(1, trials + 1):
            for t in ood_tasks:
                key = f"t{tr}_{t.task_id}"
                if key not in results["bare"]:
                    jobs.append(("bare", tr, key, t))
                if key not in results["evolved"]:
                    jobs.append(("evolved", tr, key, t))

        def _exec(arm: str, tr: int, key: str, task: BatchTask) -> tuple[str, int, str, dict[str, Any]]:
            if arm == "bare":
                row = bare_runner._run_one_task(task, store=bare_store, is_heldout=True)
            else:
                row = evo_runner._run_one_task(task, store=evolved_store, is_heldout=True)
            row["trial"] = tr
            row["key"] = key
            return arm, tr, key, row

        conc = int(cfg_kwargs.get("concurrency", 2))
        print(
            f"\n=== Paired Interleaved Multi-Trial Strict OOD A/B ({trials} trials x {len(ood_tasks)} OOD = "
            f"{trials * len(ood_tasks) * 2} runs, pending={len(jobs)}) ===",
            flush=True,
        )
        if jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(_exec, arm, tr, key, t) for arm, tr, key, t in jobs]
                done = 0
                for fut in concurrent.futures.as_completed(futs):
                    arm, tr, key, row = fut.result()
                    results[arm][key] = row
                    done += 1
                    with open(partial_path, "a", encoding="utf-8") as fh:
                        fh.write(
                            json.dumps({"arm": arm, "trial": tr, "key": key, "row": row}, ensure_ascii=False) + "\n"
                        )
                    tot_tok = (
                        int(row.get("input_tokens") or 0)
                        + int(row.get("output_tokens") or 0)
                        + int(row.get("llm_ops_input_tokens") or 0)
                        + int(row.get("llm_ops_output_tokens") or 0)
                    )
                    print(
                        f"  [{done:2d}/{len(jobs)}] [{arm:<7} r{tr}] {row['task_id']:<48} "
                        f"valid={str(row['passed']):<5} ns={row['score']:.4f} turns={row['turns']:>2} "
                        f"time={row['elapsed_s']:>5.1f}s tok={tot_tok/1e3:>6.1f}k llm={row.get('llm_ops_count', 0):>4} "
                        f"cost=${row['cost_usd']:.4f} tools={row['tools_used']}",
                        flush=True,
                    )

    paired = []
    for tr in range(1, trials + 1):
        for t in ood_tasks:
            key = f"t{tr}_{t.task_id}"
            paired.append(
                {
                    "trial": tr,
                    "key": key,
                    "task_id": t.task_id,
                    "family": t.family,
                    "metadata": t.metadata,
                    "bare": results["bare"][key],
                    "evolved": results["evolved"][key],
                }
            )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(rows))
        ag_in = sum(int(r.get("input_tokens") or 0) for r in rows)
        ag_ca = sum(int(r.get("cached_input_tokens") or 0) for r in rows)
        ag_out = sum(int(r.get("output_tokens") or 0) for r in rows)
        lo_in = sum(int(r.get("llm_ops_input_tokens") or 0) for r in rows)
        lo_ca = sum(int(r.get("llm_ops_cached_input_tokens") or 0) for r in rows)
        lo_out = sum(int(r.get("llm_ops_output_tokens") or 0) for r in rows)
        tot_cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        tot_s = sum(float(r.get("elapsed_s") or 0.0) for r in rows)
        return {
            "n": len(rows),
            "valid_rate": round(sum(1 for r in rows if r.get("passed")) / n, 4),
            "mean_normalized_score": round(sum(float(r.get("score") or 0.0) for r in rows) / n, 4),
            "tool_adoption_rate": round(sum(1 for r in rows if int(r.get("tool_direct_calls") or 0) > 0) / n, 4),
            "mean_turns": round(sum(int(r.get("turns") or 0) for r in rows) / n, 2),
            "mean_elapsed_s": round(tot_s / n, 2),
            "total_elapsed_s": round(tot_s, 2),
            "total_agent_tokens": ag_in + ag_out,
            "mean_agent_tokens": round((ag_in + ag_out) / n, 1),
            "total_agent_cached_tokens": ag_ca,
            "total_llm_ops_count": sum(int(r.get("llm_ops_count") or 0) for r in rows),
            "total_llm_ops_tokens": lo_in + lo_out,
            "total_llm_ops_cached_tokens": lo_ca,
            "total_all_tokens": ag_in + ag_out + lo_in + lo_out,
            "mean_all_tokens": round((ag_in + ag_out + lo_in + lo_out) / n, 1),
            "total_llm_ops_cost_usd": round(sum(float(r.get("llm_ops_cost_usd") or 0.0) for r in rows), 6),
            "mean_cost_usd": round(tot_cost / n, 6),
            "total_cost_usd": round(tot_cost, 6),
        }

    by_task = {}
    for t in ood_tasks:
        sub_b = [p["bare"] for p in paired if p["task_id"] == t.task_id]
        sub_e = [p["evolved"] for p in paired if p["task_id"] == t.task_id]
        by_task[t.task_id] = {"bare": _agg(sub_b), "evolved": _agg(sub_e)}

    report = {
        "store": str(store_dir),
        "model": cfg_kwargs["model"],
        "trials": trials,
        "n_ood_tasks": len(ood_tasks),
        "n_paired_runs": len(paired),
        "bare": _agg([p["bare"] for p in paired]),
        "evolved": _agg([p["evolved"] for p in paired]),
        "by_task": by_task,
        "paired": paired,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== PAIRED STRICT OOD A/B SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "paired"}, indent=2), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--airs-dir", default=str(REPO_ROOT / "output" / "airs_bench"))
    ap.add_argument("--store", default=str(REPO_ROOT / "output" / "airs_bench" / "store_airs1230"))
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--librarian-model", default=None)
    ap.add_argument("--api-base", default=os.environ.get("BTLS_API_BASE", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--python", default=str(REPO_ROOT / ".venv-mle" / "bin" / "python"))
    ap.add_argument("--num-batches", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1230)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--ood-ab-trials", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--max-time", type=float, default=600.0)
    ap.add_argument("--cmd-timeout", type=int, default=300)
    ap.add_argument("--verify-timeout", type=int, default=180)
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--max-cost", type=float, default=0.80)
    ap.add_argument("--max-tools", type=int, default=18)
    ap.add_argument("--max-changes", type=int, default=6)
    ap.add_argument("--max-composition-depth", type=int, default=4)
    ap.add_argument("--max-llm-depth", type=int, default=3)
    ap.add_argument("--max-tool-lines", type=int, default=500)
    ap.add_argument("--test-timeout", type=int, default=90)
    ap.add_argument("--max-snapshots", type=int, default=24)
    ap.add_argument("--librarian-max-turns", type=int, default=40)
    ap.add_argument("--librarian-max-time", type=float, default=420.0)
    ap.add_argument("--librarian-max-cost", type=float, default=0.50)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--run-ood-ab", action="store_true")
    ap.add_argument("--ab-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    airs_dir = Path(args.airs_dir).resolve()
    store_dir = Path(args.store).resolve()
    all_tasks = load_tasks_jsonl(airs_dir / "tasks_all20.jsonl")
    train_stream, ood_tasks, manifest = build_1230_split(
        all_tasks,
        num_batches=args.num_batches,
        batch_size=args.batch_size,
        seed=args.seed,
        verify_timeout_s=args.verify_timeout,
    )

    if args.dry_run:
        print(json.dumps({k: v for k, v in manifest.items() if k != "schedule"}, indent=2, ensure_ascii=False))
        print("\nFirst 10 batches:")
        for b in range(1, min(11, args.num_batches + 1)):
            row = [r for r in manifest["schedule"] if r["batch"] == b]
            print(f"  B{b:02d}: " + " + ".join(f"{r['base_task_id'][:22]}(#{r['occurrence']})" for r in row))
        return 0

    api_key = _load_api_key(args.api_key)
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "manifest_1230.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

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

    if not args.ab_only:
        print(
            f"Launching btls实验1230: train_runs={len(train_stream)} ({args.num_batches} batches x {args.batch_size} "
            f"sampled from 18 train tasks, seed={args.seed}), strict_ood={len(ood_tasks)} "
            f"({[t.metadata.get('airs_task_name') for t in ood_tasks]}), eval_every={args.eval_every}, "
            f"gpus={gpu_ids}, model={args.model}, max_changes={args.max_changes}, max_llm_depth={args.max_llm_depth}",
            flush=True,
        )
        t0 = time.time()
        summary = BatchRunner(BatchConfig(store_dir=store_dir, **shared_kwargs)).run(
            train_stream, heldout_tasks=ood_tasks
        )
        elapsed_h = (time.time() - t0) / 3600.0
        # Re-save manifest in case --fresh recreated store_dir
        (store_dir / "manifest_1230.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (store_dir / "batch_summary.json").write_text(
            json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"\n1230 Evolution finished in {elapsed_h:.2f}h: "
            f"valid={summary.pass_rate*100:.1f}% mean_ns={summary.mean_score:.4f} "
            f"active_tools={summary.active_tools} "
            f"solver_cost=${summary.solver_cost_usd:.4f} lib_cost=${summary.librarian_cost_usd:.4f}",
            flush=True,
        )

    if args.run_ood_ab or args.ab_only:
        ab_kwargs = dict(shared_kwargs)
        ab_kwargs["eval_every"] = 0
        ab_kwargs["eval_final"] = False
        ab_kwargs["fresh"] = False
        run_paired_ood_ab(
            store_dir=store_dir,
            ood_tasks=ood_tasks,
            cfg_kwargs=ab_kwargs,
            trials=args.ood_ab_trials,
            out_path=store_dir / "ab_ood2_x3.json",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
