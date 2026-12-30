"""O2Flow Phase 1 CLI entrypoint."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import yaml

from o2flow.bank import ExperienceBank
from o2flow.benchmarks import load_split, prepare_flowbank_math
from o2flow.llm import LLMClient, LLMConfig
from o2flow.offline import (
    CuraFlowConfig,
    DiverseFlowConfig,
    evaluate_workflow_on_items,
    run_curaflow,
    run_diverse_flow,
)
from o2flow.online import RouterConfig, evaluate_router_on_split, train_and_save_routers


def _load_cfg(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _make_llm(section: dict[str, Any]) -> LLMClient:
    return LLMClient(
        LLMConfig(
            model=str(section["model"]),
            provider=str(section.get("provider", "openai-chat")),
            api_base=str(section.get("api_base", "https://sub2api.xinzhu-ai.com.cn/v1")),
            auth=str(section.get("auth", "api_key")),
            api_key_env=str(section.get("api_key_env", "DEEPSEEK_API_KEY")),
            api_key_file=str(section.get("api_key_file", "~/.freehand/sub2api.key")),
            temperature=section.get("temperature", 0.0),
            max_tokens=int(section.get("max_tokens", 2048)),
            reasoning_effort=section.get("reasoning_effort"),
            extra_body=dict(section.get("extra_body") or {}),
            timeout_s=float(section.get("timeout_s", 120.0)),
            max_concurrency=int(section.get("max_concurrency", 16)),
            max_retries=int(section.get("max_retries", 4)),
        )
    )


async def _cmd_eval_test(cfg: dict[str, Any], bank: ExperienceBank) -> dict[str, Any]:
    data_dir = Path(cfg["dataset"]["data_dir"])
    test_items = load_split(data_dir / "math_test.jsonl")
    manifest = bank.load_manifest()
    active_wfs: list[str] = list(manifest.get("active_workflows") or [])
    best_single = str(manifest.get("best_single_workflow") or "")

    # Evaluate active portfolio + wf_000 (seed) + best_single (if not already in active)
    target_wfs: list[str] = []
    for wid in ["wf_000", best_single] + active_wfs:
        if wid and wid not in target_wfs and (bank.wf_dir(wid) / "workflow.py").is_file():
            target_wfs.append(wid)

    df_existing = bank.load_eval_matrix()
    df_test_existing = df_existing[df_existing["split"] == "test"] if not df_existing.empty else df_existing
    exec_llm = _make_llm(cfg["executor_llm"])
    allowed_tools = tuple(cfg["diverse_flow"]["allowed_tools"])
    concurrency = int(cfg["diverse_flow"].get("eval_concurrency", 16))
    timeout_s = float(cfg["diverse_flow"].get("query_timeout_s", 150.0))
    max_calls = int(cfg["diverse_flow"].get("max_tool_calls", 24))

    try:
        for wid in target_wfs:
            done_qids = set()
            if not df_test_existing.empty:
                done_qids = set(df_test_existing[df_test_existing["wf_id"] == wid]["query_id"].astype(str).tolist())
            todo = [it for it in test_items if it.query_id not in done_qids]
            if not todo:
                print(f"[EvalTest] {wid} already evaluated on all {len(test_items)} test items (skip).", flush=True)
                continue
            print(f"[EvalTest] Evaluating {wid} on {len(todo)}/{len(test_items)} test items...", flush=True)
            rows = await evaluate_workflow_on_items(
                bank.wf_dir(wid) / "workflow.py",
                wid,
                todo,
                exec_llm,
                split="test",
                allowed_tools=allowed_tools,
                concurrency=concurrency,
                query_timeout_s=timeout_s,
                max_calls=max_calls,
            )
            bank.append_eval_rows(rows)
            acc = sum(r["score"] for r in rows) / max(1, len(rows))
            cost = sum(r["cost_usd"] for r in rows)
            print(f"[EvalTest] {wid} done: acc={acc:.4f} | total_cost=${cost:.4f}", flush=True)
    finally:
        await exec_llm.close()

    lam_grid = list(cfg["router"].get("lambda_grid", [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]))
    report = evaluate_router_on_split(bank, test_items, split="test", lambda_grid=lam_grid)
    report["test_executor_usage_this_run"] = exec_llm.tracker.summary()
    (bank.router_dir / "eval_test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return report


async def _cmd_offline(cfg: dict[str, Any], bank: ExperienceBank) -> dict[str, Any]:
    data_dir = Path(cfg["dataset"]["data_dir"])
    train_items = load_split(data_dir / "math_train.jsonl")
    opt_llm = _make_llm(cfg["optimizer_llm"])
    exec_llm = _make_llm(cfg["executor_llm"])
    df_cfg_raw = cfg["diverse_flow"]
    df_cfg = DiverseFlowConfig(
        total_rounds=int(df_cfg_raw.get("total_rounds", 30)),
        warmup_rounds=int(df_cfg_raw.get("warmup_rounds", 7)),
        allowed_tools=tuple(df_cfg_raw["allowed_tools"]),
        eval_concurrency=int(df_cfg_raw.get("eval_concurrency", 16)),
        smoke_size=int(df_cfg_raw.get("smoke_size", 3)),
        query_timeout_s=float(df_cfg_raw.get("query_timeout_s", 150.0)),
        max_tool_calls=int(df_cfg_raw.get("max_tool_calls", 24)),
        max_gen_retries=int(df_cfg_raw.get("max_gen_retries", 2)),
        seed=int(df_cfg_raw.get("seed", 42)),
        anti_memorization=bool(df_cfg_raw.get("anti_memorization", False)),
        abstract_failures=bool(df_cfg_raw.get("abstract_failures", False)),
        pareto_mode=bool(df_cfg_raw.get("pareto_mode", False)),
        cost_frontier_ratio=float(df_cfg_raw.get("cost_frontier_ratio", 0.40)),
        pareto_lambdas=tuple(df_cfg_raw.get("pareto_lambdas", (0.0, 0.15, 0.5, 1.0, 2.0))),
    )
    try:
        summary = await run_diverse_flow(bank, train_items, opt_llm, exec_llm, df_cfg)
    finally:
        await opt_llm.close()
        await exec_llm.close()
    print("[Offline] Summary:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def _cmd_curate(cfg: dict[str, Any], bank: ExperienceBank) -> dict[str, Any]:
    data_dir = Path(cfg["dataset"]["data_dir"])
    train_items = load_split(data_dir / "math_train.jsonl")
    cf_raw = cfg["curaflow"]
    cf_cfg = CuraFlowConfig(
        mode=str(cf_raw.get("mode", "coverage")),
        tau=float(cf_raw.get("tau", 0.96)),
        tau_pareto=float(cf_raw.get("tau_pareto", 0.975)),
        min_k=int(cf_raw.get("min_k", 2)),
        max_k=int(cf_raw.get("max_k", 8)),
        fixed_k=cf_raw.get("fixed_k"),
        pareto_lambdas=tuple(cf_raw.get("pareto_lambdas", (0.0, 0.15, 0.5, 1.0, 2.0))),
        routability_weight=float(cf_raw.get("routability_weight", 0.20)),
        embedding_model=str(cfg["router"].get("embedding_model", "BAAI/bge-base-en-v1.5")),
        seed=int(cf_raw.get("seed", 42)),
    )
    res = run_curaflow(bank, cf_cfg, train_items=train_items)
    print("[CuraFlow] Result:", json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    return res


def _cmd_train_router(cfg: dict[str, Any], bank: ExperienceBank) -> dict[str, Any]:
    data_dir = Path(cfg["dataset"]["data_dir"])
    train_items = load_split(data_dir / "math_train.jsonl")
    r_raw = cfg["router"]
    r_cfg = RouterConfig(
        embedding_model=str(r_raw.get("embedding_model", "BAAI/bge-base-en-v1.5")),
        hidden_dim=int(r_raw.get("hidden_dim", 128)),
        dropout=float(r_raw.get("dropout", 0.25)),
        n_folds=int(r_raw.get("n_folds", 5)),
        epochs=int(r_raw.get("epochs", 160)),
        lr=float(r_raw.get("lr", 2e-3)),
        weight_decay=float(r_raw.get("weight_decay", 1e-3)),
        beta_cost=float(r_raw.get("beta_cost", 0.25)),
        beta_rank=float(r_raw.get("beta_rank", 0.50)),
        gnn_knn=int(r_raw.get("gnn_knn", 12)),
        lambda_grid=list(r_raw.get("lambda_grid", [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])),
        seed=int(r_raw.get("seed", 42)),
    )
    cal = train_and_save_routers(bank, train_items, r_cfg)
    print("[TrainRouter] OOF Summary:", json.dumps(cal, indent=2, ensure_ascii=False), flush=True)
    return cal


def main() -> None:
    parser = argparse.ArgumentParser(description="O2Flow Phase 1 Runner")
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument(
        "command",
        choices=["prepare-data", "offline", "curate", "train-router", "eval-test", "run-all"],
        help="Pipeline stage to execute",
    )
    args = parser.parse_args()
    cfg = _load_cfg(args.config)
    bank = ExperienceBank(cfg["bank"]["root_dir"], cfg["bank"]["benchmark"])

    if args.command == "prepare-data":
        ds = cfg["dataset"]
        meta = prepare_flowbank_math(
            ds["data_dir"],
            train_size=int(ds.get("train_size", 119)),
            seed=int(ds.get("seed", 42)),
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if args.command == "offline":
        asyncio.run(_cmd_offline(cfg, bank))
    elif args.command == "curate":
        _cmd_curate(cfg, bank)
    elif args.command == "train-router":
        _cmd_train_router(cfg, bank)
    elif args.command == "eval-test":
        asyncio.run(_cmd_eval_test(cfg, bank))
    elif args.command == "run-all":
        ds = cfg["dataset"]
        data_dir = Path(ds["data_dir"])
        if not (data_dir / "math_train.jsonl").is_file() or not (data_dir / "math_test.jsonl").is_file():
            meta = prepare_flowbank_math(
                data_dir,
                train_size=int(ds.get("train_size", 119)),
                seed=int(ds.get("seed", 42)),
            )
            print("[PrepareData]", json.dumps(meta, ensure_ascii=False), flush=True)
        asyncio.run(_cmd_offline(cfg, bank))
        _cmd_curate(cfg, bank)
        _cmd_train_router(cfg, bank)
        asyncio.run(_cmd_eval_test(cfg, bank))


if __name__ == "__main__":
    main()
