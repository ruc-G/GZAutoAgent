"""Safe dynamic workflow loader and async parallel benchmark evaluator."""
from __future__ import annotations

import asyncio
import importlib.util
import time
from pathlib import Path
from typing import Any

from o2flow.benchmarks import MathItem, grade_math
from o2flow.llm import LLMClient
from o2flow.tools import DEFAULT_MATH_TOOLS, ToolBox


def load_workflow_class(workflow_path: str | Path) -> type:
    """Dynamically import `Workflow` class from a workflow.py file."""
    p = Path(workflow_path).expanduser().resolve()
    mod_name = f"o2flow_wf_{p.parent.name}_{int(time.time() * 1000)}"
    spec = importlib.util.spec_from_file_location(mod_name, str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load workflow spec from {p}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wf_cls = getattr(module, "Workflow", None)
    if wf_cls is None:
        raise AttributeError(f"`Workflow` class not found in {p}")
    return wf_cls


async def run_single_query(
    wf_cls: type,
    wf_id: str,
    item: MathItem,
    llm: LLMClient,
    *,
    split: str,
    allowed_tools: tuple[str, ...] | list[str] = DEFAULT_MATH_TOOLS,
    query_timeout_s: float = 150.0,
    max_calls: int = 24,
) -> dict[str, Any]:
    """Execute one workflow on one MATH item with timeout, grading, and telemetry."""
    toolbox = ToolBox(llm, allowed_tools=allowed_tools, max_calls=max_calls)
    t0 = time.monotonic()
    raw_output = ""
    status = "ok"
    err_msg = ""

    try:
        wf = wf_cls(toolbox)
        res = await asyncio.wait_for(wf(item.problem), timeout=query_timeout_s)
        if isinstance(res, tuple) and len(res) >= 1:
            raw_output = str(res[0] or "")
        elif isinstance(res, dict):
            raw_output = str(res.get("response") or res.get("answer") or res.get("output") or "")
        else:
            raw_output = str(res or "")
    except asyncio.TimeoutError:
        status = "timeout"
        err_msg = f"Workflow timed out after {query_timeout_s}s"
    except Exception as exc:
        status = "error"
        err_msg = f"{type(exc).__name__}: {str(exc)[:300]}"

    latency = round(time.monotonic() - t0, 3)
    score, pred_ans = grade_math(raw_output, item.gold_answer) if raw_output else (0.0, "")

    return {
        "query_id": item.query_id,
        "wf_id": wf_id,
        "split": split,
        "score": float(score),
        "cost_usd": float(toolbox.stats.total_cost_usd),
        "latency_s": latency,
        "tool_calls": int(toolbox.stats.total_calls),
        "pred_answer": pred_ans[:200],
        "gold_answer": item.gold_answer[:200],
        "raw_preview": raw_output[:400],
        "status": status,
        "error": err_msg,
    }


async def evaluate_workflow_on_items(
    workflow_path: str | Path,
    wf_id: str,
    items: list[MathItem],
    llm: LLMClient,
    *,
    split: str = "train",
    allowed_tools: tuple[str, ...] | list[str] = DEFAULT_MATH_TOOLS,
    concurrency: int = 16,
    query_timeout_s: float = 150.0,
    max_calls: int = 24,
) -> list[dict[str, Any]]:
    """Evaluate a workflow across a list of items concurrently."""
    wf_cls = load_workflow_class(workflow_path)
    sem = asyncio.Semaphore(max(1, int(concurrency)))
    t0 = time.monotonic()
    total = len(items)
    done = 0
    ok_sum = 0.0
    err_cnt = 0
    step = 40 if total >= 100 else (20 if total >= 40 else total + 1)

    async def _worker(it: MathItem) -> dict[str, Any]:
        nonlocal done, ok_sum, err_cnt
        async with sem:
            row = await run_single_query(
                wf_cls,
                wf_id,
                it,
                llm,
                split=split,
                allowed_tools=allowed_tools,
                query_timeout_s=query_timeout_s,
                max_calls=max_calls,
            )
            done += 1
            ok_sum += float(row["score"])
            if row["status"] != "ok":
                err_cnt += 1
            if done % step == 0 or done == total:
                if total > 5:
                    print(
                        f"  [Eval] {wf_id} ({split}): {done}/{total} | "
                        f"acc={ok_sum/done:.4f} | errs={err_cnt} | {time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
            return row

    tasks = [asyncio.create_task(_worker(it)) for it in items]
    return await asyncio.gather(*tasks)
