"""DiverseFlow & O2Flow Phase 1.5 ParetoDiverseFlow: Offline LLM-MCTS Workflow Discovery Engine.

Supports both:
  1. Phase 1 FlowBank Baseline (`pareto_mode=False`, `anti_memorization=False`, `abstract_failures=False`)
  2. Phase 1.5 O2Flow Offline Innovations (`pareto_mode=True`, `anti_memorization=True`, `abstract_failures=True`):
     - Abstract Failure Diagnosis: sanitizes training failures into generalized mathematical skeletons
       and failure-mode categories so the Optimizer LLM cannot copy/memorize training problem constants.
     - 0-Token Anti-Memorization Gate: rejects any candidate workflow leaking training equations/constants.
     - Dual-Frontier Pareto Search: alternates between
         * Accuracy-Frontier rounds (targeting unsolved / rarely-solved hard queries via w_q = 1/(1+cov(q)))
         * Cost-Efficiency-Frontier rounds (targeting solved-but-expensive queries via min-solve-cost frontier
           c*_min(q), steering the Optimizer to build lean 1-3 tool-call fast-path specialists).
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from o2flow.bank import ExperienceBank, validate_workflow_code
from o2flow.benchmarks import MathItem
from o2flow.llm import LLMClient
from o2flow.offline.runner import evaluate_workflow_on_items
from o2flow.tools import DEFAULT_MATH_TOOLS, render_tools_prompt

SEED_WORKFLOW_CODE = '''"""Seed workflow wf_000: Direct single-step math solving via `self.tools.custom`."""
from o2flow.tools import ToolBox


class Workflow:
    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools

    async def __call__(self, problem: str) -> str:
        res = await self.tools.custom(
            input=problem,
            instruction=(
                "Solve this mathematics problem step by step. "
                "Show your reasoning clearly and write the final answer inside \\\\boxed{...}."
            ),
        )
        return res["response"]
'''

OPTIMIZER_SYSTEM_PROMPT = (
    "You are an expert automated agentic workflow architect. "
    "Always reply with a brief <modification>...</modification> block followed by a complete, "
    "valid ASCII-only Python 3 implementation inside <code>...</code> tags. "
    "Never use unicode smart quotes, en-dashes, em-dashes, or arrows outside ASCII. "
    "Never hardcode constants, coordinates, or equations from specific training problems."
)


@dataclass
class DiverseFlowConfig:
    total_rounds: int = 30
    warmup_rounds: int = 7
    allowed_tools: tuple[str, ...] = DEFAULT_MATH_TOOLS
    eval_concurrency: int = 8
    smoke_size: int = 3
    query_timeout_s: float = 240.0
    max_tool_calls: int = 16
    max_gen_retries: int = 3
    seed: int = 42
    # Phase 1.5 Offline-O Innovation toggles
    anti_memorization: bool = False
    abstract_failures: bool = False
    pareto_mode: bool = False
    cost_frontier_ratio: float = 0.40  # fraction of Phase B rounds dedicated to cost-efficiency frontier
    pareto_lambdas: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0, 2.0)


def _extract_code_and_summary(raw_text: str) -> tuple[str, str]:
    """Parse optimizer LLM response into (workflow_python_code, mutation_summary)."""
    text = raw_text.strip()
    summary = ""
    m_mod = re.findall(r"<modification>(.*?)</modification>", text, flags=re.DOTALL | re.IGNORECASE)
    if m_mod:
        summary = m_mod[-1].strip()

    candidates: list[str] = []
    for block in re.findall(r"<code>(.*?)</code>", text, flags=re.DOTALL | re.IGNORECASE):
        fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", block, flags=re.DOTALL | re.IGNORECASE)
        candidates.append((fenced[-1] if fenced else block).strip())
    for block in re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(block.strip())

    # Prefer the last extracted block that actually defines `class Workflow`
    for cand in reversed(candidates):
        if "class Workflow" in cand:
            if not summary:
                summary = text.split("```")[0].strip()[:300]
            return cand, summary
    if candidates:
        return candidates[-1], summary
    # Fallback: strip prose before first import/from/class
    m_start = re.search(r"^(?:from\s+\S+\s+import|import\s+\S+|class\s+Workflow)", text, flags=re.M)
    if m_start:
        return text[m_start.start() :].strip(), summary
    return text, summary


def abstract_problem_text(problem: str) -> str:
    """Replace concrete problem numbers/coordinates with placeholders while preserving math structure."""
    s = str(problem or "").strip()
    # Replace coordinate pairs like (7, -2) or (4,3)
    s = re.sub(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?)?\s*\)", "<COORD>", s)
    # Replace \frac{num}{den} with numeric constants
    s = re.sub(r"\\d?frac\{\s*-?\d+\s*\}\{\s*-?\d+\s*\}", "<FRAC>", s)
    # Replace numeric coefficients attached to variables like 7x, -12x, 3y
    s = re.sub(r"(?<![a-zA-Z])(-?\d+)([a-zA-Z])\b", r"<K>\2", s)
    # Replace standalone integers >= 2 or negative integers (keep 0, 1, 90, 180, 360)
    def _mask_num(m: re.Match) -> str:
        tok = m.group(0)
        if tok in ("0", "1", "90", "180", "360"):
            return tok
        return "<N>"

    s = re.sub(r"(?<![a-zA-Z_\\])-?\d+(?:\.\d+)?", _mask_num, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:360]


def diagnose_failure_mode(row: dict[str, Any], problem: str) -> str:
    """Deterministic coarse failure taxonomy for abstract diagnostic feedback."""
    status = str(row.get("status") or "ok")
    if status == "timeout":
        return "timeout_too_slow_or_heavy"
    if status == "error":
        return "runtime_error"
    pred = str(row.get("pred_answer") or "").strip()
    gold = str(row.get("gold_answer") or "").strip()
    if not pred:
        return "empty_or_missing_boxed_answer"
    p_low = (problem or "").lower()
    if "pmatrix" in gold or "pmatrix" in p_low or "vector" in p_low:
        return "vector_or_matrix_format_or_sign"
    if any(k in p_low for k in ("tan", "cot", "sin", "cos", "arccos", "arcsin", "arctan")):
        return "trig_domain_or_extraneous_root"
    if "," in gold and "," not in pred:
        return "missing_multiple_solutions"
    if "," in pred and "," not in gold:
        return "unfiltered_extraneous_solution"
    if any(k in p_low for k in ("triangle", "circle", "arc", "angle", "bisector", "area")):
        return "geometry_setup_or_branch"
    return "reasoning_or_arithmetic_error"


def compute_pool_pareto_au(
    score_map: dict[str, dict[str, float]],
    cost_map: dict[str, dict[str, float]],
    qids: list[str],
    lambdas: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0, 2.0),
) -> tuple[float, dict[str, float]]:
    """Return (mean_pareto_utility_across_lambdas, per_query_min_solve_cost)."""
    wids = [w for w in score_map if score_map[w]]
    if not wids or not qids:
        return 0.0, {q: 1.0 for q in qids}
    S = np.array([[score_map[w].get(q, 0.0) for w in wids] for q in qids], dtype=np.float64)
    C = np.array([[cost_map[w].get(q, 0.0) for w in wids] for q in qids], dtype=np.float64)
    c_scale = float(max(np.percentile(C, 95), 1e-6))
    C_norm = np.clip(C / c_scale, 0.0, 5.0)

    vals = [float((S - lam * C_norm).max(axis=1).mean()) for lam in lambdas]
    au_pareto = float(np.mean(vals))

    # Per-query minimum cost among workflows that solved query q (high penalty if unsolved)
    min_solve: dict[str, float] = {}
    pen_cost = float(max(C.max(), 0.005)) * 1.5
    for i, q in enumerate(qids):
        solved_costs = C[i, S[i] >= 0.5]
        min_solve[q] = float(solved_costs.min()) if solved_costs.size > 0 else pen_cost
    return au_pareto, min_solve


def _select_parent(
    candidates: list[dict[str, Any]],
    score_matrix: dict[str, dict[str, float]],
    cost_matrix: dict[str, dict[str, float]],
    query_weights: dict[str, float],
    phase: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Select parent workflow based on phase: warmup, acc_frontier, or cost_frontier."""
    if len(candidates) == 1:
        return candidates[0]

    # Compute cost normalization for cost_frontier scoring
    all_avg_costs = [float(c.get("metrics", {}).get("avg_cost_usd", 0.002)) for c in candidates]
    c_scale = max(float(np.percentile(all_avg_costs, 90)), 1e-5)

    scored: list[tuple[float, dict[str, Any]]] = []
    for c in candidates:
        wf_id = c["wf_id"]
        qmap = score_matrix.get(wf_id, {})
        if phase == "warmup":
            val = float(c.get("metrics", {}).get("val_score", 0.0))
        elif phase == "cost_frontier":
            # Favor compact, low-cost workflows that still achieve strong accuracy on weighted queries
            w_sum = sum(query_weights.values()) or 1.0
            w_acc = sum(query_weights.get(qid, 0.0) * float(sc) for qid, sc in qmap.items()) / w_sum
            avg_c = float(c.get("metrics", {}).get("avg_cost_usd", c_scale))
            val = w_acc - 0.35 * (avg_c / c_scale)
        else:
            # Complementarity / accuracy frontier: weighted accuracy on under-covered queries
            w_sum = sum(query_weights.values()) or 1.0
            val = sum(query_weights.get(qid, 0.0) * float(sc) for qid, sc in qmap.items()) / w_sum
        scored.append((val, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    n = len(scored)
    vals = np.array([x[0] for x in scored], dtype=np.float64)
    shifted = (vals - vals.max()) / 0.08
    exps = np.exp(np.clip(shifted, -30, 0))
    soft = exps / exps.sum()
    probs = 0.2 * (1.0 / n) + 0.8 * soft
    r = rng.random()
    cum = 0.0
    for p, (_, cand) in zip(probs, scored):
        cum += float(p)
        if r <= cum:
            return cand
    return scored[0][1]


def _build_optimizer_prompt(
    *,
    round_idx: int,
    total_rounds: int,
    phase: str,
    parent_meta: dict[str, Any],
    parent_code: str,
    tree_history: list[dict[str, Any]],
    focus_cases: list[dict[str, Any]],
    pool_stats: dict[str, Any],
    allowed_tools: tuple[str, ...],
    abstract_failures: bool,
    anti_memorization: bool,
) -> str:
    tools_doc = render_tools_prompt(allowed_tools)

    parent_id = parent_meta["wf_id"]
    parent_exps = [e for e in tree_history if e.get("parent_id") == parent_id][-6:]
    recent_exps = tree_history[-8:]
    exp_lines: list[str] = []
    if parent_exps:
        exp_lines.append(f"Previous mutations from parent `{parent_id}`:")
        for e in parent_exps:
            exp_lines.append(
                f"  - {e.get('child_id')}: score={e.get('child_score', 0):.4f} "
                f"(delta={e.get('delta_score', 0):+.4f}, cost=${e.get('child_cost', 0):.5f}) | "
                f"{str(e.get('modification') or '')[:150]}"
            )
    if recent_exps:
        exp_lines.append("Recent search trajectory across the pool:")
        for e in recent_exps:
            exp_lines.append(
                f"  - Round {e.get('round')} ({e.get('phase')}): {e.get('parent_id')} -> {e.get('child_id')} | "
                f"val={e.get('child_score', 0):.4f} | cost=${e.get('child_cost', 0):.5f} | "
                f"oracle={e.get('pool_oracle_cov', 0):.4f} | pareto={e.get('pool_au_pareto', 0):.4f} | "
                f"{str(e.get('modification') or '')[:100]}"
            )
    exp_block = "\n".join(exp_lines) if exp_lines else "No prior mutations yet (early round)."

    case_lines: list[str] = []
    if phase == "cost_frontier":
        for idx, c in enumerate(focus_cases, 1):
            skel = abstract_problem_text(c["problem"]) if abstract_failures else c["problem"][:350]
            case_lines.append(
                f"[Expensive-to-Solve Case {idx}] category={c['category']} | "
                f"best_pool_min_cost=${c['min_solve_cost']:.5f} | parent_calls={c.get('tool_calls', '?')}\n"
                f"Abstract Problem Skeleton: {skel}"
            )
    else:
        for idx, f in enumerate(focus_cases, 1):
            if abstract_failures:
                case_lines.append(
                    f"[Abstract Failure {idx}] category={f['category']} | "
                    f"failure_mode={f['failure_mode']} | solved_by_pool={f['pool_cov']} workflows | "
                    f"parent_calls={f.get('tool_calls', '?')} | parent_latency={f.get('latency_s', 0):.1f}s\n"
                    f"Abstract Problem Skeleton (numbers masked): {abstract_problem_text(f['problem'])}"
                )
            else:
                case_lines.append(
                    f"[Hard Case {idx}] category={f['category']} | solved_by_pool={f['pool_cov']} workflows\n"
                    f"Problem: {f['problem'][:420]}\n"
                    f"Parent predicted: {f['pred_answer']!r} | Gold: {f['gold_answer']!r}\n"
                    f"Parent output snippet: {f['raw_preview'][:240]}"
                )
    case_block = "\n\n".join(case_lines) if case_lines else "No target cases available."

    if phase == "warmup":
        objective = (
            "PHASE A (Performance Warm-up): Design a clean, generalizable, high-accuracy agentic workflow "
            "for MATH Level-5 while avoiding unnecessary tool bloat or timeouts."
        )
    elif phase == "cost_frontier":
        objective = (
            "PHASE B - COST-EFFICIENCY FRONTIER (ParetoDiverseFlow): We are building a COST-STRATIFIED "
            "PORTFOLIO of workflows so an online router can send easy/moderate queries to ultra-fast cheap "
            "workflows and reserve heavy multi-branch workflows for hard queries! "
            "Your goal this round is to design a **LEAN, LOW-COST SPECIALIST WORKFLOW (target <= 2-3 tool calls, "
            "cost <= $0.0012/query)** that solves the expensive-to-solve problem types below accurately and fast "
            "(for example: 1 fast `programmer` call + conditional fallback `custom`, OR 1 `custom` solver with "
            "lightweight formatting/single conditional `review` only when uncertain, OR fast category-aware 2-step flow). "
            "Do NOT run 5+ parallel branches in a cost-frontier round!"
        )
    else:
        objective = (
            "PHASE B - ACCURACY FRONTIER (ParetoDiverseFlow): We are building a COMPLEMENTARY PORTFOLIO "
            "of specialist workflows. Invent a DISTINCT, GENERALIZABLE algorithmic topology targeting the "
            "abstract failure modes below (e.g., symbolic verification + domain/extraneous-root filtering via "
            "`programmer`, structured decomposition, parallel reasoning + `sc_ensemble`, or targeted `review`/`revise`). "
            "Keep total calls <= 8 and avoid timeouts."
        )

    anti_mem_rule = ""
    if anti_memorization:
        anti_mem_rule = (
            "6. **STRICT ANTI-MEMORIZATION RULE (enforced by 0-token AST gate)**: NEVER include concrete "
            "equations, numeric coefficients, coordinates, or constants from specific problems (e.g. no `tan(7x)`, "
            "no `(7,-2)`, no `radius 5`, no `-5/13`). Write ONLY general mathematical rules and domain checks that "
            "transfer to unseen test problems!\n"
        )

    pm = parent_meta.get("metrics") or {}
    return f"""You are the Offline Workflow Optimizer for **O2Flow** on Hendrycks MATH Level-5 (4 categories: Counting & Probability, Number Theory, Prealgebra, Precalculus).

Round: {round_idx}/{total_rounds} | Mode: {phase.upper()}
Pool stats so far: {pool_stats['num_workflows']} valid workflows | Best single accuracy: {pool_stats['best_single']:.4f} | Pool Oracle Accuracy: {pool_stats['oracle_cov']:.4f} | Pool Pareto Utility: {pool_stats['au_pareto']:.4f}

{objective}

{tools_doc}

### Workflow Contract (STRICT - verified by 0-token AST gate)
1. Define `class Workflow:` with `__init__(self, tools: ToolBox) -> None:` storing `self.tools = tools`.
2. Define `async def __call__(self, problem: str) -> str:` returning the final answer string (containing `\\boxed{{...}}`).
3. Allowed imports: `asyncio`, `math`, `re`, `json`, `from o2flow.tools import ToolBox`. Never import `os`, `sys`, `subprocess`, `requests`, etc.
4. Keep code concise (<= 150 LOC), pure ASCII (no curly quotes or unicode arrows/dashes), and await every `self.tools.<name>(...)`.
5. Keep tool calls bounded (<= 8 calls for accuracy-frontier; <= 3 calls for cost-frontier).
{anti_mem_rule}
### Parent Workflow (`{parent_id}` | val_score={float(pm.get('val_score', 0)):.4f} | avg_cost=${float(pm.get('avg_cost_usd', 0)):.5f} | avg_calls={float(pm.get('avg_tool_calls', 0)):.1f} | err_rate={float(pm.get('error_rate', 0)):.3f})
```python
{parent_code}
```

### Tree Experience Memory
{exp_block}

### Target Diagnostic Cases
{case_block}

### Required Output Format
First explain your general structural hypothesis inside `<modification>...</modification>` (2-3 concise ASCII sentences).
Then output the complete runnable `workflow.py` inside `<code>...</code>` (pure ASCII Python).
"""


async def run_diverse_flow(
    bank: ExperienceBank,
    train_items: list[MathItem],
    optimizer_llm: LLMClient,
    executor_llm: LLMClient,
    cfg: DiverseFlowConfig,
) -> dict[str, Any]:
    """Run offline DiverseFlow / ParetoDiverseFlow search and populate the Experience Bank."""
    rng = random.Random(cfg.seed)
    item_by_id = {it.query_id: it for it in train_items}
    all_qids = [it.query_id for it in train_items]
    train_problem_texts = [it.problem for it in train_items]
    smoke_items = train_items[: min(cfg.smoke_size, len(train_items))]

    def _pool_state():
        wfs = [w for w in bank.list_workflows() if w.get("status") != "deprecated"]
        df = bank.load_eval_matrix()
        df_tr = df[df["split"] == "train"] if not df.empty else df
        score_map: dict[str, dict[str, float]] = {}
        cost_map: dict[str, dict[str, float]] = {}
        cov: dict[str, int] = {qid: 0 for qid in all_qids}
        for w in wfs:
            wid = w["wf_id"]
            sub = df_tr[df_tr["wf_id"] == wid] if not df_tr.empty else df_tr
            qmap = {str(r["query_id"]): float(r["score"]) for _, r in sub.iterrows()}
            cmap = {str(r["query_id"]): float(r["cost_usd"]) for _, r in sub.iterrows()}
            score_map[wid] = qmap
            cost_map[wid] = cmap
            for qid, sc in qmap.items():
                if sc >= 0.5 and qid in cov:
                    cov[qid] += 1
        best_single = max((float(w.get("metrics", {}).get("val_score", 0.0)) for w in wfs), default=0.0)
        oracle_cov = sum(1 for v in cov.values() if v > 0) / max(1, len(all_qids))
        au_pareto, min_solve_cost = compute_pool_pareto_au(score_map, cost_map, all_qids, cfg.pareto_lambdas)
        return wfs, score_map, cost_map, cov, best_single, oracle_cov, au_pareto, min_solve_cost

    # Step 0: Seed wf_000
    existing_ids = {w["wf_id"] for w in bank.list_workflows()}
    if "wf_000" not in existing_ids:
        print("[DiverseFlow] Evaluating seed workflow wf_000 on train split...", flush=True)
        val_rep = validate_workflow_code(SEED_WORKFLOW_CODE, cfg.allowed_tools)
        assert val_rep.ok, f"Seed workflow failed AST validation: {val_rep.errors}"
        wf_dir = bank.save_workflow(
            "wf_000",
            SEED_WORKFLOW_CODE,
            {
                "wf_id": "wf_000",
                "round": 0,
                "phase": "seed",
                "status": "candidate",
                "parent_id": None,
                "modification": "Seed baseline: single-step CustomTool math solver.",
                "code_hash": val_rep.code_hash,
                "lint_score": val_rep.lint_score,
                "tool_signature": val_rep.tool_signature,
                "structure_metrics": val_rep.structure_metrics,
                "metrics": {},
            },
        )
        rows = await evaluate_workflow_on_items(
            wf_dir / "workflow.py",
            "wf_000",
            train_items,
            executor_llm,
            split="train",
            allowed_tools=cfg.allowed_tools,
            concurrency=cfg.eval_concurrency,
            query_timeout_s=cfg.query_timeout_s,
            max_calls=cfg.max_tool_calls,
        )
        bank.append_eval_rows(rows)
        val_score = float(np.mean([r["score"] for r in rows]))
        avg_cost = float(np.mean([r["cost_usd"] for r in rows]))
        avg_lat = float(np.mean([r["latency_s"] for r in rows]))
        avg_calls = float(np.mean([r["tool_calls"] for r in rows]))
        err_rate = float(np.mean([1.0 if r["status"] != "ok" else 0.0 for r in rows]))
        bank.update_workflow_meta(
            "wf_000",
            {
                "metrics": {
                    "val_score": round(val_score, 6),
                    "avg_cost_usd": round(avg_cost, 6),
                    "avg_latency_s": round(avg_lat, 3),
                    "avg_tool_calls": round(avg_calls, 3),
                    "error_rate": round(err_rate, 4),
                    "total_train_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
                }
            },
        )
        print(
            f"[DiverseFlow] Seed wf_000 done: val_score={val_score:.4f} "
            f"avg_cost=${avg_cost:.5f} avg_lat={avg_lat:.1f}s",
            flush=True,
        )

    completed_rounds = {
        int(w.get("round", 0))
        for w in bank.list_workflows()
        if w.get("round") is not None and int(w.get("round", 0)) > 0 and bool(w.get("metrics"))
    }
    tree_history = bank.load_tree_experience()
    attempted_rounds = {int(e.get("round", 0)) for e in tree_history if e.get("round")}
    done_rounds = completed_rounds | attempted_rounds

    # Pre-plan Phase B alternating schedule for Pareto mode (deterministic & balanced)
    phase_b_rounds = list(range(cfg.warmup_rounds + 1, cfg.total_rounds + 1))
    cost_round_set: set[int] = set()
    if cfg.pareto_mode and phase_b_rounds:
        # Interleave cost-frontier rounds evenly across Phase B (e.g. every ~2.5 rounds)
        n_cost = max(1, int(round(len(phase_b_rounds) * cfg.cost_frontier_ratio)))
        step = len(phase_b_rounds) / float(n_cost)
        for j in range(n_cost):
            idx = min(len(phase_b_rounds) - 1, int(round((j + 0.5) * step)))
            cost_round_set.add(phase_b_rounds[idx])

    for r_idx in range(1, cfg.total_rounds + 1):
        if r_idx in done_rounds:
            print(f"[DiverseFlow] Round {r_idx}/{cfg.total_rounds} already completed (resume skip).", flush=True)
            continue

        t_round = time.monotonic()
        if r_idx <= cfg.warmup_rounds:
            phase = "warmup"
        elif cfg.pareto_mode and r_idx in cost_round_set:
            phase = "cost_frontier"
        else:
            phase = "acc_frontier" if cfg.pareto_mode else "complementarity"

        wfs, score_map, cost_map, cov, best_single, oracle_cov, au_pareto, min_solve_cost = _pool_state()
        if phase == "cost_frontier":
            med_cost = float(np.median(list(min_solve_cost.values()))) or 0.001
            # Highlight solved queries that currently require expensive workflows
            query_weights = {
                qid: ((min_solve_cost[qid] / (med_cost + 1e-6)) if cov[qid] > 0 else 0.1)
                for qid in all_qids
            }
        else:
            query_weights = {qid: 1.0 / (1.0 + cov[qid]) for qid in all_qids}

        parent_meta = _select_parent(wfs, score_map, cost_map, query_weights, phase, rng)
        parent_id = parent_meta["wf_id"]
        parent_code = bank.load_workflow_code(parent_id)

        df_eval = bank.load_eval_matrix()
        df_par = df_eval[(df_eval["split"] == "train") & (df_eval["wf_id"] == parent_id)]

        focus_cases: list[dict[str, Any]] = []
        if phase == "cost_frontier":
            exp_rows: list[dict[str, Any]] = []
            for _, row in df_par.iterrows():
                qid = str(row["query_id"])
                it = item_by_id.get(qid)
                if it and cov.get(qid, 0) > 0:
                    exp_rows.append(
                        {
                            "query_id": qid,
                            "category": it.category,
                            "problem": it.problem,
                            "min_solve_cost": min_solve_cost.get(qid, 0.0),
                            "tool_calls": int(row.get("tool_calls", 0)),
                        }
                    )
            exp_rows.sort(key=lambda x: x["min_solve_cost"], reverse=True)
            # Sample 4 from top 20 most expensive solved queries for diversity
            top_pool = exp_rows[:20]
            rng.shuffle(top_pool)
            focus_cases = top_pool[:4]
        else:
            failed_rows: list[dict[str, Any]] = []
            for _, row in df_par.iterrows():
                if float(row["score"]) < 0.5:
                    qid = str(row["query_id"])
                    it = item_by_id.get(qid)
                    if it:
                        failed_rows.append(
                            {
                                "query_id": qid,
                                "category": it.category,
                                "problem": it.problem,
                                "gold_answer": it.gold_answer,
                                "pred_answer": str(row.get("pred_answer") or ""),
                                "raw_preview": str(row.get("raw_preview") or ""),
                                "failure_mode": diagnose_failure_mode(row.to_dict(), it.problem),
                                "tool_calls": int(row.get("tool_calls", 0)),
                                "latency_s": float(row.get("latency_s", 0.0)),
                                "pool_cov": cov.get(qid, 0),
                                "weight": query_weights.get(qid, 1.0),
                            }
                        )
            if phase in ("complementarity", "acc_frontier"):
                rng.shuffle(failed_rows)
                failed_rows.sort(key=lambda x: x["pool_cov"])
                focus_cases = failed_rows[:5]
            else:
                rng.shuffle(failed_rows)
                focus_cases = failed_rows[:3]

        prompt = _build_optimizer_prompt(
            round_idx=r_idx,
            total_rounds=cfg.total_rounds,
            phase=phase,
            parent_meta=parent_meta,
            parent_code=parent_code,
            tree_history=tree_history,
            focus_cases=focus_cases,
            pool_stats={
                "num_workflows": len(wfs),
                "best_single": best_single,
                "oracle_cov": oracle_cov,
                "au_pareto": au_pareto,
            },
            allowed_tools=cfg.allowed_tools,
            abstract_failures=cfg.abstract_failures,
            anti_memorization=cfg.anti_memorization,
        )

        wf_id = f"wf_{r_idx:03d}"
        known_hashes = bank.known_code_hashes()
        accepted_code: str | None = None
        accepted_summary = ""
        accepted_rep = None
        last_feedback = ""

        for attempt in range(cfg.max_gen_retries + 1):
            cur_prompt = prompt
            if last_feedback:
                cur_prompt += (
                    f"\n\n### PREVIOUS ATTEMPT REJECTED (Retry {attempt}/{cfg.max_gen_retries})\n"
                    f"Fix ALL issues below and return valid, generalizable ASCII Python inside <code>...</code>:\n{last_feedback}"
                )
            opt_resp = await optimizer_llm.complete(
                cur_prompt,
                system=OPTIMIZER_SYSTEM_PROMPT,
                temperature=0.7 if attempt == 0 else 0.45,
            )
            code, summary = _extract_code_and_summary(opt_resp.text)
            rep = validate_workflow_code(
                code,
                cfg.allowed_tools,
                anti_memorization=cfg.anti_memorization,
                train_problems=train_problem_texts if cfg.anti_memorization else None,
            )
            if not rep.ok:
                last_feedback = "Gate Errors: " + "; ".join(rep.errors)
                print(f"[DiverseFlow] Round {r_idx} attempt {attempt} rejected by gate: {last_feedback[:240]}", flush=True)
                continue
            if rep.code_hash in known_hashes:
                last_feedback = (
                    "Duplicate AST hash: structurally identical to an existing workflow. "
                    "Make a meaningful structural change (e.g., different tool pipeline, cost tier, or verification logic)."
                )
                print(f"[DiverseFlow] Round {r_idx} attempt {attempt} rejected as AST duplicate.", flush=True)
                continue

            tmp_dir = bank.root / ".tmp_smoke" / wf_id
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_wf_path = tmp_dir / "workflow.py"
            tmp_wf_path.write_text(code, encoding="utf-8")
            try:
                smoke_rows = await evaluate_workflow_on_items(
                    tmp_wf_path,
                    wf_id,
                    smoke_items,
                    executor_llm,
                    split="smoke",
                    allowed_tools=cfg.allowed_tools,
                    concurrency=min(3, cfg.eval_concurrency),
                    query_timeout_s=cfg.query_timeout_s,
                    max_calls=cfg.max_tool_calls,
                )
            except Exception as exc:
                last_feedback = f"Import/load error during smoke test: {exc}"
                print(f"[DiverseFlow] Round {r_idx} attempt {attempt} smoke load error: {exc}", flush=True)
                continue

            smoke_errors = [r["error"] for r in smoke_rows if r["status"] == "error"]
            if len(smoke_errors) == len(smoke_rows):
                last_feedback = f"All smoke queries raised runtime errors: {smoke_errors[0]}"
                print(f"[DiverseFlow] Round {r_idx} attempt {attempt} smoke runtime error: {smoke_errors[0]}", flush=True)
                continue

            accepted_code = code
            accepted_summary = summary or f"Round {r_idx} ({phase}) mutation from {parent_id}"
            accepted_rep = rep
            break

        if accepted_code is None or accepted_rep is None:
            exp_rec = {
                "round": r_idx,
                "phase": phase,
                "parent_id": parent_id,
                "child_id": None,
                "status": "rejected",
                "reason": last_feedback[:300],
                "pool_oracle_cov": round(oracle_cov, 6),
                "pool_au_pareto": round(au_pareto, 6),
            }
            bank.append_tree_experience(exp_rec)
            tree_history.append(exp_rec)
            print(f"[DiverseFlow] Round {r_idx}/{cfg.total_rounds} skipped after retries: {last_feedback[:160]}", flush=True)
            continue

        wf_dir = bank.save_workflow(
            wf_id,
            accepted_code,
            {
                "wf_id": wf_id,
                "round": r_idx,
                "phase": phase,
                "status": "candidate",
                "parent_id": parent_id,
                "modification": accepted_summary,
                "code_hash": accepted_rep.code_hash,
                "lint_score": accepted_rep.lint_score,
                "tool_signature": accepted_rep.tool_signature,
                "structure_metrics": accepted_rep.structure_metrics,
                "metrics": {},
            },
        )
        rows = await evaluate_workflow_on_items(
            wf_dir / "workflow.py",
            wf_id,
            train_items,
            executor_llm,
            split="train",
            allowed_tools=cfg.allowed_tools,
            concurrency=cfg.eval_concurrency,
            query_timeout_s=cfg.query_timeout_s,
            max_calls=cfg.max_tool_calls,
        )
        bank.append_eval_rows(rows)

        val_score = float(np.mean([r["score"] for r in rows]))
        avg_cost = float(np.mean([r["cost_usd"] for r in rows]))
        avg_lat = float(np.mean([r["latency_s"] for r in rows]))
        avg_calls = float(np.mean([r["tool_calls"] for r in rows]))
        err_rate = float(np.mean([1.0 if r["status"] != "ok" else 0.0 for r in rows]))

        parent_score = float((parent_meta.get("metrics") or {}).get("val_score", 0.0))
        delta_score = round(val_score - parent_score, 6)
        newly_solved = sum(1 for r in rows if r["score"] >= 0.5 and cov.get(r["query_id"], 0) == 0)
        cheaper_solved = sum(
            1
            for r in rows
            if r["score"] >= 0.5 and float(r["cost_usd"]) < min_solve_cost.get(r["query_id"], 1e9) * 0.90
        )

        # Recompute updated pool metrics
        score_map[wf_id] = {r["query_id"]: float(r["score"]) for r in rows}
        cost_map[wf_id] = {r["query_id"]: float(r["cost_usd"]) for r in rows}
        new_oracle_cov = (sum(1 for v in cov.values() if v > 0) + newly_solved) / max(1, len(all_qids))
        new_au_pareto, _ = compute_pool_pareto_au(score_map, cost_map, all_qids, cfg.pareto_lambdas)

        bank.update_workflow_meta(
            wf_id,
            {
                "metrics": {
                    "val_score": round(val_score, 6),
                    "avg_cost_usd": round(avg_cost, 6),
                    "avg_latency_s": round(avg_lat, 3),
                    "avg_tool_calls": round(avg_calls, 3),
                    "error_rate": round(err_rate, 4),
                    "newly_solved_count": int(newly_solved),
                    "cheaper_solved_count": int(cheaper_solved),
                    "total_train_cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
                }
            },
        )

        exp_rec = {
            "round": r_idx,
            "phase": phase,
            "parent_id": parent_id,
            "child_id": wf_id,
            "status": "evaluated",
            "parent_score": round(parent_score, 6),
            "child_score": round(val_score, 6),
            "delta_score": delta_score,
            "child_cost": round(avg_cost, 6),
            "avg_calls": round(avg_calls, 2),
            "newly_solved": int(newly_solved),
            "cheaper_solved": int(cheaper_solved),
            "pool_oracle_cov": round(new_oracle_cov, 6),
            "pool_au_pareto": round(new_au_pareto, 6),
            "modification": accepted_summary[:400],
            "round_wall_s": round(time.monotonic() - t_round, 2),
        }
        bank.append_tree_experience(exp_rec)
        tree_history.append(exp_rec)
        print(
            f"[DiverseFlow] Round {r_idx:02d}/{cfg.total_rounds} ({phase[:4]}) | "
            f"{parent_id}->{wf_id} | val={val_score:.4f} ({delta_score:+.4f}) | "
            f"+{newly_solved} new / {cheaper_solved} cheaper | oracle={new_oracle_cov:.4f} | "
            f"pareto={new_au_pareto:.4f} | cost=${avg_cost:.5f} ({avg_calls:.1f}c) | {time.monotonic()-t_round:.1f}s",
            flush=True,
        )

    wfs, score_map, cost_map, cov, best_single, oracle_cov, au_pareto, _ = _pool_state()
    # Tiebreak best single by lowest cost when accuracy ties!
    best_wf = max(
        wfs,
        key=lambda w: (
            round(float(w.get("metrics", {}).get("val_score", 0.0)), 6),
            -float(w.get("metrics", {}).get("avg_cost_usd", 1.0)),
        ),
    )
    manifest = bank.load_manifest()
    manifest["best_single_workflow"] = best_wf["wf_id"]
    manifest["offline_summary"] = {
        "total_rounds": cfg.total_rounds,
        "warmup_rounds": cfg.warmup_rounds,
        "pareto_mode": cfg.pareto_mode,
        "anti_memorization": cfg.anti_memorization,
        "abstract_failures": cfg.abstract_failures,
        "num_valid_workflows": len(wfs),
        "best_single_wf": best_wf["wf_id"],
        "best_single_val_score": best_single,
        "raw_pool_oracle_cov": round(oracle_cov, 6),
        "raw_pool_au_pareto": round(au_pareto, 6),
        "optimizer_usage": optimizer_llm.tracker.summary(),
        "executor_usage": executor_llm.tracker.summary(),
    }
    bank.save_manifest(manifest)
    return manifest["offline_summary"]
