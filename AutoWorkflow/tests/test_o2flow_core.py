"""Core unit tests for O2Flow Phase 1 (AST gate, MATH grader, tools, CuraFlow, and routers)."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import numpy as np

from o2flow.bank import ExperienceBank, validate_workflow_code
from o2flow.benchmarks import MathItem, extract_boxed, grade_math, math_equal
from o2flow.llm import LLMResponse
from o2flow.offline.cura_flow import CuraFlowConfig, run_curaflow
from o2flow.online.router import RouterConfig, evaluate_router_on_split, train_and_save_routers
from o2flow.tools import ToolBox


class _FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    async def complete(self, prompt: str, **kwargs) -> LLMResponse:
        return LLMResponse(text=self.reply, model="fake-mini", input_tokens=50, output_tokens=20, cost_usd=0.0001)


def test_math_grader() -> None:
    assert extract_boxed(r"Thus the answer is \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_boxed(r"\boxed{\sqrt{\frac{3}{4}}}") == r"\sqrt{\frac{3}{4}}"
    assert math_equal(r"\frac{2}{4}", r"0.5")
    assert math_equal(r"\dfrac{3\pi}{2}", r"1.5\pi")
    assert math_equal(r"(1, 2)", r"(1,2)")
    assert math_equal(r"2, 5", r"5, 2")
    assert not math_equal(r"\frac{1}{3}", r"\frac{1}{2}")
    sc, pred = grade_math(r"Step 1... final \boxed{42}", "42")
    assert sc == 1.0 and pred == "42"


def test_ast_gate_and_dedup() -> None:
    good = """
from o2flow.tools import ToolBox
class Workflow:
    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools
    async def __call__(self, problem: str) -> str:
        r = await self.tools.custom(input=problem, instruction="Solve it")
        return r["response"]
"""
    rep = validate_workflow_code(good)
    assert rep.ok and rep.tool_signature["custom"] == 1

    bad_import = "import subprocess\n" + good
    assert not validate_workflow_code(bad_import).ok

    no_tool = """
class Workflow:
    def __init__(self, tools): self.tools = tools
    async def __call__(self, problem: str) -> str: return "42"
"""
    assert not validate_workflow_code(no_tool).ok


def test_programmer_tool_sandbox() -> None:
    fake = _FakeLLM("```python\ndef solve():\n    return 6 * 7\n```")
    tb = ToolBox(fake)  # type: ignore[arg-type]
    res = asyncio.run(tb.programmer("What is 6*7?"))
    assert res["ok"] and res["output"].strip() == "42"
    assert tb.stats.total_calls == 1


def test_curaflow_and_routers_end_to_end() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bank = ExperienceBank(tmp, "math_unit")
        # Create 3 synthetic complementary workflows across 30 train queries & 15 test queries
        wf_codes = {
            "wf_000": 'from o2flow.tools import ToolBox\nclass Workflow:\n    def __init__(self, tools: ToolBox): self.tools = tools\n    async def __call__(self, problem: str) -> str:\n        return (await self.tools.custom(problem, "solve"))["response"]\n',
            "wf_001": 'from o2flow.tools import ToolBox\nclass Workflow:\n    def __init__(self, tools: ToolBox): self.tools = tools\n    async def __call__(self, problem: str) -> str:\n        p = await self.tools.programmer(problem)\n        return p["output"]\n',
            "wf_002": 'from o2flow.tools import ToolBox\nclass Workflow:\n    def __init__(self, tools: ToolBox): self.tools = tools\n    async def __call__(self, problem: str) -> str:\n        a = await self.tools.custom(problem, "solve")\n        r = await self.tools.review(problem, a["response"])\n        return a["response"]\n',
        }
        for wid, code in wf_codes.items():
            rep = validate_workflow_code(code)
            bank.save_workflow(
                wid,
                code,
                {
                    "wf_id": wid,
                    "status": "candidate",
                    "modification": f"Strategy {wid}",
                    "code_hash": rep.code_hash,
                    "tool_signature": rep.tool_signature,
                    "structure_metrics": rep.structure_metrics,
                    "metrics": {"val_score": 0.5, "avg_cost_usd": 0.001, "avg_latency_s": 1.0},
                },
            )

        train_items: list[MathItem] = []
        test_items: list[MathItem] = []
        rows: list[dict] = []
        for split, n_q, target_list in [("train", 30, train_items), ("test", 15, test_items)]:
            for i in range(n_q):
                cat = ["number_theory", "counting_and_probability", "precalculus"][i % 3]
                prob = {
                    "number_theory": f"Find remainder when {i+10}^5 is divided by 7 mod prime integer.",
                    "counting_and_probability": f"Find the probability and number of ways to choose {i+2} cards.",
                    "precalculus": f"Compute sin({i+1}*pi/6) + cos(pi/3) using trig identities.",
                }[cat]
                qid = f"{split}_{i:03d}"
                target_list.append(MathItem(qid, prob, r"\boxed{1}", "1", cat, "Level 5"))
                # wf_000 solves precalculus, wf_001 solves number_theory, wf_002 solves counting
                for wid, best_cat, cost in [
                    ("wf_000", "precalculus", 0.001),
                    ("wf_001", "number_theory", 0.002),
                    ("wf_002", "counting_and_probability", 0.003),
                ]:
                    sc = 1.0 if cat == best_cat else 0.0
                    rows.append(
                        {
                            "query_id": qid,
                            "wf_id": wid,
                            "split": split,
                            "score": sc,
                            "cost_usd": cost,
                            "latency_s": 1.0,
                            "tool_calls": 1,
                            "pred_answer": "1",
                            "gold_answer": "1",
                            "status": "ok",
                            "error": "",
                        }
                    )
        bank.append_eval_rows(rows)

        cf = run_curaflow(bank, CuraFlowConfig(tau=0.96, min_k=2, max_k=3))
        assert cf["selected_k"] == 3 and abs(cf["selected_oracle_cov"] - 1.0) < 1e-6

        cal = train_and_save_routers(
            bank,
            train_items,
            RouterConfig(embedding_model="hash_debug", epochs=40, n_folds=3, hidden_dim=32),
        )
        assert cal["oof_dual_tower_mlp"]["best_lambda_result"]["accuracy"] >= 0.80
        assert cal["oof_bipartite_gnn"]["best_lambda_result"]["accuracy"] >= 0.80

        ev = evaluate_router_on_split(bank, test_items, split="test")
        assert ev["dual_tower_mlp"]["best_lambda_result"]["accuracy"] >= 0.80
        assert ev["bipartite_gnn"]["best_lambda_result"]["accuracy"] >= 0.80

        # Test Phase 1.5 Pareto + Routability CuraFlow
        cf_p = run_curaflow(
            bank,
            CuraFlowConfig(mode="pareto", tau=0.96, tau_pareto=0.97, min_k=2, max_k=3, embedding_model="hash_debug"),
            train_items=train_items,
        )
        assert cf_p["selected_k"] == 3 and cf_p["mode"] == "pareto"
        print("UNIT_TEST_E2E_OK:", ev["dual_tower_mlp"]["best_lambda_result"]["accuracy"], ev["bipartite_gnn"]["best_lambda_result"]["accuracy"])


def test_anti_memorization_and_abstract_failure() -> None:
    from o2flow.offline.diverse_flow import abstract_problem_text

    skel = abstract_problem_text("Solve tan(7x) - sin(6x) = cos(4x) for point (7,-2) and radius 5.")
    assert "7x" not in skel and "(7,-2)" not in skel and "5" not in skel
    assert "tan(" in skel and "<COORD>" in skel

    leaky = '''
from o2flow.tools import ToolBox
class Workflow:
    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools
    async def __call__(self, problem: str) -> str:
        hint = "Solve tan(7x)-sin(6x)=cos(4x)-cot(7x) using point (7,-2) and direction -5/13."
        return (await self.tools.custom(problem, hint))["response"]
'''
    rep_bad = validate_workflow_code(leaky, anti_memorization=True)
    assert not rep_bad.ok and len(rep_bad.memorization_flags) >= 1

    clean = '''
from o2flow.tools import ToolBox
class Workflow:
    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools
    async def __call__(self, problem: str) -> str:
        hint = "Check trigonometric domain restrictions where tan or cot is undefined on [0, 2*pi]."
        return (await self.tools.custom(problem, hint))["response"]
'''
    rep_ok = validate_workflow_code(clean, anti_memorization=True)
    assert rep_ok.ok, f"Clean workflow unexpectedly rejected: {rep_ok.errors}"


if __name__ == "__main__":
    test_math_grader()
    test_ast_gate_and_dedup()
    test_programmer_tool_sandbox()
    test_anti_memorization_and_abstract_failure()
    test_curaflow_and_routers_end_to_end()
    print("ALL_O2FLOW_TESTS_PASSED")
