#!/usr/bin/env python3
"""Host-side official AIRS-Bench grader for `btls` verification.

Runs the official AIRS-Bench `evaluate.py` against a task's hidden `test_with_labels`
directory (chmod 0700, never exposed to the solver agent), parses the official metric,
and computes the exact AIRS-Bench March-of-9s Normalized Score relative to human SOTA.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml


def compute_march_of_9s(
    score: float | None,
    *,
    sota: float,
    worst: float,
    lower_is_better: bool,
    optimal: float | None = None,
) -> float:
    """Exact AIRS-Bench March-of-9s normalized score (0 = worst, 1 = human SOTA, >1 = beats SOTA)."""
    if score is None or not math.isfinite(score):
        return 0.0
    opt = (0.0 if lower_is_better else 1.0) if optimal is None else float(optimal)
    diff = abs(float(score) - opt)
    if diff == 0.0:
        diff = abs(0.999 - opt) if not lower_is_better else 1e-6
    sota_diff = abs(float(sota) - opt)
    worst_diff = abs(float(worst) - opt)
    if sota_diff <= 0.0:
        sota_diff = 1e-6
    if worst_diff <= 0.0:
        worst_diff = 1e-6
    march = -math.log10(diff)
    sota_march = -math.log10(sota_diff)
    worst_march = -math.log10(worst_diff)
    if math.isclose(sota_march, worst_march, rel_tol=1e-9, abs_tol=1e-12):
        return 0.0
    # Guard direction: if score is strictly worse than worst (or wrong side of optimal), clamp to 0
    if lower_is_better and score > worst:
        return 0.0
    if not lower_is_better and score < worst:
        return 0.0
    norm = (march - worst_march) / (sota_march - worst_march)
    return max(0.0, float(norm))


def compute_linear_norm(
    score: float | None,
    *,
    sota: float,
    worst: float,
) -> float:
    if score is None or not math.isfinite(score):
        return 0.0
    denom = float(sota) - float(worst)
    if abs(denom) < 1e-12:
        return 0.0
    return max(0.0, float((float(score) - float(worst)) / denom))


def _extract_eval_json(stdout: str) -> dict[str, Any] | None:
    marker = "--- EVALUATION RESULT ---"
    text = stdout.split(marker, 1)[-1] if marker in stdout else stdout
    i = text.find("{")
    j = text.rfind("}")
    if i != -1 and j > i:
        try:
            obj = json.loads(text[i : j + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _extract_primary_metric(res: dict[str, Any], metric_hint: str) -> tuple[str, float | None]:
    # Direct match by case-insensitive normalized key
    norm_hint = re.sub(r"[^a-z0-9]", "", metric_hint.lower())
    numeric_items: list[tuple[str, float]] = []
    for k, v in res.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            numeric_items.append((k, float(v)))
    if not numeric_items:
        return metric_hint, None
    for k, v in numeric_items:
        nk = re.sub(r"[^a-z0-9]", "", k.lower())
        if nk == norm_hint or norm_hint in nk or nk in norm_hint:
            return k, v
    # Special common aliases in AIRS-Bench evaluate.py
    alias_order = ("pass@5", "pass_at_5", "mrr", "rougeL", "rouge_l", "rougel", "exact_match", "em", "spearman", "mase", "mae", "accuracy", "acc")
    for alias in alias_order:
        na = re.sub(r"[^a-z0-9]", "", alias.lower())
        for k, v in numeric_items:
            if na in re.sub(r"[^a-z0-9]", "", k.lower()):
                return k, v
    return numeric_items[0]


def grade_task(
    *,
    task_name: str,
    repo_dir: Path,
    private_dir: Path,
    ws_dir: Path,
    python_exe: str,
    timeout_s: int = 240,
) -> dict[str, Any]:
    task_dir = repo_dir / "airsbench" / "tasks" / "rad" / task_name
    meta = yaml.safe_load((task_dir / "metadata.yaml").read_text(encoding="utf-8"))
    li = meta.get("logging_info") or {}
    lower_is_better = bool(meta.get("metric_lower_is_better", False))
    sota = float((li.get("sota") or [{}])[0].get("sota_score", 1.0))
    worst = float(li.get("estimated_worst_score", 0.0 if not lower_is_better else 1e6))
    optimal = float(li.get("optimal_score", 0.0 if lower_is_better else 1.0))
    metric_name = str(li.get("metric") or "score")

    sub_path = ws_dir / "submission.csv"
    if not sub_path.is_file() or sub_path.stat().st_size == 0:
        return {
            "task": task_name,
            "passed": False,
            "valid_submission": False,
            "score": 0.0,
            "normalized_score": 0.0,
            "linear_score": 0.0,
            "raw_metric": None,
            "metric_name": metric_name,
            "lower_is_better": lower_is_better,
            "sota": sota,
            "worst": worst,
            "beats_sota": False,
            "error": "submission.csv missing or empty",
        }

    with tempfile.TemporaryDirectory(prefix=f"airs_grade_{task_name[:20]}_") as tmp:
        gdir = Path(tmp)
        os.symlink(str(private_dir.resolve()), gdir / "data")
        # Copy helper scripts from official task folder (evaluate.py, utils.py, testing_util.py, etc.)
        for pyf in task_dir.glob("*.py"):
            shutil.copy2(pyf, gdir / pyf.name)

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{gdir}:{repo_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
        env["HF_HUB_OFFLINE"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"

        try:
            proc = subprocess.run(
                [python_exe, str(gdir / "evaluate.py"), "--submission-file", str(sub_path.resolve())],
                cwd=str(gdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "task": task_name,
                "passed": False,
                "valid_submission": False,
                "score": 0.0,
                "normalized_score": 0.0,
                "linear_score": 0.0,
                "raw_metric": None,
                "metric_name": metric_name,
                "lower_is_better": lower_is_better,
                "sota": sota,
                "worst": worst,
                "beats_sota": False,
                "error": f"evaluate.py timed out after {timeout_s}s",
            }

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-800:]
            return {
                "task": task_name,
                "passed": False,
                "valid_submission": False,
                "score": 0.0,
                "normalized_score": 0.0,
                "linear_score": 0.0,
                "raw_metric": None,
                "metric_name": metric_name,
                "lower_is_better": lower_is_better,
                "sota": sota,
                "worst": worst,
                "beats_sota": False,
                "error": f"evaluate.py exit {proc.returncode}: {err}",
            }

        parsed = _extract_eval_json(proc.stdout)
        if not parsed:
            return {
                "task": task_name,
                "passed": False,
                "valid_submission": False,
                "score": 0.0,
                "normalized_score": 0.0,
                "linear_score": 0.0,
                "raw_metric": None,
                "metric_name": metric_name,
                "lower_is_better": lower_is_better,
                "sota": sota,
                "worst": worst,
                "beats_sota": False,
                "error": f"Could not parse JSON from evaluate.py stdout: {proc.stdout[-400:]}",
            }

        m_key, raw_val = _extract_primary_metric(parsed, metric_name)
        valid = raw_val is not None and math.isfinite(raw_val)
        ns = compute_march_of_9s(raw_val, sota=sota, worst=worst, lower_is_better=lower_is_better, optimal=optimal) if valid else 0.0
        lin = compute_linear_norm(raw_val, sota=sota, worst=worst) if valid else 0.0
        beats_sota = bool(valid and ((raw_val <= sota) if lower_is_better else (raw_val >= sota)))
        return {
            "task": task_name,
            "passed": valid,
            "valid_submission": valid,
            "score": round(ns, 6),
            "normalized_score": round(ns, 6),
            "linear_score": round(lin, 6),
            "raw_metric": round(raw_val, 6) if raw_val is not None else None,
            "metric_name": m_key,
            "lower_is_better": lower_is_better,
            "sota": sota,
            "worst": worst,
            "beats_sota": beats_sota,
            "all_metrics": parsed,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--ws", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--timeout", type=int, default=240)
    args = ap.parse_args()

    out = grade_task(
        task_name=args.task,
        repo_dir=Path(args.repo),
        private_dir=Path(args.private_dir),
        ws_dir=Path(args.ws),
        python_exe=args.python,
        timeout_s=args.timeout,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["valid_submission"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
