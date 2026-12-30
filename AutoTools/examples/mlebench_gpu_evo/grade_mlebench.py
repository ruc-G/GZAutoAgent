#!/usr/bin/env python3
"""Host-side unified grader for the 120-task GPU MLE-bench Evolution benchmark.

Supports two modes:
  1. `--mode official`: Grades real Kaggle MLE-bench competitions using the official
     `openai/mle-bench` grader (`grade_csv`) and real Kaggle leaderboard CSV to compute
     exact raw metric, Kaggle leaderboard percentile (used as continuous score in [0,1]),
     valid_submission, above_median, and Bronze/Silver/Gold medals.
  2. `--mode open`: Grades real-world multi-modal curriculum competitions (Vision, Medical
     Imaging, NLP, Multi-Label, Text-Pair, Span Extraction, Audio, Time-Series, MoleculeNet,
     Hard Tabular) against host-only 0700 private ground-truth labels with calibrated thresholds.

Always prints a single JSON object to stdout (`passed`, `score`, `medal`, `raw_metric`, ...)
and exits 0 iff `passed` is True, as expected by `btls run --verify` / `btls batch`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)


def _find_submission(ws: Path) -> Path | None:
    """Locate submission CSV in standard MLE-bench paths inside agent workspace."""
    candidates = [
        ws / "submission" / "submission.csv",
        ws / "submission.csv",
        ws / "predictions.csv",
        ws / "output" / "submission.csv",
    ]
    for p in candidates:
        if p.is_file() and p.stat().st_size > 0:
            return p
    return None


def grade_official_mlebench(
    *,
    competition_id: str,
    data_dir: Path,
    ws: Path,
    mlebench_repo: Path,
    pass_level: str = "above_median",
) -> dict[str, Any]:
    if str(mlebench_repo) not in sys.path:
        sys.path.insert(0, str(mlebench_repo))

    from mlebench.data import get_leaderboard
    from mlebench.grade import grade_csv
    from mlebench.registry import registry

    reg = registry.set_data_dir(data_dir)
    comp = reg.get_competition(competition_id)
    sub_path = _find_submission(ws)
    if sub_path is None:
        return {
            "passed": False,
            "score": 0.0,
            "medal": "missing",
            "valid_submission": False,
            "above_median": False,
            "any_medal": False,
            "metric_name": comp.grader.name,
            "raw_metric": None,
            "error": "missing submission.csv (expected ./submission/submission.csv or ./submission.csv)",
        }

    try:
        if competition_id.startswith("text-normalization-challenge-"):
            from mlebench.utils import load_answers, read_csv
            sub_df = read_csv(sub_path).fillna("nan")
            ans_df = load_answers(comp.answers).fillna("nan")
            sub_df["after"] = sub_df["after"].astype(object).map(str)
            ans_df["after"] = ans_df["after"].astype(object).map(str)
            raw_score = comp.grader(sub_df, ans_df)
            lb = get_leaderboard(comp)
            rank_info = comp.grader.rank_score(raw_score, lb)
            from datetime import datetime
            from mlebench.grade_helpers import CompetitionReport
            rep = CompetitionReport(
                competition_id=comp.id,
                score=raw_score,
                gold_threshold=rank_info["gold_threshold"],
                silver_threshold=rank_info["silver_threshold"],
                bronze_threshold=rank_info["bronze_threshold"],
                median_threshold=rank_info["median_threshold"],
                any_medal=rank_info["gold_medal"] or rank_info["silver_medal"] or rank_info["bronze_medal"],
                gold_medal=rank_info["gold_medal"],
                silver_medal=rank_info["silver_medal"],
                bronze_medal=rank_info["bronze_medal"],
                above_median=rank_info["above_median"],
                submission_exists=True,
                valid_submission=raw_score is not None,
                is_lower_better=comp.grader.is_lower_better(lb),
                created_at=datetime.now(),
                submission_path=str(sub_path),
            )
        else:
            rep = grade_csv(sub_path, comp)
    except Exception as exc:
        return {
            "passed": False,
            "score": 0.0,
            "medal": "error",
            "valid_submission": False,
            "above_median": False,
            "any_medal": False,
            "metric_name": comp.grader.name,
            "raw_metric": None,
            "error": f"grader error: {type(exc).__name__}: {exc}"[:300],
        }

    # Compute real Kaggle leaderboard percentile in [0, 1]
    pct = 0.0
    if rep.valid_submission and rep.score is not None:
        lb = get_leaderboard(comp)
        scores = pd.to_numeric(lb["score"], errors="coerce").dropna().values
        if len(scores) > 0:
            if rep.is_lower_better:
                beaten = float(np.sum(scores >= rep.score))
            else:
                beaten = float(np.sum(scores <= rep.score))
            pct = max(0.01, min(1.0, beaten / len(scores)))
        else:
            pct = 0.5 if rep.above_median else 0.2

    if not rep.valid_submission:
        medal = "invalid"
    elif rep.gold_medal:
        medal = "gold"
    elif rep.silver_medal:
        medal = "silver"
    elif rep.bronze_medal:
        medal = "bronze"
    elif rep.above_median:
        medal = "above_median"
    else:
        medal = "valid_below_median"

    if pass_level == "any_medal":
        passed = bool(rep.valid_submission and rep.any_medal)
    elif pass_level == "valid":
        passed = bool(rep.valid_submission)
    else:
        passed = bool(rep.valid_submission and rep.above_median)

    return {
        "passed": passed,
        "score": round(pct, 5),
        "medal": medal,
        "valid_submission": bool(rep.valid_submission),
        "above_median": bool(rep.above_median),
        "any_medal": bool(rep.any_medal),
        "gold_medal": bool(rep.gold_medal),
        "silver_medal": bool(rep.silver_medal),
        "bronze_medal": bool(rep.bronze_medal),
        "metric_name": comp.grader.name,
        "raw_metric": rep.score,
        "is_lower_better": bool(rep.is_lower_better),
        "thresholds": {
            "median": rep.median_threshold,
            "bronze": rep.bronze_threshold,
            "silver": rep.silver_threshold,
            "gold": rep.gold_threshold,
        },
        "submission_path": str(sub_path),
    }


def _word_jaccard(s1: str, s2: str) -> float:
    a = set(str(s1).lower().split())
    b = set(str(s2).lower().split())
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _normalize_open_score(
    raw: float,
    *,
    lower_is_better: bool,
    baseline_val: float,
    pass_val: float,
    strong_val: float,
) -> float:
    """Map raw metric smoothly to [0, 1]: baseline->0.25, pass->0.60, strong->1.00."""
    if not np.isfinite(raw):
        return 0.0
    if lower_is_better:
        if raw >= baseline_val:
            return max(0.05, 0.25 * (baseline_val / max(raw, 1e-9)))
        if raw >= pass_val:
            span = max(1e-9, baseline_val - pass_val)
            return 0.25 + 0.35 * ((baseline_val - raw) / span)
        span = max(1e-9, pass_val - strong_val)
        return min(1.0, 0.60 + 0.40 * ((pass_val - raw) / span))
    else:
        if raw <= baseline_val:
            return max(0.05, 0.25 * max(0.0, raw) / max(abs(baseline_val), 1e-9))
        if raw <= pass_val:
            span = max(1e-9, pass_val - baseline_val)
            return 0.25 + 0.35 * ((raw - baseline_val) / span)
        span = max(1e-9, strong_val - pass_val)
        return min(1.0, 0.60 + 0.40 * ((raw - pass_val) / span))


def grade_open_competition(
    *,
    spec: dict[str, Any],
    labels_path: Path,
    ws: Path,
) -> dict[str, Any]:
    sub_path = _find_submission(ws)
    metric = str(spec["metric"])
    lower_is_better = bool(spec.get("lower_is_better", metric in ("log_loss", "rmse", "rmsle", "mae")))

    if sub_path is None:
        return {
            "passed": False,
            "score": 0.0,
            "medal": "missing",
            "valid_submission": False,
            "above_median": False,
            "any_medal": False,
            "metric_name": metric,
            "raw_metric": None,
            "error": "missing submission.csv",
        }
    if not labels_path.is_file():
        return {"passed": False, "score": 0.0, "medal": "error", "error": f"missing labels {labels_path}"}

    try:
        sub = pd.read_csv(sub_path)
        ans = pd.read_csv(labels_path)
    except Exception as exc:
        return {
            "passed": False,
            "score": 0.0,
            "medal": "invalid",
            "valid_submission": False,
            "metric_name": metric,
            "raw_metric": None,
            "error": f"csv read error: {exc}"[:250],
        }

    id_col = str(spec["id_col"])
    target_cols = list(spec["target_cols"])

    if id_col not in sub.columns:
        return {
            "passed": False,
            "score": 0.0,
            "medal": "invalid",
            "valid_submission": False,
            "metric_name": metric,
            "raw_metric": None,
            "error": f"missing id col '{id_col}', got {list(sub.columns)[:10]}",
        }
    missing_t = [c for c in target_cols if c not in sub.columns]
    if missing_t:
        return {
            "passed": False,
            "score": 0.0,
            "medal": "invalid",
            "valid_submission": False,
            "metric_name": metric,
            "raw_metric": None,
            "error": f"missing target col(s) {missing_t[:5]}, got {list(sub.columns)[:10]}",
        }
    if len(sub) != len(ans):
        return {
            "passed": False,
            "score": 0.0,
            "medal": "invalid",
            "valid_submission": False,
            "metric_name": metric,
            "raw_metric": None,
            "error": f"row count mismatch: got {len(sub)}, expected {len(ans)}",
        }

    sub_id = sub[id_col].astype(str)
    ans_id = ans[id_col].astype(str)
    if set(sub_id) != set(ans_id):
        return {
            "passed": False,
            "score": 0.0,
            "medal": "invalid",
            "valid_submission": False,
            "metric_name": metric,
            "raw_metric": None,
            "error": "submission IDs do not match test IDs",
        }
    sub = sub.assign(_id_key=sub_id).drop_duplicates("_id_key")
    ans = ans.assign(_id_key=ans_id)
    merged = ans[["_id_key", *target_cols]].merge(
        sub[["_id_key", *target_cols]], on="_id_key", suffixes=("_true", "_pred"), how="left"
    )

    try:
        if metric == "jaccard":
            yt = merged[f"{target_cols[0]}_true"].fillna("").astype(str).tolist()
            yp = merged[f"{target_cols[0]}_pred"].fillna("").astype(str).tolist()
            raw = float(np.mean([_word_jaccard(a, b) for a, b in zip(yt, yp)]))
        elif metric == "roc_auc":
            yt = merged[f"{target_cols[0]}_true"].values.astype(int)
            yp = merged[f"{target_cols[0]}_pred"].values.astype(float)
            if not np.isfinite(yp).all():
                raise ValueError("NaN/Inf in predictions")
            raw = float(roc_auc_score(yt, yp))
        elif metric == "multilabel_auc":
            aucs = []
            for tc in target_cols:
                yt = merged[f"{tc}_true"].values.astype(float)
                yp = merged[f"{tc}_pred"].values.astype(float)
                if not np.isfinite(yp).all():
                    raise ValueError(f"NaN/Inf in predictions for {tc}")
                mask = np.isfinite(yt)
                yt_m = yt[mask].astype(int)
                yp_m = yp[mask]
                if len(np.unique(yt_m)) == 2:
                    aucs.append(float(roc_auc_score(yt_m, yp_m)))
            raw = float(np.mean(aucs)) if aucs else 0.5
        elif metric == "log_loss":
            if len(target_cols) == 1:
                yt = merged[f"{target_cols[0]}_true"].values.astype(int)
                yp = np.clip(merged[f"{target_cols[0]}_pred"].values.astype(float), 1e-7, 1.0 - 1e-7)
                if not np.isfinite(yp).all():
                    raise ValueError("NaN/Inf in probabilities")
                raw = float(log_loss(yt, yp, labels=[0, 1]))
            else:
                yt_arr = merged[[f"{c}_true" for c in target_cols]].values.astype(float)
                yp_arr = merged[[f"{c}_pred" for c in target_cols]].values.astype(float)
                if not np.isfinite(yp_arr).all():
                    raise ValueError("NaN/Inf in multiclass probabilities")
                if yp_arr.min() < -1e-6:
                    raise ValueError("negative probability in submission")
                yp_arr = np.clip(yp_arr, 1e-7, 1.0)
                yp_arr = yp_arr / yp_arr.sum(axis=1, keepdims=True)
                y_cls = yt_arr.argmax(axis=1)
                raw = float(log_loss(y_cls, yp_arr, labels=list(range(len(target_cols)))))
        elif metric in ("accuracy", "macro_f1", "qwk"):
            if len(target_cols) > 1:
                yt = merged[[f"{c}_true" for c in target_cols]].values.argmax(axis=1)
                yp_arr = merged[[f"{c}_pred" for c in target_cols]].values.astype(float)
                if not np.isfinite(yp_arr).all():
                    raise ValueError("NaN/Inf in probabilities")
                yp = yp_arr.argmax(axis=1)
            else:
                yt_s = merged[f"{target_cols[0]}_true"]
                yp_s = merged[f"{target_cols[0]}_pred"]
                if yp_s.isna().any():
                    raise ValueError("NaN in predictions")
                if metric == "qwk":
                    yt = np.rint(yt_s.values.astype(float)).astype(int)
                    yp = np.rint(yp_s.values.astype(float)).astype(int)
                else:
                    yt = yt_s.astype(str).values
                    yp = yp_s.astype(str).values
            if metric == "accuracy":
                raw = float(accuracy_score(yt, yp))
            elif metric == "macro_f1":
                raw = float(f1_score(yt, yp, average="macro"))
            else:
                raw = float(cohen_kappa_score(yt, yp, weights="quadratic"))
        elif metric in ("rmse", "rmsle", "mae", "spearman"):
            vals = []
            for tc in target_cols:
                yt = merged[f"{tc}_true"].values.astype(float)
                yp = merged[f"{tc}_pred"].values.astype(float)
                if not np.isfinite(yp).all():
                    raise ValueError(f"NaN/Inf in predictions for {tc}")
                if metric == "rmse":
                    vals.append(float(np.sqrt(mean_squared_error(yt, yp))))
                elif metric == "rmsle":
                    vals.append(float(np.sqrt(mean_squared_error(np.log1p(np.clip(yt, 0, None)), np.log1p(np.clip(yp, 0, None))))))
                elif metric == "mae":
                    vals.append(float(mean_absolute_error(yt, yp)))
                elif metric == "spearman":
                    r = float(spearmanr(yt, yp).statistic)
                    vals.append(0.0 if not np.isfinite(r) else r)
            raw = float(np.mean(vals))
        else:
            raise ValueError(f"Unsupported metric: {metric}")
    except Exception as exc:
        return {
            "passed": False,
            "score": 0.0,
            "medal": "invalid",
            "valid_submission": False,
            "above_median": False,
            "any_medal": False,
            "metric_name": metric,
            "raw_metric": None,
            "error": str(exc)[:300],
        }

    baseline_val = float(spec["baseline_threshold"])
    pass_val = float(spec["pass_threshold"])
    strong_val = float(spec["strong_threshold"])

    passed = bool(raw <= pass_val if lower_is_better else raw >= pass_val)
    strong = bool(raw <= strong_val if lower_is_better else raw >= strong_val)
    norm_score = _normalize_open_score(
        raw,
        lower_is_better=lower_is_better,
        baseline_val=baseline_val,
        pass_val=pass_val,
        strong_val=strong_val,
    )
    if strong:
        medal = "gold"
    elif passed:
        medal = "bronze" if norm_score >= 0.78 else "above_median"
    else:
        medal = "valid_below_median"

    return {
        "passed": passed,
        "score": round(norm_score, 5),
        "medal": medal,
        "valid_submission": True,
        "above_median": passed,
        "any_medal": medal in ("bronze", "silver", "gold"),
        "metric_name": metric,
        "raw_metric": round(raw, 5),
        "is_lower_better": lower_is_better,
        "thresholds": {
            "baseline": baseline_val,
            "pass": pass_val,
            "strong": strong_val,
        },
        "submission_path": str(sub_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("official", "open"), required=True)
    ap.add_argument("--ws", required=True, help="Agent workspace directory.")
    ap.add_argument("--competition-id", help="Official MLE-bench competition id.")
    ap.add_argument("--data-dir", help="Prepared MLE-bench root dir.")
    ap.add_argument("--mlebench-repo", default="/tmp/openai_mlebench")
    ap.add_argument("--pass-level", default="above_median", choices=("valid", "above_median", "any_medal"))
    ap.add_argument("--spec-json", help="Open competition spec JSON path.")
    ap.add_argument("--labels", help="Open competition hidden labels CSV path.")
    args = ap.parse_args()

    ws = Path(args.ws).resolve()
    if args.mode == "official":
        res = grade_official_mlebench(
            competition_id=str(args.competition_id),
            data_dir=Path(args.data_dir).resolve(),
            ws=ws,
            mlebench_repo=Path(args.mlebench_repo).resolve(),
            pass_level=args.pass_level,
        )
    else:
        spec = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
        res = grade_open_competition(spec=spec, labels_path=Path(args.labels).resolve(), ws=ws)

    print(json.dumps(res, indent=2))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
