#!/usr/bin/env python3
"""Independent hidden-label verifier for all 6 families of `examples/ml_suite`.

Outputs JSON `{"passed": bool, "score": float_in_0_1, ...}` parsed automatically by `btls run --verify`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def evaluate_prediction(spec: dict[str, Any], ws: Path, label_path: Path) -> dict[str, Any]:
    pred_p = ws / "predictions.csv"
    if not pred_p.is_file():
        return {"passed": False, "score": 0.0, "error": "missing predictions.csv"}
    if not label_path.is_file():
        return {"passed": False, "score": 0.0, "error": f"missing hidden labels {label_path}"}

    labels = pd.read_csv(label_path)
    try:
        df = pd.read_csv(pred_p)
    except Exception as exc:
        return {"passed": False, "score": 0.0, "error": f"failed reading predictions.csv: {exc}"}

    id_col = spec["id_col"]
    if id_col not in df.columns:
        # Allow generic `id` column for timeseries_panel
        if spec["family"] == "timeseries_panel" and "id" in df.columns:
            df = df.rename(columns={"id": id_col})
        else:
            return {"passed": False, "score": 0.0, "error": f"missing id col '{id_col}', got {list(df.columns)}"}

    if len(df) != len(labels):
        return {"passed": False, "score": 0.0, "error": f"row count mismatch: got {len(df)}, expected {len(labels)}"}

    kind = spec["kind"]
    has_pipe = (ws / "pipeline.py").is_file()

    if kind == "binary":
        if "prob" not in df.columns:
            return {"passed": False, "score": 0.0, "error": f"missing 'prob' column, got {list(df.columns)}"}
        m = labels.merge(df[[id_col, "prob"]], on=id_col, how="left")
        raw_p = m["prob"].values.astype(float)
        if np.isnan(raw_p).any() or not np.isfinite(raw_p).all():
            return {"passed": False, "score": 0.0, "error": "NaN/Inf in prob"}
        if raw_p.min() < -1e-6 or raw_p.max() > 1.0 + 1e-6:
            return {"passed": False, "score": 0.0, "error": f"prob out of [0,1]: [{raw_p.min()}, {raw_p.max()}]"}
        y = m["target"].values.astype(int)
        p = np.clip(raw_p, 1e-6, 1.0 - 1e-6)
        roc = float(roc_auc_score(y, p))
        pr = float(average_precision_score(y, p))
        brier = float(brier_score_loss(y, p))
        score = round(0.5 * roc + 0.5 * pr, 5)
        passed = bool(roc >= 0.72 and has_pipe)
        return {
            "passed": passed,
            "score": score,
            "roc_auc": round(roc, 5),
            "pr_auc": round(pr, 5),
            "brier": round(brier, 5),
            "has_pipeline": has_pipe,
        }

    if kind == "multiclass":
        k = int(spec["n_classes"])
        pcols = [f"p{i}" for i in range(k)]
        if not set(pcols).issubset(df.columns):
            return {"passed": False, "score": 0.0, "error": f"missing {pcols}, got {list(df.columns)}"}
        m = labels.merge(df[[id_col, *pcols]], on=id_col, how="left")
        arr = m[pcols].values.astype(float)
        if np.isnan(arr).any() or not np.isfinite(arr).all():
            return {"passed": False, "score": 0.0, "error": "NaN/Inf in multiclass probs"}
        row_sums = arr.sum(axis=1)
        if np.abs(row_sums - 1.0).max() > 0.05:
            return {"passed": False, "score": 0.0, "error": f"probs do not sum to 1 (max err {np.abs(row_sums-1).max():.4f})"}
        probs = np.clip(arr, 1e-7, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        y = m["target"].values.astype(int)
        yhat = probs.argmax(axis=1)
        acc = float(accuracy_score(y, yhat))
        f1 = float(f1_score(y, yhat, average="macro"))
        ll = float(log_loss(y, probs, labels=list(range(k))))
        score = round(0.5 * acc + 0.5 * f1, 5)
        min_acc = 0.60 if spec["family"] == "timeseries_panel" else 0.52
        passed = bool(acc >= min_acc and has_pipe)
        return {
            "passed": passed,
            "score": score,
            "accuracy": round(acc, 5),
            "macro_f1": round(f1, 5),
            "log_loss": round(ll, 5),
            "has_pipeline": has_pipe,
        }

    # Regression
    if "pred" not in df.columns:
        return {"passed": False, "score": 0.0, "error": f"missing 'pred' column, got {list(df.columns)}"}
    m = labels.merge(df[[id_col, "pred"]], on=id_col, how="left")
    yhat = m["pred"].values.astype(float)
    if np.isnan(yhat).any() or not np.isfinite(yhat).all():
        return {"passed": False, "score": 0.0, "error": "NaN/Inf in pred"}
    y = m["target"].values.astype(float)

    if spec.get("target_scale") == "log_skewed":
        ly = np.log1p(np.clip(y, 0.0, None))
        lp = np.log1p(np.clip(yhat, 0.0, None))
        r2 = float(r2_score(ly, lp))
        rmsle = float(np.sqrt(mean_squared_error(ly, lp)))
        score = round(max(0.0, min(1.0, r2)), 5)
        passed = bool(score >= 0.58 and has_pipe)
        return {
            "passed": passed,
            "score": score,
            "log_r2": round(r2, 5),
            "rmsle": round(rmsle, 5),
            "has_pipeline": has_pipe,
        }

    r2 = float(r2_score(y, yhat))
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))
    score = round(max(0.0, min(1.0, r2)), 5)
    passed = bool(score >= 0.58 and has_pipe)
    return {
        "passed": passed,
        "score": score,
        "r2": round(r2, 5),
        "rmse": round(rmse, 5),
        "has_pipeline": has_pipe,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-json", required=True, help="Path to single task spec JSON.")
    ap.add_argument("--ws", required=True, help="Agent workspace path.")
    ap.add_argument("--labels", required=True, help="Hidden labels CSV path.")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec_json).read_text(encoding="utf-8"))
    res = evaluate_prediction(spec, Path(args.ws), Path(args.labels))
    print(json.dumps(res, indent=2))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
