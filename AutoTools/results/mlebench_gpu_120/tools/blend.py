"""Blend saved OOF/test prediction arrays into ONE validated submission (metric-aware).

    from tools.blend import discover, blend, run
    pairs = discover((".", "oof", "work"))      # {'lgbm': ('oof_lgbm.npy', 'test_lgbm.npy'), ...}
    r = run(data_dir='data', metric='auto').print()   # blend -> submission/submission.csv
    python -m tools.blend --dir . --metric auto

Why: 34/48 past tasks re-wrote a blend script by hand (`rankdata` + greedy loop or a Nelder-Mead
log-loss fit), and rank-averaging silently wrecks a `log_loss` grader (uniform-ish probs) while
plain probability averaging wrecks AUC-free log-loss calibration. Here the blend space follows
the metric: probability matrices/vectors are averaged in log space + one temperature fit,
regression in raw space; greedy forward selection with replacement (Caruana) picks and weights
the models on OOF, rows a model never filled (all-zero OOF) are masked out, and the winner is
written through `submission.write` so ids/columns stay grader-valid.
Never trains models: it only reads `*oof*.npy` / `*test*|*pred*|*pt*.npy` pairs you already saved.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from tools.dataio import find_file, read_table
from tools.submission import contract, write

DEFAULT_OUT = "submission/submission.csv"
OOF_KEYS = ("oof",)
TEST_KEYS = ("test", "pred", "pte", "pt", "testp")
_SKIP = ("blend", "ens", "stack", "final", "sub")  # avoid feeding blend outputs back in
_EPS = 1e-7


@dataclass
class BlendResult:
    ok: bool
    path: str = ""
    metric: str = ""
    cv: float = float("nan")
    weights: dict = field(default_factory=dict)
    per_model: dict = field(default_factory=dict)
    rows_used: int = 0
    seconds: float = 0.0
    problems: tuple = ()

    def text(self) -> str:
        head = (f"[blend] {'OK' if self.ok else 'FAIL'} metric={self.metric} cv={self.cv:.5f} "
                f"rows={self.rows_used} {self.seconds:.1f}s -> {self.path}")
        ws = ", ".join(f"{k}={v:.2f}" for k, v in self.weights.items())
        det = f"\n  per-model: {self.per_model}\n  weights: {ws}"
        return head + det + "".join(f"\n  PROBLEM: {p}" for p in self.problems)

    def print(self) -> "BlendResult":
        print(self.text(), flush=True)
        return self


# ---------------------------------------------------------------- discovery
def _tag(stem: str, keys: tuple) -> Optional[str]:
    """`oof_lgb` / `lgb_oof` / `oof` -> tag ('lgb' / 'lgb' / ''); None when not that kind."""
    s = stem.lower()
    for k in keys:
        if s == k:
            return ""
        if s.startswith(k + "_"):
            return s[len(k) + 1:]
        if s.endswith("_" + k):
            return s[:-(len(k) + 1)]
    return None


def discover(dirs: Any = (".",)) -> dict:
    """Map tag -> (oof_path, test_path) for the .npy pairs found in ``dirs`` (non-recursive)."""
    oofs: dict = {}
    tests: dict = {}
    for d in ([dirs] if isinstance(dirs, (str, Path)) else dirs):
        dp = Path(d)
        if not dp.is_dir():
            continue
        for f in sorted(dp.glob("*.npy")):
            if (t := _tag(f.stem, OOF_KEYS)) is not None:
                oofs.setdefault(t, str(f))
            elif (t := _tag(f.stem, TEST_KEYS)) is not None:
                tests.setdefault(t, str(f))
    return {t: (oofs[t], tests[t]) for t in oofs
            if t in tests and not any(k in t for k in _SKIP)}


# ---------------------------------------------------------------- metric / space
def _resolve_metric(metric: str, arr: np.ndarray) -> str:
    """auto: probability matrix/vector -> 'logloss' (safe for AUC too), else 'rmse'."""
    if metric and metric != "auto":
        return {"log": "logloss", "log_loss": "logloss", "auc": "auc", "roc_auc": "auc",
                "rmse": "rmse", "mse": "rmse", "regression": "rmse"}.get(metric.lower(), metric)
    v = np.asarray(arr, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if np.asarray(arr).ndim == 2 and np.asarray(arr).shape[1] > 1:
        return "logloss"
    return "logloss" if v.size and v.min() >= -1e-9 and v.max() <= 1 + 1e-9 else "rmse"


def _mode(arr: np.ndarray, metric: str) -> str:
    """Working space: 'logp' (prob matrix), 'logit' (prob vector) or 'raw' (regression)."""
    a = np.asarray(arr, dtype=float)
    if metric == "rmse":
        return "raw"
    return "logp" if (a.ndim == 2 and a.shape[1] > 1) else "logit"


def _to_work(a: Any, mode: str) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim > 1 and mode == "logp":
        p = np.clip(np.nan_to_num(a, nan=0.0), _EPS, None)
        return np.log(p / p.sum(axis=1, keepdims=True))
    if mode == "logit":
        v = np.clip(np.nan_to_num(a.ravel(), nan=0.5), _EPS, 1 - _EPS)
        return np.log(v / (1 - v))
    return np.nan_to_num(a)


def _from_work(z: np.ndarray, mode: str) -> np.ndarray:
    if mode == "logp":
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)
    if mode == "logit":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    return z


def _score(z: np.ndarray, y: np.ndarray, mode: str, metric: str) -> float:
    try:
        p = _from_work(z, mode)
        if metric == "rmse":
            return float(np.sqrt(np.mean((p.ravel() - y) ** 2)))
        from sklearn.metrics import log_loss, roc_auc_score
        if metric == "auc":
            return float(roc_auc_score(y, p[:, -1] if p.ndim == 2 else p))
        if p.ndim == 2:
            return float(log_loss(y, p, labels=list(range(p.shape[1]))))
        return float(log_loss(y, p))
    except Exception:
        return float("nan")


_SIGN = {"logloss": -1.0, "auc": 1.0, "rmse": -1.0}  # lower-is-better metrics are negated


def _util(z: np.ndarray, y: np.ndarray, mode: str, metric: str) -> float:
    """Comparison-friendly score: higher is ALWAYS better (logloss/rmse negated; NaN kept)."""
    v = _score(z, y, mode, metric)
    return float(_SIGN.get(metric, -1.0) * v) if np.isfinite(v) else float("nan")


def _probe(oofs: dict, n_y: Optional[int] = None) -> np.ndarray:
    """Shape-representative OOF array: 2-D prob matrix > other <=2-D > anything (3-D helpers such
    as `(n_folds, n, k)` stacks must never decide the metric / label encoding)."""
    c = [np.asarray(oofs[k]) for k in sorted(oofs)
         if np.asarray(oofs[k]).ndim <= 2 and (n_y is None or len(oofs[k]) == n_y)]
    if c:
        return np.asarray(next((a for a in c if a.ndim == 2 and a.shape[1] > 1), c[0]), dtype=float)
    return np.asarray(oofs[sorted(oofs)[0]], dtype=float) if oofs else np.zeros(1)


def _rows_ok(a: np.ndarray, mode: str) -> np.ndarray:
    """Rows a model actually filled (all-zero OOF rows mean 'fold skipped'/no prediction)."""
    a = np.asarray(a, dtype=float)
    ok = np.isfinite(a).all(axis=1) if a.ndim == 2 else np.isfinite(a.ravel())
    if mode == "logp":
        ok &= np.asarray(a, dtype=float).sum(axis=1) > 1e-6
    return ok


# ---------------------------------------------------------------- blending
def blend(oofs: dict, tests: dict, y: Any, metric: str = "auto", rounds: int = 25,
          temperature: bool = True) -> tuple:
    """Greedy weighted (Caruana) blend in a metric-appropriate space.

    Returns ``(weights, blended_test, info)``: ``weights`` = {tag: share}, ``blended_test`` is on
    the original prediction scale (probabilities for logloss/auc), ``info`` carries cv/per_model.
    Models whose OOF length != ``len(y)`` or with >2 dims are skipped (listed in info['skipped']).
    """
    y = np.asarray(y)
    names, skipped, Z, T = [], {}, {}, {}
    metric = _resolve_metric(metric, _probe(oofs, len(y)))
    for n in sorted(oofs):
        if n not in tests:
            continue
        o, t = np.asarray(oofs[n], dtype=float), np.asarray(tests[n], dtype=float)
        if o.ndim > 2 or t.ndim > 2 or len(o) != len(y) or len(t) == 0:
            skipped[n] = f"shape oof{o.shape}/test{t.shape} vs y{len(y)}"
            continue
        Z[n], T[n] = _to_work(o, _mode(o, metric)), _to_work(t, _mode(o, metric))
        names.append(n)
    if not names:
        raise ValueError(f"no usable oof/test pairs ({skipped or 'none discovered'})")
    mode = _mode(np.asarray(oofs[names[0]], dtype=float), metric)
    if any(_mode(np.asarray(oofs[n], dtype=float), metric) != mode for n in names):
        names = [n for n in names if _mode(np.asarray(oofs[n], dtype=float), metric) == mode]
    mask = np.ones(len(y), dtype=bool)
    for n in names:
        mask &= _rows_ok(np.asarray(oofs[n], dtype=float), mode)
    if mask.sum() < 20:  # nobody filled most rows -> trust the union instead
        mask = np.zeros(len(y), dtype=bool)
        for n in names:
            mask |= _rows_ok(np.asarray(oofs[n], dtype=float), mode)
    yy = y[mask]
    per = {n: round(_score(Z[n][mask], yy, mode, metric), 5) for n in names}
    cur, curT, picks, best, since = np.zeros_like(Z[names[0]]), np.zeros_like(T[names[0]]), [], -np.inf, 0
    best_picks: list = []
    for it in range(max(1, rounds)):
        s, n = max(((_util((cur * it + Z[m][mask]) / (it + 1), yy, mode, metric)), m) for m in names)
        if not np.isfinite(s):
            break
        cur, curT, picks = (cur * it + Z[n]) / (it + 1), (curT * it + T[n]) / (it + 1), picks + [n]
        if s > best + 1e-7:
            best, best_picks, since = s, list(picks), 0
        else:  # weights count per pick -> rebuild the best state (same greedy average)
            since += 1
            if since >= 3 and it >= 2:
                break
    if not best_picks:  # every model scored NaN (labels vs OOF mismatch) -> equal weights, no crash
        best_picks = list(names)
    counts = pd.Series(best_picks).value_counts()
    picks, cur, curT = list(best_picks), None, None
    for n, k in counts.items():  # exact replay of the winning weights
        w = float(k) / len(picks)
        cur = w * Z[n] if cur is None else cur + w * Z[n]
        curT = w * T[n] if curT is None else curT + w * T[n]
    scale, best_v = 1.0, best
    if temperature and mode != "raw" and metric != "rmse":
        for cand in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5):  # 1-param calibration on OOF
            v = _util(cur[mask] * cand, yy, mode, metric)
            if np.isfinite(v) and v > best_v + 1e-9:
                best_v, scale = v, cand
    cv = _score(cur[mask] * scale, yy, mode, metric)
    info = {"metric": metric, "mode": mode, "cv": cv, "temperature": scale, "per_model": per,
            "skipped": skipped, "picks": picks, "rows_used": int(mask.sum()),
            "unscored": bool(not np.isfinite(best)),
            "weights": {n: round(float(k) / len(picks), 4) for n, k in counts.items()}}
    return info["weights"], _from_work(curT * scale, mode), info


def _to_targets(arr: np.ndarray, n_targets: int) -> np.ndarray:
    """Fit the blended prediction onto the sample's target columns (binary 2-col -> positive col)."""
    a = np.asarray(arr, dtype=float)
    if n_targets == 1:
        return a[:, 1] if (a.ndim == 2 and a.shape[1] == 2) else (a if a.ndim == 1 else a[:, -1])
    if a.ndim == 2 and a.shape[1] == n_targets:
        return a
    raise ValueError(f"blended shape {a.shape} does not match {n_targets} target columns")


def run(data_dir: str | Path = "data", dirs: Any = (".", "oof", "work", "preds"),
        out: str | Path = DEFAULT_OUT, metric: str = "auto", names: Optional[list] = None,
        rounds: int = 25, verbose: bool = True) -> BlendResult:
    """Discover OOF/test pairs, blend them, write + validate the submission. Never raises."""
    t0 = time.time()
    problems: list = []
    try:
        c = contract(data_dir)
        tr_p = find_file("train", data_dir)
        train = read_table(tr_p) if tr_p is not None else None
        if train is None:
            raise FileNotFoundError("no train table under data/ -> cannot score a blend on OOF")
        label = next((q for q in c["target_cols"] if q in train.columns),
                     [q for q in train.columns if q not in set(c["id_cols"])][-1])
        y_raw = train[label].to_numpy()
        pairs = discover(dirs)
        if names is not None:
            pairs = {k: v for k, v in pairs.items() if k in set(names)}
        if not pairs:
            raise FileNotFoundError(f"no oof/test .npy pairs found in {list(dirs)}")
        oofs = {k: np.load(v[0]) for k, v in pairs.items()}
        tests = {k: np.load(v[1]) for k, v in pairs.items()}
        probe = _probe(oofs, len(y_raw))
        y = (pd.factorize(pd.Series(y_raw), sort=True)[0] if _mode(probe, _resolve_metric(metric, probe)) == "logp"
             else pd.to_numeric(pd.Series(y_raw), errors="coerce").to_numpy(dtype=float))
        weights, test_pred, info = blend(oofs, tests, y, metric=metric, rounds=rounds)
        if info.get("unscored"):
            problems.append("no model scored on OOF (labels/OOF mismatch) -> equal-weight average")
        n_t = len(c["target_cols"])
        if info["mode"] == "logp" and test_pred.shape[1] != n_t:
            problems.append(f"blend has {test_pred.shape[1]} classes, sample wants {n_t}")
        arr = _to_targets(test_pred, n_t)
        rep = write(arr, data_dir, out=out, verbose=False)
        res = BlendResult(bool(rep.ok), str(rep.info.get("path") or out), info["metric"],
                          float(info["cv"]), info["weights"], info["per_model"], info["rows_used"],
                          time.time() - t0, tuple(problems) + tuple(rep.problems))
    except Exception as exc:  # a blend is optional -- report, never blow up the run
        res = BlendResult(False, "", str(metric), seconds=time.time() - t0,
                          problems=tuple(problems) + (f"{type(exc).__name__}: {exc}",))
    if verbose:
        res.print()
    return res


def main(argv: Optional[list] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m tools.blend")
    ap.add_argument("--data", default="data")
    ap.add_argument("--dir", action="append", default=None, help="folder holding oof/test .npy pairs")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--metric", default="auto", help="auto|logloss|auc|rmse")
    ap.add_argument("--names", default=None, help="comma list of tags to use")
    ap.add_argument("--rounds", type=int, default=25)
    a = ap.parse_args(argv)
    r = run(a.data, tuple(a.dir) if a.dir else (".", "oof", "work", "preds"), a.out, a.metric,
            [s.strip() for s in a.names.split(",")] if a.names else None, a.rounds)
    return 0 if r.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
