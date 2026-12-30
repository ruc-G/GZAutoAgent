"""Guaranteed-valid submission FIRST, in seconds — the task clock (a few minutes) kills slow runs.

    from tools.safety import ensure, baseline
    ensure(summary=True).print()      # ~1s: data overview + trivial prior fill -> valid CSV
    baseline(budget_s=90).print()     # ~10-40s: quick model (text->tfidf+linear, tabular->lgbm,
                                      # media folders -> tools.media, .npz -> tools.arrays)

Why: past tasks burned the clock and ended with no submission (= score 0); `ensure()` never fails,
`baseline()` stays inside its budget and falls back to `ensure()`.
"""
from __future__ import annotations

import argparse
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from tools.dataio import find_file, read_table, summarize
from tools.submission import contract, validate, write

DEFAULT_OUT = "submission/submission.csv"
_TEXT_MIN_LEN = 20.0  # mean string length above this => treat the column as free text
_PATH_RE = r"(path|file|filename|image|img|url|dir|folder)"
_ID_NAME = re.compile(r"(^|_)(id|uuid|index|idx|key)$", re.I)
_TABLE_EXT = (".csv", ".tsv", ".parquet", ".feather", ".jsonl", ".json", ".csv.gz", ".tsv.gz")


@dataclass
class Result:
    ok: bool
    method: str
    seconds: float
    path: str
    cv: Optional[float] = None
    n_rows: int = 0
    fallback: bool = False
    problems: tuple = ()

    def text(self) -> str:
        head = (f"[safety] {'OK' if self.ok else 'FAIL'} method={self.method} {self.seconds:.1f}s "
                f"rows={self.n_rows} -> {self.path}" + (f" holdout={self.cv:.4f}" if self.cv is not None else "")
                + (" (fallback=trivial fill)" if self.fallback else ""))
        return head + "".join(f"\n  PROBLEM: {p}" for p in self.problems)

    def print(self) -> None:
        print(self.text(), flush=True)


def _finish(res: "Result", verbose: bool, summary: bool = False,
            data_dir: str | Path = "data") -> "Result":
    """Shared tail: optional dataio overview + the one-line result print."""
    if verbose:
        summary and print(summarize(data_dir), flush=True)
        res.print()
    return res


# ---------------------------------------------------------------- shared helpers
def _read_table(path: Optional[Path], nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
    """Read a tabular file; ``None`` for arrays/folders or unreadable files (never raises)."""
    if path is None or not str(path).lower().endswith(_TABLE_EXT):
        return None
    try:
        return read_table(path, nrows=nrows)
    except Exception:
        return None


def _label_col(train: pd.DataFrame, test: Optional[pd.DataFrame], c: dict) -> str:
    """Train column holding the target (its name often differs from the sample's, e.g. `class`)."""
    for t in c["target_cols"]:
        if t in train.columns:
            return t
    ids = set(c["id_cols"])
    if test is not None:
        extra = [q for q in train.columns if q not in ids and q not in set(test.columns)]
        if extra:
            return extra[-1]
    rest = [q for q in train.columns if q not in ids]
    return rest[-1] if rest else train.columns[-1]


def _trivial(c: dict, train: Optional[pd.DataFrame], label: Optional[str]) -> np.ndarray:
    """Contract-shaped constant prediction: prior mean/median per column, uniform for class blocks."""
    tcols, n = c["target_cols"], c["n_rows"]
    if len(tcols) > 1:  # one prob column per class -> uniform
        return np.full((n, len(tcols)), 1.0 / len(tcols), dtype=float)
    kind = c["kinds"].get(tcols[0], "prob") if tcols else "prob"
    col = np.full(n, 0.5, dtype=float)
    s = (pd.to_numeric(train[label], errors="coerce").dropna()
         if train is not None and label and label in train.columns else pd.Series(dtype=float))
    if len(s) and kind in ("prob", "bool"):  # prior mean for prob/bool, median for regression
        lo, hi = (0.0, 1.0) if s.min() >= 0 and s.max() <= 1 else (s.min(), s.max())
        v = float(s.mean()) if s.nunique() > 2 else float((s > (lo + hi) / 2).mean() or 0.5)
        col[:] = np.clip(v, 0.01, 0.99) if kind == "prob" else float(v > 0.5)
    elif len(s) and kind == "num":
        col[:] = float(s.median())
    return col.astype(bool).astype(float) if kind == "bool" else col


def ensure(data_dir: str | Path = "data", out: str | Path = DEFAULT_OUT, force: bool = False,
           sample: Optional[str | Path] = None, summary: bool = False,
           verbose: bool = True) -> Result:
    """Write a contract-valid trivial submission in ~1s (never score 0). Idempotent unless ``force``."""
    t0 = time.time()
    if not force and Path(out).exists() and validate(out, data_dir).ok:
        return _finish(Result(True, "existing", time.time() - t0, str(out)), verbose, summary, data_dir)
    try:
        c = contract(data_dir, sample)
        tr_p, te_p = find_file("train", data_dir), find_file("test", data_dir)
        train = _read_table(tr_p, nrows=50000)
        test = _read_table(te_p, nrows=5)
        label = _label_col(train, test, c) if train is not None else None
        preds = _trivial(c, train, label)
        rep = write(preds, data_dir, out=out, sample=sample, verbose=False)
        res = Result(bool(rep.ok), "trivial-fill", time.time() - t0, str(out),
                     n_rows=c["n_rows"], problems=tuple(rep.problems))
    except Exception as exc:  # never raise from the safety net
        res = Result(False, "trivial-fill", time.time() - t0, str(out),
                     problems=(f"{type(exc).__name__}: {exc}",))
    return _finish(res, verbose, summary, data_dir)


# ---------------------------------------------------------------- quick bounded model
def _as_str(s: pd.Series) -> pd.Series:
    """Pandas-3 safe string view: missing values become a plain marker string, never NaN."""
    return s.astype("string").fillna("__na__").map(str)


def _is_path_col(name: str, s: pd.Series) -> bool:
    if re.search(_PATH_RE, str(name), re.I):
        return True
    v = s.head(200)
    return bool(len(v)) and float(v.map(lambda x: "/" in str(x) or "\\" in str(x)).mean()) > 0.8


def _id_like(name: str, s: pd.Series) -> bool:
    """Row id: id-ish name, 0..n index dump, or near-unique *string* col (near-unique floats are
    features, never ids)."""
    if _ID_NAME.search(str(name)):
        return True
    if len(s) <= 20 or s.nunique() < 0.98 * len(s):
        return False
    if not pd.api.types.is_numeric_dtype(s):
        return True
    v = np.sort(pd.to_numeric(s, errors="coerce").dropna().unique())
    return bool(len(v) and np.allclose(v, np.round(v)) and v[0] in (0, 1) and v[-1] - v[0] == len(v) - 1)


def _split_cols(train: pd.DataFrame, test: pd.DataFrame, label: str, c: dict) -> tuple:
    """Split feature columns into numerics / low-cardinality categories / free text."""
    feats = [q for q in train.columns if q != label and q in set(test.columns)
             and not _is_path_col(q, train[q])]
    num, cat, text = [], [], []
    for q in feats:
        s = train[q]
        if pd.api.types.is_numeric_dtype(s):
            num.extend([] if _id_like(q, s) else [q])
            continue
        v = _as_str(s)
        if float(v.str.len().mean() or 0.0) > _TEXT_MIN_LEN:
            text.append(q)
        elif not _id_like(q, v):
            cat.append(q)
    return num, cat, text


def _media_join(train: pd.DataFrame, test: pd.DataFrame, data_dir: str | Path, ids: list,
                budget_s: float = 25.0) -> Optional[tuple]:
    """Attach per-file audio/image features (tools.media) when the csv only carries paths (media
    tasks: hand-rolled wav/jpeg loops ran out of clock). Returns (train, test, family) or None."""
    from tools import media

    d = Path(data_dir)
    pc = next((q for q in train.columns if _is_path_col(q, train[q])), None)
    cands = [d] + ([d / Path(str(train[pc].dropna().iloc[0])).parent]
                   if pc is not None and len(train[pc].dropna()) else [])
    src, info = next(((c, i) for c in cands if c.exists() and (i := media.probe(c))["n"] >= 10),
                     (None, {}))
    fn = {"audio": media.audio_frame, "image": media.image_frame}.get(info.get("family", ""))
    if src is None or fn is None:
        return None
    fr = fn(src, n_max=4000, budget_s=budget_s).drop(columns=["rel"], errors="ignore")
    if fr.empty:
        return None
    fr["_mk"] = fr["key"].map(lambda x: Path(str(x)).stem)
    out = []
    for df in (train, test):
        k = (df[pc].astype(str).map(lambda x: Path(x).stem) if pc is not None and pc in df.columns
             else df[ids[0]].astype(str) if ids and ids[0] in df.columns else pd.Series("", index=df.index))
        out.append(df.assign(_mk=k).merge(fr, on="_mk", how="left").drop(columns=["_mk"]))
    return out[0], out[1], info["family"]


def _numeric_block(train: pd.DataFrame, test: pd.DataFrame, cols: list) -> tuple:
    a = train[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    b = test[cols].apply(pd.to_numeric, errors="coerce").astype(float)
    med = a.median(numeric_only=True)
    a, b = a.fillna(med).fillna(0.0), b.fillna(med).fillna(0.0)
    return a.to_numpy(), b.to_numpy()


def _coded_block(train: pd.DataFrame, test: pd.DataFrame, cols: list) -> tuple:
    a, b = [], []
    for q in cols:
        st, se = _as_str(train[q]), _as_str(test[q])
        levels = sorted(set(st.unique()) | set(se.unique()))
        a.append(pd.Categorical(st, categories=levels).codes.astype(float))
        b.append(pd.Categorical(se, categories=levels).codes.astype(float))
    A = np.vstack(a).T if a else np.zeros((len(train), 0))
    B = np.vstack(b).T if b else np.zeros((len(test), 0))
    return A, B


def _design(train: pd.DataFrame, test: pd.DataFrame, num: list, cat: list, text: list) -> tuple:
    """(train_matrix, test_matrix, is_sparse_text) — dense numerics/codes or TF-IDF(+numerics)."""
    blocks_tr, blocks_te = [], []
    for cols, block in ((num, _numeric_block), (cat, _coded_block)):
        if cols:
            a, b = block(train, test, cols)
            blocks_tr.append(a); blocks_te.append(b)
    if text:
        from scipy import sparse
        from sklearn.feature_extraction.text import TfidfVectorizer
        docs = [train[text].apply(_as_str).agg(" ".join, axis=1),
                test[text].apply(_as_str).agg(" ".join, axis=1)]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000,
                              sublinear_tf=True, strip_accents="unicode")
        blocks_tr = [sparse.csr_matrix(vec.fit_transform(docs[0]))] + [sparse.csr_matrix(x) for x in blocks_tr]
        blocks_te = [sparse.csr_matrix(vec.transform(docs[1]))] + [sparse.csr_matrix(x) for x in blocks_te]
        return sparse.hstack(blocks_tr).tocsr(), sparse.hstack(blocks_te).tocsr(), True
    return ((np.hstack(blocks_tr) if blocks_tr else np.zeros((len(train), 0))),
            (np.hstack(blocks_te) if blocks_te else np.zeros((len(test), 0))), False)


def _task_kind(y: np.ndarray) -> str:
    """regression only when the target is numeric; string labels are classification (any #classes)."""
    yn, ys = pd.to_numeric(pd.Series(y), errors="coerce"), pd.Series(y)
    v = yn.dropna()
    reg = len(v) >= 0.95 * len(ys) and (ys.nunique() > 20 or not np.allclose(v, np.round(v)))
    return "regression" if reg else ("binary" if ys.nunique() <= 2 else "multiclass")


def _fit_predict(Xtr: np.ndarray, y: np.ndarray, Xte: np.ndarray, kind: str,
                 sparse_text: bool, budget_s: float = 90.0) -> tuple:
    """Fit one cheap model -> (test_preds, holdout_score). Classification preds are probabilities.
    The refit-on-everything pass is skipped when the holdout fit already spent the budget."""
    t0 = time.time()
    from sklearn.model_selection import train_test_split
    strat = y if kind != "regression" else None
    try:
        Xa, Xb, ya, yb = train_test_split(Xtr, y, test_size=0.2, random_state=0, stratify=strat)
    except ValueError:
        Xa, Xb, ya, yb = train_test_split(Xtr, y, test_size=0.2, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _model(kind, sparse_text, Xtr, int(pd.Series(y).nunique()))
        model.fit(Xa, ya)
        pred_b = model.predict_proba(Xb) if hasattr(model, "predict_proba") else model.predict(Xb)
        sc = _score(kind, yb, pred_b)
        if time.time() - t0 < 0.55 * budget_s:
            model.fit(Xtr, y)  # refit on everything: same cheap model, better test preds
        out = model.predict_proba(Xte) if hasattr(model, "predict_proba") else model.predict(Xte)
    return np.asarray(out, dtype=float), sc


def _model(kind: str, sparse_text: bool, X, n_classes: int = 2) -> Any:
    """Cheapest strong-enough estimator: linear on wide/sparse text or many-class targets (trees
    cost n_estimators*n_classes -> 99-class fits ate 25s of an 8s budget), trees on dense binary/reg."""
    many = kind != "regression" and n_classes > 8
    if sparse_text or X.shape[1] > 2000 or many:
        from sklearn.linear_model import LogisticRegression, Ridge
        if kind == "regression":
            return Ridge(alpha=1.0)
        if many:  # dense unscaled features need scaling first (skipped for sparse input)
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            return make_pipeline(StandardScaler(with_mean=not hasattr(X, "tocoo")),
                                 LogisticRegression(C=4.0, max_iter=300, solver="lbfgs"))
        solver = "liblinear" if kind == "binary" else "lbfgs"  # liblinear is binary-only
        return LogisticRegression(C=4.0, max_iter=250, solver=solver)
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
        kw = dict(n_estimators=300 if n_classes <= 4 else 120,  # more classes -> fewer rounds
                  learning_rate=0.06, num_leaves=31, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, random_state=0, n_jobs=-1, verbose=-1)
        return LGBMRegressor(**kw) if kind == "regression" else LGBMClassifier(**kw)
    except Exception:  # no lightgbm -> sklearn boosted trees (same API surface we use)
        from sklearn.ensemble import (HistGradientBoostingClassifier as HGC,
                                      HistGradientBoostingRegressor as HGR)
        return HGR(random_state=0) if kind == "regression" else HGC(random_state=0)


def _score(kind: str, y_true: np.ndarray, pred: np.ndarray) -> float:
    try:
        if kind == "regression":
            return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(pred, float)) ** 2)))
        from sklearn.metrics import roc_auc_score
        p = pred[:, 1] if pred.ndim == 2 and pred.shape[1] > 1 else pred
        if kind == "binary":
            return float(roc_auc_score(pd.to_numeric(pd.Series(y_true), errors="coerce"), p))
        return float(np.mean(np.asarray(pred).argmax(axis=1) == np.asarray(y_true)))
    except Exception:
        return float("nan")


def _preds_to_target(pred: np.ndarray, kind: str, n_targets: int, n_rows: int) -> np.ndarray:
    """Map model output onto the sample's target columns (single prob col, class block, or raw)."""
    if n_targets > 1:
        if pred.ndim == 2 and pred.shape[1] == n_targets:
            return pred
        return np.full((n_rows, n_targets), 1.0 / n_targets)
    if kind == "binary":
        return pred[:, 1] if pred.ndim == 2 and pred.shape[1] == 2 else np.asarray(pred).ravel()
    if kind == "multiclass":
        if pred.ndim == 2 and pred.shape[1] == 2:  # binary-shaped output for a 2-class target
            return pred[:, 1]
        return np.asarray(pred).argmax(axis=1).astype(float) if pred.ndim == 2 else np.asarray(pred).ravel()
    return np.asarray(pred, float).ravel()


def baseline(data_dir: str | Path = "data", out: str | Path = DEFAULT_OUT, budget_s: float = 90.0,
             max_rows: int = 20000, sample: Optional[str | Path] = None,
             verbose: bool = True, seed: int = 0) -> Result:
    """Bounded one-holdout quick model -> valid submission; falls back to `ensure()` on any trouble."""
    t0 = time.time()
    try:
        c = contract(data_dir, sample)
        tr_p, te_p = find_file("train", data_dir), find_file("test", data_dir)
        if tr_p is None or te_p is None:
            raise FileNotFoundError("train/test table not found under data/")  # -> fallback fill
        train = _read_table(tr_p, nrows=max(max_rows * 3, 5000))
        test = _read_table(te_p)
        if train is None or test is None:  # npz/npy arrays -> channel aggregates (tools.arrays)
            from tools.arrays import frame
            train, test = frame(data_dir, max_rows=max_rows, seed=seed)
        label = _label_col(train, test, c)
        if len(train) > max_rows:  # deterministic subsample keeps the fit inside the budget
            train = train.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        num, cat, text = _split_cols(train, test, label, c)
        fam = ""
        if not text and len(num) + len(cat) <= 8:  # path-only csv -> attach audio/image features
            mj = _media_join(train, test, data_dir, c["id_cols"], min(25.0, max(3.0, budget_s * 0.3)))
            if mj is not None:
                train, test, fam = mj
                num, cat, text = _split_cols(train, test, label, c)
        usable_cat = [q for q in cat if _as_str(train[q]).nunique() <= max(50, 0.3 * len(train))]
        if not (num or text or usable_cat):
            raise ValueError("no usable feature columns (array/npz dataset?) -> trivial fill")
        cat = usable_cat
        if time.time() - t0 > max(budget_s * 0.4, 1.0):
            raise TimeoutError("feature prep ate the budget")
        Xtr, Xte, sparse_text = _design(train, test, num, cat, text)
        y = train[label].to_numpy()
        kind = _task_kind(y)
        if kind != "regression":
            y = pd.factorize(pd.Series(y), sort=True)[0] if not pd.api.types.is_numeric_dtype(
                pd.Series(y)) else pd.to_numeric(pd.Series(y)).to_numpy()
        pred, cv = _fit_predict(Xtr, y, Xte, kind, sparse_text, budget_s)
        arr = _preds_to_target(pred, kind, len(c["target_cols"]), c["n_rows"])
        rep = write(arr, data_dir, out=out, sample=sample, verbose=False)
        if not rep.ok: raise ValueError("; ".join(rep.problems))  # noqa: E701 - keep LOC lean
        res = Result(True, f"{kind}/{'tfidf+linear' if sparse_text else 'lgbm'}{'+' + fam if fam else ''}",
                     time.time() - t0, str(out), cv=(None if cv != cv else cv), n_rows=c["n_rows"])
    except Exception as exc:  # budget overrun, missing libs, odd schemas -> still leave a valid file
        fb = ensure(data_dir, out=out, force=True, sample=sample, verbose=False)
        res = Result(fb.ok, "trivial-fill", time.time() - t0, str(out), n_rows=fb.n_rows,
                     fallback=True, problems=(f"{type(exc).__name__}: {exc}",) + fb.problems)
    return _finish(res, verbose)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.safety")
    ap.add_argument("cmd", nargs="?", default="go", choices=["ensure", "baseline", "go"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--budget", type=float, default=90.0)
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary", action="store_true", help="ensure: also print the dataio overview")
    a = ap.parse_args(argv)
    if a.cmd == "go":
        print(summarize(a.data), flush=True)
    r = (ensure(a.data, a.out, force=a.force, summary=a.summary) if a.cmd == "ensure"
         else baseline(a.data, a.out, budget_s=a.budget, max_rows=a.rows))
    return 0 if r.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
