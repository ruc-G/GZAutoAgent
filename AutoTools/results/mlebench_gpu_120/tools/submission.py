"""Guarantee the submission satisfies the grader's contract (avoids score=0 'invalid').

    from tools.submission import contract, validate, write, repair, clean_probs  # write/validate/repair
    write(preds, data_dir='data')   # build + write + validate submission/submission.csv
    python -m tools.submission verify | finalize | repair | contract   # CLI, exit 1 = invalid

Rules (from the sample): same rows, every sample column (ids too) with equal values, targets finite
and in [0,1] for probs, booleans stay booleans, labels known, no empty target cells (a blank text/
categorical cell is filled from the predictions' mode, else the sample's -- never ""); `out=`/`path=`/
`file=`/`data=` aliases work. prob-vs-number comes from the task METRIC (dataio.spec): rmse/mae
targets are NEVER clipped to [0,1]. Degenerate (uniform) probability columns are reported via
tools.predaudit -- VALID shape != a model that learned something.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from tools.dataio import find_file, find_sample, infer_id_columns, metric_kind, read_table
from tools.predaudit import frame_warnings

DEFAULT_OUT = "submission/submission.csv"
_BOOLISH = {True, False, "True", "False", "true", "false", 0, 1, 0.0, 1.0, "0", "1"}


def out_path(out: str | Path = DEFAULT_OUT, data_dir: str | Path = "data") -> Path:
    """Absolute path: a relative ``out`` anchors to the task root (parent of data/), not cwd, so a
    script run from `/tmp/mine` never writes outside the grader's workspace."""
    p = Path(out).expanduser()
    if p.is_absolute():
        return p
    d = Path(os.path.abspath(str(data_dir)))
    root = d.parent if d.name == "data" else Path(os.path.abspath("."))
    return root / p


@dataclass
class Report:
    ok: bool
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    def text(self) -> str:
        out = ["[submission] VALID" if self.ok else "[submission] INVALID"]
        out += [f"  PROBLEM: {p}" for p in self.problems] + [f"  warn: {w}" for w in self.warnings]
        return "\n".join(out)

    def print(self) -> None:
        print(self.text(), flush=True)


def _kind(s: pd.Series, forced: Optional[str] = None) -> str:
    """Column kind from the sample template; ``forced`` ('prob'/'num' from the task metric) wins
    over the template's placeholder values (an all-zero rmse template looks like probabilities)."""
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_numeric_dtype(s):
        if forced in ("prob", "num"):
            return forced
        v = pd.to_numeric(s, errors="coerce").dropna()
        if len(v) == 0:  # empty template: kind unknown -> permissive, never reject free text (span tasks)
            return "cat_open"
        return "prob" if (v.min() >= 0 and v.max() <= 1) else "num"  # in [0,1] -> probability column
    return "cat" if s.dropna().astype(str).nunique() <= 50 else "cat_open"


def contract(data_dir: str | Path = "data", sample: Optional[str | Path] = None) -> dict:
    """Describe the required submission format from the task's sample-submission file."""
    sp = Path(sample) if sample is not None else find_sample(data_dir)
    if sp is None:
        raise FileNotFoundError(f"no sample submission file found in {data_dir}")
    df = read_table(sp)
    test_p = find_file("test", data_dir)
    tdf = _load(test_p)[0] if test_p is not None else None  # .npz / image folder -> None
    ids = infer_id_columns(df, tdf)
    targets = [c for c in df.columns if c not in ids]
    mk = metric_kind(data_dir)  # metric decides prob-vs-number for the target columns
    return {
        "sample_path": str(sp),
        "n_rows": len(df),
        "columns": list(df.columns),
        "id_cols": ids,
        "target_cols": targets,
        "kinds": {c: _kind(df[c], mk if c in targets else None) for c in df.columns},
        "allowed": {c: set(df[c].dropna().astype(str).unique()[:50]) for c in targets},
    }


def clean_probs(p: Any, axis: Optional[int] = None) -> np.ndarray:
    """NaN/inf-safe probability array in [0,1]; with ``axis``, rows/cols are renormalised to 1."""
    a = np.asarray(p, dtype=float).copy()
    a[~np.isfinite(a)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cm = np.nanmean(a, axis=0) if a.size else 0.5  # column means (NaN if a column is all-NaN)
        cm = np.where(np.isfinite(cm), cm, 0.5)
        ind = np.where(np.isnan(a))
        a[ind] = np.take(cm, ind[1]) if a.ndim > 1 else cm
    a = np.clip(a, 0.0, 1.0)
    if axis is not None:
        s = a.sum(axis=axis, keepdims=True)
        s[~np.isfinite(s) | (s <= 1e-12)] = 1.0
        a = a / s
    return a


def _coerce(kind: str, vals: Any, n: int, fill: Any = "") -> Any:
    """Coerce raw values into a column that satisfies the sample's ``kind``."""
    arr = np.asarray(vals)
    if len(arr) != n:
        raise ValueError(f"got {len(arr)} values but the sample has {n} rows")
    if kind == "prob":
        return clean_probs(arr)
    if kind == "bool":
        s = pd.Series(arr)
        return s.astype(bool) if arr.dtype != object else s.map(
            lambda v: v if isinstance(v, (bool, np.bool_)) else str(v) in ("1", "1.0", "True", "true"))
    if kind == "num":
        num = pd.to_numeric(pd.Series(arr), errors="coerce")
        return num.fillna(num.median() if num.notna().any() else 0.0)
    s = pd.Series(arr)
    return s.mask(s.isna() | (s.astype(str).str.strip() == ""), fill)  # "" would read back as NaN


def _fill_for(sample_df: pd.DataFrame, col: str, vals: Any = None) -> str:
    """Non-empty placeholder for a text/categorical target: the predictions' own modal value when
    they have one (keeps the column homogeneous), else the sample template's mode."""
    v = pd.Series(vals if vals is not None else sample_df[col]).dropna().astype(str)
    v = v[v.str.strip() != ""]
    return str(v.mode().iloc[0]) if len(v) else "n/a"


def _load(sub: Any, p: Optional[Path] = None) -> tuple[Optional[pd.DataFrame], Optional[Path]]:
    if isinstance(sub, pd.DataFrame):
        return sub, p
    p = Path(sub)
    try:
        return (read_table(p) if p.exists() else None), p
    except Exception:
        return None, p


def _norm(sub: Any, data_dir: Any, sample: Any, kw: dict) -> tuple:
    """Keyword aliases: `path`/`out`/`file`/`csv`/`submission` -> sub, `data` -> data_dir."""
    keys = ("path", "out", "file", "csv", "submission")
    sub = sub if sub is not None else next((kw[k] for k in keys if kw.get(k) is not None), None)
    data_dir = kw["data"] if (data_dir == "data" and kw.get("data") is not None) else data_dir
    return sub, data_dir, sample if sample is not None else kw.get("sample_submission")


def validate(sub: Any = None, data_dir: str | Path = "data", sample: Optional[str | Path] = None,
             **kw: Any) -> Report:
    """Check a submission (DataFrame or path) against the contract. Never raises.
    ``sub=None`` -> canonical `submission/submission.csv`, else newest `*sub*.csv` candidate."""
    sub, data_dir, sample = _norm(sub, data_dir, sample, kw)
    problems: list[str] = []
    warnings: list[str] = []
    p = out_path(DEFAULT_OUT if sub is None else sub, data_dir) if not isinstance(sub, pd.DataFrame) else None
    if sub is None and p is not None and not p.exists():
        p = next(iter(_stray_candidates(data_dir, p)), p)
    df, path = _load(p if p is not None else sub)
    if df is None:
        return Report(False, [f"submission not loadable: {path}" if p else "submission is not a DataFrame"])
    try:
        c = contract(data_dir, sample)
        samp_df = read_table(c["sample_path"])
    except Exception as exc:
        return Report(False, [f"cannot read sample submission: {exc}"])

    if len(df) != c["n_rows"]:
        problems.append(f"row count {len(df)} != sample {c['n_rows']} (test rows)"
                        + (" -- empty file" if len(df) == 0 else ""))
    if unnamed := [x for x in df.columns if str(x).startswith("Unnamed") or str(x) == ""]:
        warnings.append(f"index-like column present {unnamed} -> write with index=False")
    if missing := [x for x in c["columns"] if x not in df.columns]:
        hints = " (id columns must be copied from the sample file!)" if any(m in c["id_cols"] for m in missing) else ""
        problems.append(f"missing columns required by sample submission: {missing}{hints}")
    if extra := [x for x in df.columns if x not in c["columns"]]:
        warnings.append(f"extra columns not in sample submission: {extra}")
    if c["columns"][0] in df.columns and list(df.columns)[: len(c["columns"])] != c["columns"]:
        warnings.append(f"column order differs from sample {c['columns']}")

    for icol in [i for i in c["id_cols"] if i in df.columns]:
        smp = samp_df[icol].astype(str).tolist()
        got = df[icol].astype(str).tolist()
        if got == smp:
            continue
        if sorted(got) == sorted(smp):
            warnings.append(f"rows of '{icol}' are not in sample order -> call repair() to realign")
        else:
            n_bad = sum(1 for a, b in zip(got, smp) if a != b)
            problems.append(f"'{icol}' values do not match the sample submission "
                            f"({n_bad} mismatching rows, got {len(got)} vs {len(smp)})")

    for tcol in [t for t in c["target_cols"] if t in df.columns]:
        kind = c["kinds"][tcol]
        s = df[tcol]
        if kind in ("prob", "num"):
            num = pd.to_numeric(s, errors="coerce")
            non_num = int(num.isna().sum() - s.isna().sum())
            if non_num:
                problems.append(f"'{tcol}' has {non_num} non-numeric values"
                                + (" (expected probabilities)" if kind == "prob" else ""))
            n_nan = int(num.isna().sum()) + int((~np.isfinite(num.fillna(0).to_numpy(dtype=float))).sum())
            if n_nan:
                problems.append(f"'{tcol}' contains {n_nan} NaN/inf values")
            v = num.dropna()
            if kind == "prob" and len(v) and (v.min() < 0 or v.max() > 1):
                problems.append(f"'{tcol}' must be probabilities in [0,1] "
                                f"(got min={v.min():.4g} max={v.max():.4g})")
        elif kind == "bool" and not pd.api.types.is_bool_dtype(s):
            vals = set(s.dropna().unique().tolist())
            if vals and vals <= _BOOLISH:
                warnings.append(f"'{tcol}' is {s.dtype} but the sample is boolean -> cast to bool")
            elif vals:
                problems.append(f"'{tcol}' should be True/False (got {s.dtype}, {sorted(map(str, vals))[:5]})")
        else:  # categorical
            vals = set(s.dropna().astype(str))
            if c["kinds"][tcol] == "cat" and c["allowed"][tcol] and not vals <= c["allowed"][tcol]:
                problems.append(f"'{tcol}' has unseen labels {sorted(vals - c['allowed'][tcol])[:5]}")
            if int(s.isna().sum()):
                problems.append(f"'{tcol}' contains {int(s.isna().sum())} empty values")

    tcols = [t for t in c["target_cols"] if t in df.columns and c["kinds"][t] == "prob"]
    if tcols:
        num = df[tcols].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=float)
        off = int((((rs := num.sum(axis=1)) < 0.98) | (rs > 1.02)).sum()) if len(tcols) > 1 else 0
        if off:
            warnings.append(f"{off} rows have probability rows summing != 1 "
                            f"(log_loss graders expect normalised rows)")
        warnings += frame_warnings(num, "probability columns")  # uniform / all-zero-row guard
    return Report(not problems, problems, warnings,
                  {"path": str(path) if path else None, "n_rows": len(df), "columns": list(df.columns)})


def _align_to_sample(sub: pd.DataFrame, c: dict, sample_df: pd.DataFrame) -> pd.DataFrame:
    """Reindex ``sub`` onto the sample's row order using the id columns when available."""
    ids = [i for i in c["id_cols"] if i in sub.columns and i in sample_df.columns]
    if ids and len(sub) == len(sample_df):
        _k = lambda v: ["\x1f".join(map(str, r)) for r in v.astype(str).to_numpy()]
        key_sub, key_smp = _k(sub[ids]), _k(sample_df[ids])  # row-wise join: numeric ids stay str
        if sorted(key_sub) == sorted(key_smp) and key_sub != key_smp:
            pos: dict = {}
            for i, k in enumerate(key_sub):
                pos.setdefault(k, []).append(i)
            order = [pos[k].pop(0) if pos.get(k) else -1 for k in key_smp]
            if min(order) >= 0:
                return sub.iloc[order].reset_index(drop=True)
    return sub.reset_index(drop=True)


def repair(sub: Any, data_dir: str | Path = "data", out: Optional[str | Path] = None,
           sample: Optional[str | Path] = None, **kw: Any) -> tuple[pd.DataFrame, Path, Report]:
    """Rebuild a contract-valid submission from a possibly-broken one (fills NaN, realigns ids)."""
    sub, data_dir, sample = _norm(sub, data_dir, sample, kw)
    c = contract(data_dir, sample)
    df, path = _load(sub)
    if df is None:
        raise FileNotFoundError(f"cannot read submission: {sub}")
    sample_df = read_table(c["sample_path"])
    fixed = _align_to_sample(df, c, sample_df)
    res = sample_df.copy()
    for tcol in c["target_cols"]:
        kind = c["kinds"][tcol]
        if tcol in fixed.columns:
            vals = fixed[tcol].to_numpy()
        else:  # column absent -> neutral placeholder that still satisfies the kind
            vals = np.zeros(len(res), dtype=bool) if kind == "bool" else np.full(len(res), np.nan)
        res[tcol] = _coerce(kind, vals, len(res), fill=_fill_for(sample_df, tcol))
    dest = (out_path(out, data_dir) if out is not None else
            path if path is not None and os.access(path, os.W_OK) else  # writable -> rewrite in place
            out_path(DEFAULT_OUT, data_dir))
    dest.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(dest, index=False)
    return res, dest, validate(dest, data_dir, sample)


def write(preds: Any, data_dir: str | Path = "data", target: Optional[str] = None,
          out: str | Path = DEFAULT_OUT, sample: Optional[str | Path] = None,
          verbose: bool = True, **kw: Any) -> Report:
    """Write predictions as a contract-valid submission (ids copied from the sample file).

    ``preds`` = 1-D/2-D array (sample column order), DataFrame, or ``{target_col: values}`` dict;
    NaN/inf are sanitised and probability columns clipped to [0,1]."""
    data_dir, sample = _norm(None, data_dir, sample, kw)[1:]
    c = contract(data_dir, sample)
    res = read_table(c["sample_path"])
    tcols = [target] if isinstance(target, str) else (list(target) if target else c["target_cols"])
    n = c["n_rows"]

    def _put(col: str, vals: Any) -> None:
        try:
            res[col] = _coerce(c["kinds"].get(col, "prob"), vals, n, fill=_fill_for(res, col, vals))
        except ValueError as exc:
            raise ValueError(f"'{col}': {exc}") from None

    if isinstance(preds, dict):
        for k, v in preds.items():
            _put(k, v)
    elif isinstance(preds, pd.DataFrame):
        for i, col in enumerate(tcols):
            if col in preds.columns:
                _put(col, preds[col].to_numpy())
            elif preds.shape[1] == len(tcols):
                _put(col, preds.iloc[:, i].to_numpy())
            else:
                raise ValueError(f"preds DataFrame lacks column '{col}'")
    else:
        arr = np.asarray(preds, dtype=float)
        if arr.ndim == 1:
            if len(tcols) != 1:
                raise ValueError(f"1-D preds need a single target column, got {tcols}")
            _put(tcols[0], arr)
        else:
            if arr.shape[1] != len(tcols):
                raise ValueError(f"preds has {arr.shape[1]} columns but {len(tcols)} target columns")
            for i, col in enumerate(tcols):
                _put(col, arr[:, i])
    dest = out_path(out, data_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(dest, index=False)
    rep = validate(dest, data_dir, sample)
    if verbose:
        print(f"[submission] wrote {dest} rows={len(res)} cols={list(res.columns)}", flush=True)
        rep.print()
    return rep


def _stray_candidates(data_dir: str | Path, target: Path) -> list[Path]:
    """Newest plausible `*sub*.csv` next to cwd / the task root (bounded, no recursion)."""
    root = out_path(".", data_dir)  # task root when data_dir ends in data/, else cwd
    dirs = [Path.cwd(), Path.cwd() / "submission", root, root / "submission", root / "out"]
    cands: list = []
    for d in dirs:
        try:
            cands += [q for q in sorted(d.iterdir()) if q.is_file() and "sub" in q.name.lower()
                      and q.name.lower().endswith((".csv", ".tsv"))]
        except OSError:
            continue
    uniq = {str(q): q for q in cands if str(q) != str(target)}
    return sorted(uniq.values(), key=lambda q: q.stat().st_mtime, reverse=True)


def finalize(data_dir: str | Path = "data", out: Optional[str | Path] = None,
             sample: Optional[str | Path] = None, verbose: bool = True) -> Report:
    """END-OF-RUN gate: guarantee a contract-valid file at the grader-visible path -- keeps a good
    file, rescues a valid-but-misplaced one (wrong cwd), else fills the sample template."""
    target = out_path(out or DEFAULT_OUT, data_dir)
    rep = validate(target, data_dir, sample)
    if rep.ok:
        if verbose:
            print(f"[submission] finalize: OK, grader path={target}", flush=True)
        return rep
    tmpl = Path(contract(data_dir, sample)["sample_path"])
    src = next((q for q in _stray_candidates(data_dir, target) if validate(q, data_dir, sample).ok),
               None) or tmpl
    how = "sample-template fill" if src == tmpl else f"stray {src.name}"
    _, dest, rep = repair(src, data_dir, out=target, sample=sample)
    if verbose:
        print(f"[submission] finalize: {how} -> grader path={dest}", flush=True)
        rep.print()
    return rep


def main(argv: Optional[list[str]] = None) -> int:
    import argparse, json  # noqa: E401

    ap = argparse.ArgumentParser(prog="python -m tools.submission")
    ap.add_argument("cmd", nargs="?", default="verify", choices=["contract", "verify", "repair", "finalize"])
    ap.add_argument("path", nargs="?", default=DEFAULT_OUT)
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.cmd == "contract":
        print(json.dumps(contract(a.data), indent=2, default=str)); return 0
    if a.cmd == "finalize":
        return 0 if finalize(a.data, a.path if a.path != DEFAULT_OUT else None).ok else 1
    if a.cmd == "repair":
        _, out, rep = repair(a.path, a.data)
        print(f"[submission] repaired -> {out}"); rep.print()
        return 0 if rep.ok else 1
    rep = validate(a.path, a.data)
    rep.print()
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
