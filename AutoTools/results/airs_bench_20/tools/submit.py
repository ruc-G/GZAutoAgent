"""Write and validate `submission.csv` with the right header, row count and domain.

Conventions enforced: output sits next to `data/` (never a CWD-relative guess),
one column whose header matches the task scaffold/eval expectation, row count
equal to the test split, and no constant/NaN columns.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from . import dataset_io as dio

_SAMPLE_PATTERNS = ("sample_submission*.csv", "submission_template*.csv",
                    "submission_example*.csv", "expected_submission*.csv")


def _root(data_dir: str | os.PathLike | None) -> Path:
    d = Path(data_dir) if data_dir else dio.find_data_dir()
    # abspath (not resolve) so a symlinked `data/` still points at the task root
    return Path(os.path.abspath(d)).parent


def guess_header(data_dir: str | os.PathLike | None = None,
                 test_df: pd.DataFrame | None = None) -> str:
    """Best-guess submission column header (existing files > train label > 'Answer')."""
    root = _root(data_dir)
    existing = root / "submission.csv"
    if existing.exists():
        cols = pd.read_csv(existing, nrows=1).columns
        if len(cols) == 1:
            return str(cols[0])
    for pat in _SAMPLE_PATTERNS:
        for f in sorted(root.glob(pat)):
            cols = pd.read_csv(f, nrows=1).columns
            if len(cols) == 1:
                return str(cols[0])
    try:  # bounded peek: never loads the whole (possibly 1 GB) split
        data = _root(data_dir) / "data"
        train = dio.peek("train", data, n=200)
        test = test_df if test_df is not None else dio.peek("test", data, n=50)
        cols = dio.detect_columns(train, test)
        if cols["label"]:
            return str(cols["label"])
    except Exception:
        pass
    return "Answer"


def submission_path(data_dir: str | os.PathLike | None = None) -> Path:
    """Absolute path where the harness expects `submission.csv`."""
    return _root(data_dir) / "submission.csv"


def write_submission(
    preds: Sequence[Any],
    *,
    header: str | None = None,
    path: str | os.PathLike | None = None,
    data_dir: str | os.PathLike | None = None,
    test_df: pd.DataFrame | None = None,
    label_values: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Write predictions to `submission.csv` and immediately validate the file."""
    out = Path(path) if path else submission_path(data_dir)
    if data_dir is None and path is not None and (out.parent / "data").exists():
        data_dir = out.parent / "data"  # infer the task root from the target path
    head = header or guess_header(data_dir, test_df)
    vals = list(preds)
    df = pd.DataFrame({head: vals})
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out)  # atomic, and survives a read-only previous submission
    return validate_submission(out, data_dir=data_dir, test_df=test_df,
                               label_values=label_values)


def validate_submission(
    path: str | os.PathLike | None = None,
    *,
    data_dir: str | os.PathLike | None = None,
    test_df: pd.DataFrame | None = None,
    label_values: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Check schema issues that silently zero a score. Returns {'ok','issues',...}."""
    p = Path(path) if path else submission_path(data_dir)
    issues: list[str] = []
    info: dict[str, Any] = {"path": str(p), "ok": False, "issues": issues}
    if not p.exists():
        issues.append(f"missing file: {p}")
        return info
    sub = pd.read_csv(p)
    info["columns"] = list(sub.columns)
    info["rows"] = len(sub)
    if len(sub.columns) != 1:
        issues.append(f"expected exactly 1 column, got {list(sub.columns)}")
    col = sub.columns[0]
    s = sub[col]
    if s.isna().any():
        issues.append(f"{int(s.isna().sum())} NaN/empty values in '{col}'")
    expected = len(test_df) if test_df is not None else None
    if expected is None:
        try:  # cheap row count, no full load of the test split
            expected = dio.split_rows("test", _root(data_dir) / "data")
        except Exception:
            expected = None
    if expected is not None and expected != len(sub):
        issues.append(f"row count {len(sub)} != test split rows {expected}")
    try:
        nunique = s.nunique(dropna=True)
    except TypeError:  # list-valued cells (time series): hash them as strings
        nunique = s.astype(str).nunique(dropna=True)
    if len(s) and nunique <= 1:
        first = s.dropna().iloc[0] if s.notna().any() else None
        issues.append(f"all predictions identical ({first}) -- usually a broken model")
    if label_values is not None:
        allowed = {str(v) for v in label_values}
        bad = sorted({str(v) for v in s.dropna().tolist()} - allowed)
        if bad:
            issues.append(f"values outside train label domain: {bad[:5]}")
    info["ok"] = not issues
    info["header"] = str(col)
    info["prediction_counts"] = {str(k): int(v) for k, v in
                                 s.value_counts(dropna=False).head(10).items()}
    return info


if __name__ == "__main__":  # `python -m tools.submit [submission.csv]`
    import json
    import sys

    print(json.dumps(validate_submission(sys.argv[1] if len(sys.argv) > 1 else None),
                     indent=1, default=str))
