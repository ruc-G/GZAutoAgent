"""Uniform, CWD-robust loading of task data (`data/train`, `data/test`, ...).

Handles HuggingFace `save_to_disk` dirs (arrow), CSV, parquet and JSON/JSONL.
Two access tiers keep big splits cheap:
  * `split_meta` / `describe` / `peek`  -> metadata only (milliseconds even for 1 GB),
  * `load_split` / `load_task(limit=N)` -> bounded or full frames when you need rows.
Auto-detects label / id / text columns and *flags list (array) columns* that break
naive `.nunique()` / `.to_numpy()` calls in time-series and graph tasks.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

SPLIT_ALIASES = {
    "train": ["train", "training"],
    "test": ["test", "testing", "eval", "evaluation"],
    "validation": ["validation", "valid", "val", "dev"],
}
_SPLITS = ("train", "test", "validation")
_FILE_SUFFIXES = (".csv", ".parquet", ".pq", ".json", ".jsonl", ".ndjson", ".arrow")


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def find_data_dir(start: str | os.PathLike | None = None, max_up: int = 6) -> Path:
    """Locate the task `data/` directory walking up from `start` (default CWD).

    Makes scripts immune to `cd /tmp && python ...` mistakes (a real pitfall).
    """
    here = Path(start or os.getcwd()).expanduser().resolve()
    for cand in [here, *here.parents][: max_up + 1]:
        for name in ("data", "Data", "dataset"):
            d = cand / name
            if d.is_dir() and any((d / a).exists()
                                  for al in SPLIT_ALIASES.values() for a in al):
                return d
        if any((cand / a).is_dir() for al in SPLIT_ALIASES.values() for a in al):
            return cand
    raise FileNotFoundError(
        f"No data/ directory (with train|test|validation splits) found from {here}")


def available_splits(data_dir: str | os.PathLike | None = None) -> dict[str, Path]:
    """Map canonical split name -> dir/file actually present (e.g. {'train','test'})."""
    root = Path(data_dir) if data_dir else find_data_dir()
    found: dict[str, Path] = {}
    entries = {p.name: p for p in root.iterdir()} if root.is_dir() else {}
    for canon in _SPLITS:
        for name in [canon, *SPLIT_ALIASES.get(canon, [])]:
            if name in entries:
                found[canon] = entries[name]
                break
            hits = [p for n, p in entries.items()
                    if n.startswith(name + ".") or n.startswith(name + "_")]
            if hits:
                found[canon] = sorted(hits)[0]
                break
    return found


def _split_target(split: str, data_dir: str | os.PathLike | None = None) -> Path:
    root = Path(data_dir) if data_dir else find_data_dir()
    try:
        return available_splits(root)[split]
    except KeyError:
        have = sorted(available_splits(root))
        raise FileNotFoundError(
            f"Split '{split}' not found under {root}; available splits: {have}. "
            f"Use load_task() (returns missing splits as None) instead of assuming a split."
        ) from None


# --------------------------------------------------------------------------- #
# cheap readers
# --------------------------------------------------------------------------- #
def _arrow_reader(path: Path):
    import pyarrow.ipc as ipc

    try:
        return ipc.open_file(str(path)), True
    except Exception:
        return ipc.open_stream(str(path)), False


def _arrow_batches(reader, is_file: bool):
    if is_file and hasattr(reader, "num_record_batches"):
        for i in range(reader.num_record_batches):
            yield reader.get_batch(i)
    else:
        yield from reader


def _read_arrow(path: Path, limit: int | None = None) -> pd.DataFrame:
    import pyarrow as pa

    reader, is_file = _arrow_reader(path)
    tables, rows = [], 0
    for b in _arrow_batches(reader, is_file):
        if limit is not None and rows + b.num_rows > limit:
            b = b.slice(0, max(0, limit - rows))
        if b.num_rows:
            tables.append(pa.Table.from_batches([b]))
        rows += b.num_rows
        if limit is not None and rows >= limit:
            break
    if not tables:
        return reader.schema.empty_table().to_pandas()
    return (tables[0] if len(tables) == 1 else pa.concat_tables(tables)).to_pandas()


def _arrow_rows(path: Path) -> int:
    reader, is_file = _arrow_reader(path)
    return sum(b.num_rows for b in _arrow_batches(reader, is_file))


def _read_any(p: Path, limit: int | None = None) -> pd.DataFrame:
    if p.is_dir():
        for pat in ("*.arrow", "*.parquet", "*.csv", "*.jsonl", "*.json"):
            files = sorted(p.glob(pat))
            if files:
                frames = [_read_any(f, limit) for f in files]
                frame = pd.concat([f for f in frames if len(f)], ignore_index=True)
                return frame if limit is None else frame.head(limit)
        raise FileNotFoundError(f"Unrecognized dataset directory: {p}")
    s = p.suffix.lower()
    if s == ".arrow":
        return _read_arrow(p, limit)
    if s == ".csv":
        return pd.read_csv(p, nrows=limit) if limit else pd.read_csv(p)
    if s in (".parquet", ".pq"):
        if limit:
            try:
                import pyarrow.parquet as pq

                return pq.read_table(str(p)).slice(0, limit).to_pandas()
            except Exception:
                pass
        return pd.read_parquet(p)
    if s in (".jsonl", ".ndjson"):
        lines = p.read_text().splitlines()
        if limit:
            lines = lines[:limit]
        return pd.DataFrame([json.loads(x) for x in lines if x.strip()])
    if s == ".json":
        obj = json.loads(p.read_text())
        if isinstance(obj, dict):
            for k in ("data", "records", "rows"):
                if isinstance(obj.get(k), list):
                    obj = obj[k]
                    break
        frame = pd.DataFrame(obj)
        return frame.head(limit) if limit else frame
    raise ValueError(f"Unsupported data file: {p}")


def _file_rows(p: Path) -> int | None:
    """Row count for one file/shard without materialising the data."""
    try:
        if p.is_dir():
            return sum(_file_rows(f) or 0 for f in sorted(p.iterdir()) if f.is_file()
                       and f.suffix.lower() in _FILE_SUFFIXES) or None
        s = p.suffix.lower()
        if s == ".arrow":
            return _arrow_rows(p)
        if s in (".parquet", ".pq"):
            import pyarrow.parquet as pq

            return pq.ParquetFile(str(p)).metadata.num_rows
        if s == ".csv":
            if p.stat().st_size > 200 * 1024 * 1024:
                return None
            with open(p, "rb") as f:
                return max(0, sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b"")) - 1)
        if s in (".jsonl", ".ndjson"):
            return sum(1 for line in open(p) if line.strip())
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------- #
# public loaders
# --------------------------------------------------------------------------- #
def load_split(split: str, data_dir: str | os.PathLike | None = None,
               limit: int | None = None) -> pd.DataFrame:
    """Load one split (`train` / `test` / `validation`) as a DataFrame.

    `limit=N` reads only the first N rows (seconds even on 1 GB arrow splits).
    """
    target = _split_target(split, data_dir)
    return _read_any(target, limit)


def load_task(data_dir: str | os.PathLike | None = None,
              limit: int | None = None) -> dict[str, pd.DataFrame | None]:
    """Load all available splits -> {'train': df, 'test': df|None, 'validation': df|None}."""
    out: dict[str, Any] = {}
    for name in _SPLITS:
        try:
            out[name] = load_split(name, data_dir, limit=limit)
        except FileNotFoundError:
            out[name] = None
    if out["train"] is None:
        raise FileNotFoundError(f"no train split under {data_dir or find_data_dir()}")
    return out


def peek(split: str, data_dir: str | os.PathLike | None = None, n: int = 5) -> pd.DataFrame:
    """First `n` rows of a split -- the correct way to look at 1 GB of data."""
    return load_split(split, data_dir, limit=n)


def split_rows(split: str, data_dir: str | os.PathLike | None = None) -> int | None:
    """Row count of a split without loading it (cheap; None if unknown)."""
    return _file_rows(_split_target(split, data_dir))


def split_meta(split: str, data_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    """Schema + size metadata of one split (no full load)."""
    target = _split_target(split, data_dir)
    try:
        head = _read_any(target, 3)
    except Exception as e:  # pragma: no cover
        return {"split": split, "path": str(target), "error": str(e)[:200]}
    size = (target.stat().st_size if target.is_file() else
            sum(f.stat().st_size for f in target.glob("*") if f.is_file()))
    return {
        "split": split,
        "path": str(target),
        "rows": _file_rows(target),
        "cols": [str(c) for c in head.columns],
        "dtypes": {str(c): str(t) for c, t in head.dtypes.items()},
        "list_cols": [str(c) for c in head.columns if is_list_col(head[c])],
        "mb": round(size / 1e6, 2),
    }


def describe(data_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    """One-call, sub-second brief of a task's data: splits, schema, detected columns."""
    root = Path(data_dir) if data_dir else find_data_dir()
    info: dict[str, Any] = {"data_dir": str(root), "splits": {}}
    for name in available_splits(root):
        info["splits"][name] = split_meta(name, root)
    try:
        train = peek("train", root, n=200)
        test = peek("test", root, n=200) if "test" in info["splits"] else None
        info["detected"] = detect_columns(train, test)
        info["train_head"] = train.head(2).to_dict("records")
    except Exception as e:  # pragma: no cover
        info["error"] = f"{type(e).__name__}: {e}"[:200]
    return info


def brief(data_dir: str | os.PathLike | None = None) -> str:
    """Printable one-screen data brief (rows / cols / types / detected roles)."""
    info = describe(data_dir)
    lines = [f"data_dir: {info['data_dir']}"]
    for name, m in info["splits"].items():
        if m.get("error"):
            lines.append(f"  {name}: ERROR {m['error']}")
            continue
        lines.append(f"  {name}: {m['rows']} rows | {m['mb']} MB | dtypes={m['dtypes']}")
        if m["list_cols"]:
            lines.append(f"    list/array cols (not text!): {m['list_cols']}")
    det = info.get("detected")
    if det:
        lines.append(f"  detected: label={det.get('label')} id={det.get('id')} "
                     f"text={det.get('text_cols')} classes={det.get('n_classes')}"
                     + (" [label is a list column]" if det.get("label_is_list") else ""))
        if det.get("list_cols"):
            lines.append(f"  array cols -> stack per row, never .nunique()/.to_numpy(): "
                         f"{det['list_cols']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# column role detection (array-safe)
# --------------------------------------------------------------------------- #
def is_list_col(s: pd.Series, sample: int = 16) -> bool:
    """True if the column holds lists/arrays/ndarrays (arrow `list<...>` cells)."""
    for x in s.head(sample * 4).tolist():
        if x is None:
            continue
        if isinstance(x, float) and x != x:
            continue
        return isinstance(x, (list, tuple, set)) or type(x).__name__ == "ndarray"
    return False


def _is_text_col(s: pd.Series, min_len: float = 12.0) -> bool:
    if is_list_col(s):
        return False
    if s.dtype == object or str(s.dtype).startswith("str") or str(s.dtype) == "string":
        v = s.dropna().astype(str)
        return len(v) > 0 and v.str.len().mean() >= min_len
    return False


def detect_columns(train: pd.DataFrame, test: pd.DataFrame | None = None) -> dict[str, Any]:
    """Guess label / id / text columns without hardcoding task-specific names.

    Array (list) columns are reported separately and never chosen as text; the label
    falls back to one only when no scalar train-only column exists (time-series tasks).
    """
    test = test if test is not None else train.iloc[:0]
    only_train = [c for c in train.columns if c not in set(test.columns)]
    list_cols = [str(c) for c in train.columns if is_list_col(train[c])]
    scalar_only = [c for c in only_train if c not in list_cols]
    label = None
    for pref in ("label", "target", "answer", "y", "class", "output", "score"):
        for c in scalar_only + [c for c in only_train if c in list_cols]:
            if str(c).lower() == pref or str(c).lower().startswith(pref):
                label = c
                break
        if label is not None:
            break
    if label is None:
        label = (scalar_only or only_train or [None])[-1]
    idcol = None
    for c in test.columns:
        if str(c).lower() in ("id", "idx", "index", "uid", "key") or str(c).lower().endswith("_id"):
            idcol = c
            break
    usable = [c for c in train.columns if c in set(test.columns)] or list(train.columns)
    text_cols = [c for c in usable if c != label and _is_text_col(train[c])]
    n_classes = None
    if label is not None and label not in list_cols:
        try:
            n_classes = int(train[label].nunique())
        except Exception:
            n_classes = None
    return {
        "label": label,
        "id": idcol,
        "text_cols": text_cols,
        "n_classes": n_classes,
        "list_cols": list_cols,
        "label_is_list": bool(label is not None and str(label) in list_cols),
    }


def as_text(df: pd.DataFrame, cols: Iterable[str] | None = None) -> list[str]:
    """Join the chosen (default: auto-detected) text columns into one string per row."""
    if cols is None:
        cols = [c for c in df.columns if _is_text_col(df[c])]
        if not cols:  # short-string fallback (e.g. one-word fields)
            cols = [c for c in df.columns if not is_list_col(df[c])
                    and (df[c].dtype == object or str(df[c].dtype).startswith("str"))]
    cols = list(cols)
    if not cols:
        return ["" for _ in range(len(df))]
    if len(cols) == 1:
        return df[cols[0]].fillna("").astype(str).tolist()
    return df[cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()


def to_float_matrix(df: pd.DataFrame, cols: Iterable[str] | None = None,
                    dtype: str = "float64"):
    """Stack columns into one numeric matrix, safely.

    Returns `(matrix, kept_cols, skipped_cols)`: list columns are raveled/stacked
    row-wise, text / ragged columns are skipped instead of raising the classic
    "inhomogeneous shape" / "could not broadcast" errors.
    """
    import numpy as np

    names = [c for c in (cols if cols is not None else df.columns)]
    blocks, kept, skipped = [], [], []
    for c in names:
        s = df[c]
        try:
            if is_list_col(s):
                arr = np.stack([np.asarray(v, dtype=dtype).ravel() for v in s])
            else:
                arr = pd.to_numeric(s, errors="raise").to_numpy(dtype=dtype).reshape(len(s), 1)
            blocks.append(np.asarray(arr, dtype=dtype))
            kept.append(c)
        except Exception:
            skipped.append(c)
    mat = np.concatenate(blocks, axis=1) if blocks else np.zeros((len(df), 0), dtype=dtype)
    return mat, kept, skipped


def subset(n: int | None, seed: int = 0):
    """Return a small sampler helper for fast experiments: `subset(2000)(df)`."""
    return lambda df: df.sample(n=min(n or len(df), len(df)), random_state=seed).reset_index(drop=True)


if __name__ == "__main__":  # `python -m tools.dataset_io [data_dir]`
    import sys

    print(brief(sys.argv[1] if len(sys.argv) > 1 else None))
