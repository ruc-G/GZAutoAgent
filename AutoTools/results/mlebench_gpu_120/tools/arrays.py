"""Tabular features for array datasets (`data/train.npz`: x=(N,C,T) timeseries, (N,D), (N,H,W)).

    from tools.arrays import summarize, frame
    print(summarize('data'))     # keys/shapes/dtypes of the train/test arrays
    tr, te = frame('data')       # DataFrame features (per-channel aggregates + FFT bands) + label
    python -m tools.arrays data  # CLI

Why: npz datasets are not tables, so tools.safety fell back to a constant fill (0-score risk on
the whole ts/array family, e.g. a run that ended with no submission). Aggregating each channel
over time turns them into ordinary tabular tasks that safety.baseline() (LightGBM) can model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from tools.dataio import find_file, find_sample, infer_id_columns, read_table

ARRAY_EXTS = (".npz", ".npy")
_LABEL_KEYS = ("y", "target", "label", "labels", "targets", "class", "cls")
_ID_KEYS = ("id", "ids", "index", "idx", "uid", "name")
_MAX_CH = 64        # channel axis cap (per-channel stats explode otherwise)
_MAX_2D = 384       # column cap for already-flat (N, D) matrices
_BAND_MIN_L = 32    # add FFT band energies only when the signal is long enough
_N_BANDS = 4


def _arrays(path: Path) -> dict:
    """Read an .npz/.npy into {key: ndarray} (allow_pickle for string ids)."""
    if path.suffix.lower() == ".npy":
        return {"x": np.load(path, allow_pickle=True)}
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _pick(d: dict, keys: tuple, exclude: set) -> Optional[str]:
    low = {k.lower(): k for k in d}
    for want in keys:
        if want in low and low[want] not in exclude:
            return low[want]
    return None


def _role(data_dir: str | Path, role: str) -> Optional[dict]:
    """{'x','y','ids','extra'} for the train/test array file, or None when it is not an array."""
    p = find_file(role, data_dir)
    if p is None or p.suffix.lower() not in ARRAY_EXTS:
        return None
    d = _arrays(p)
    nd = [k for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim >= 1]
    lk = _pick(d, _LABEL_KEYS, set()) if role == "train" else None
    ik = _pick(d, _ID_KEYS, {lk} if lk else set())
    mats = [k for k in nd if k not in {lk, ik} and d[k].ndim >= 2] or \
           [k for k in nd if k not in {lk, ik}]
    if not mats:
        return None
    mk = max(mats, key=lambda k: d[k].size)  # the feature array is the big one
    x = np.asarray(d[mk])
    extra = {k: np.asarray(d[k], dtype=np.float32) for k in nd
             if k not in (mk, lk, ik) and d[k].shape[:1] == x.shape[:1] and d[k].ndim == 1
             and np.issubdtype(np.asarray(d[k]).dtype, np.number)}
    return {"x": x, "y": None if lk is None else np.asarray(d[lk]),
            "ids": None if ik is None else np.asarray(d[ik]).astype(str), "extra": extra}


def _stats(A: np.ndarray) -> dict:
    """Per-channel aggregates of (n, C, L): mean/std/min/max/first/last/roughness (+FFT bands)."""
    n, ch = A.shape[0], min(A.shape[1], _MAX_CH)
    R = np.asarray(A[:, :ch], dtype=np.float32).reshape(n, ch, -1)
    L = R.shape[2]
    with np.errstate(all="ignore"):
        out = {"mean": R.mean(2), "std": R.std(2), "min": R.min(2), "max": R.max(2),
               "first": R[..., 0], "last": R[..., -1],
               "rough": (np.abs(np.diff(R, axis=2)).mean(2) if L > 1
                         else np.zeros((n, ch), np.float32))}
        if L >= _BAND_MIN_L:
            sp = np.abs(np.fft.rfft(R - R.mean(2, keepdims=True), axis=2))
            ed = np.linspace(0, sp.shape[2], _N_BANDS + 1).astype(int)
            for b in range(_N_BANDS):
                out[f"fft{b}"] = sp[:, :, ed[b]:max(ed[b] + 1, ed[b + 1])].mean(2)
    return out


def _features(x: np.ndarray, extra: dict) -> pd.DataFrame:
    """Aggregate an (N,C,...) / (N,D) / (N,) array into one float column per statistic."""
    A = np.asarray(x, dtype=np.float32)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim == 2:
        cols = {f"f{i}": A[:, i] for i in range(min(A.shape[1], _MAX_2D))}
    else:
        cols = {f"{k}{c}": v[:, c] for k, v in _stats(A).items() for c in range(v.shape[1])}
    cols.update(extra)
    return pd.DataFrame(cols)


def _align_to_sample(df: pd.DataFrame, ids: Optional[np.ndarray],
                     data_dir: str | Path) -> pd.DataFrame:
    """Reorder test rows into the sample submission's id order when the two disagree."""
    samp = find_sample(data_dir)
    if samp is None or ids is None or len(ids) != len(df):
        return df
    try:
        s = read_table(samp)
    except Exception:
        return df
    icol = (infer_id_columns(s) or [s.columns[0]])[0]
    if icol not in s.columns:
        return df
    want = list(s[icol].astype(str))
    if want == list(ids):
        return df
    pos: dict = {}
    for i, k in enumerate(ids):
        pos.setdefault(str(k), []).append(i)
    order = [pos[k].pop(0) if pos.get(k) else -1 for k in want]
    return df.iloc[order].reset_index(drop=True) if min(order, default=-1) >= 0 else df


def _label_name(data_dir: str | Path) -> str:
    """Name for the label column: the sample's first target column (matches the contract)."""
    samp = find_sample(data_dir)
    if samp is None:
        return "target"
    try:
        s = read_table(samp, nrows=5)
    except Exception:
        return "target"
    targets = [c for c in s.columns if c not in infer_id_columns(s)]
    return str(targets[0]) if targets else "target"


def frame(data_dir: str | Path = "data", max_rows: int = 20000, seed: int = 0
          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test) feature tables for an array dataset; `train` carries the label column.

    Subsamples to ``max_rows`` *before* featurising (bounded time on large arrays). Raises
    ValueError when the dataset is not .npz/.npy or carries no label array.
    """
    tr, te = _role(data_dir, "train"), _role(data_dir, "test")
    if tr is None or te is None:
        raise ValueError("train/test are not .npz/.npy array datasets")
    if tr["y"] is None:
        raise ValueError(f"no label array ({'/'.join(_LABEL_KEYS)}) in the train .npz")
    n = len(tr["x"])
    keep = (np.arange(n) if n <= max_rows else
            np.sort(np.random.RandomState(seed).choice(n, max_rows, replace=False)))
    y = tr["y"][keep] if len(tr["y"]) == n else tr["y"]
    Xtr = _features(tr["x"][keep], {k: v[keep] for k, v in tr["extra"].items()})
    Xte = _align_to_sample(_features(te["x"], te["extra"]), te["ids"], data_dir)
    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError(f"train/test feature mismatch: {Xtr.shape[1]} vs {Xte.shape[1]}")
    Xtr.insert(0, _label_name(data_dir), np.asarray(y[:len(Xtr)]).ravel()
               if np.asarray(y).ndim > 1 else np.asarray(y))
    return Xtr, Xte


def summarize(data_dir: str | Path = "data") -> str:
    """One-screen shape/key overview of the train/test arrays plus what frame() would build."""
    lines = [f"[arrays] {data_dir}"]
    got = False
    for role in ("train", "test"):
        d = _role(data_dir, role)
        if d is None:
            lines.append(f"  {role}: no array file (.npz/.npy)")
            continue
        got = True
        x = d["x"]
        tag = (f" y={d['y'].shape} {d['y'].dtype}" if d["y"] is not None else "")
        ids = f" ids={d['ids'][:2].tolist()}.." if d["ids"] is not None else ""
        lines.append(f"  {role}: x={x.shape} {x.dtype}{tag}{ids}")
        if x.ndim >= 3:
            lines.append(f"         -> per-channel stats over {x.shape[2]} steps "
                         f"({min(x.shape[1], _MAX_CH)} channels, {len(_stats(x[:2]))} stats)")
    if got:
        lines.append("[hint] tools.safety baseline()/`python -m tools.safety go` featurises these "
                     "automatically; use arrays.frame(data_dir) to model them yourself.")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    import sys

    args = sys.argv[1:] if argv is None else argv
    print(summarize(args[0] if args else "data"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
