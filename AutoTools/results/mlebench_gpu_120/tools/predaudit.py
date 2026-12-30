"""Catch the silent score-killer: predictions that carry NO per-row signal.

    from tools.predaudit import audit_array, frame_warnings, scan, report_text
    a = audit_array(test_pred, "test_pred.npy")   # Audit(.ok, .degenerate, .flags, .info)
    a.degenerate, a.text()                        # True when constant / near-uniform / one class
    python -m tools.predaudit [dir ...]           # scans oof*/test*/submission*.{npy,csv}, exit 1 = degenerate

Why: a run that is cut short (timeout, dead fold, `pte[fold:]*=0`, uniform fill for missing OOF rows)
still writes a *contract-valid* csv, so `submission.validate` says VALID while the grader scores
log_loss ~= ln(K) (a real medmnist run shipped near-uniform probs: 2.077 vs 2.079 uniform = FAIL).
Validate checks the *shape* of a submission; this module checks that it actually learned something.
Cheap (numpy only, no sklearn), never raises, never edits files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

CONST_TOL = 1e-6      # max per-column std below this -> nothing varies across rows
UNIFORM_TOL = 0.01    # mean(row max prob) this close to 1/K -> uniform guesses
BIG_ROWS = 200_000    # stats are computed on at most this many rows (speed)
MAX_CSV_BYTES = 40_000_000
NPY_KEYS = ("oof", "test", "pred")


@dataclass
class Audit:
    name: str
    shape: tuple
    degenerate: bool = False
    flags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.flags and not self.degenerate

    def text(self) -> str:
        head = (f"[predaudit] {'DEGENERATE' if self.degenerate else ('WARN' if self.flags else 'OK')} "
                f"{self.name} {self.shape}")
        return "\n".join([head] + [f"  FLAG: {f}" for f in self.flags]
                         + [f"  note: {n}" for n in self.notes])


def _matrix(a: Any) -> np.ndarray:
    """View any prediction array as a finite-checked float matrix (rows x cols)."""
    m = np.asarray(a, dtype=float)
    if m.ndim == 0:
        m = m.reshape(1, 1)
    elif m.ndim == 1:
        m = m.reshape(-1, 1)
    else:
        m = m.reshape(len(m), -1)
    return m[:BIG_ROWS]


def audit_array(preds: Any, name: str = "preds", labels: Any = None) -> Audit:
    """Audit one prediction array (1-D scores or 2-D prob matrix). Never raises."""
    try:
        m = _matrix(preds)
    except Exception as exc:
        return Audit(name, (), degenerate=True, flags=[f"unreadable predictions: {type(exc).__name__}: {exc}"])
    n, k = m.shape
    rep = Audit(name, (n, k) if k > 1 else (n,), info={"n_rows": n, "n_cols": k})
    if n == 0:
        rep.degenerate = True
        rep.flags.append("0 rows")
        return rep
    bad = ~np.isfinite(m)
    if bad.any():
        rep.notes.append(f"{int(bad.sum())} NaN/inf values "
                         f"({100.0 * bad.mean():.2f}%) -> clean with submission.clean_probs")
    finite = np.where(bad, np.nan, m)
    with np.errstate(all="ignore"):
        col_std = np.nanstd(finite, axis=0) if n > 1 else np.zeros(k)
        spread = float(np.nanmax(col_std)) if np.isfinite(col_std).any() else 0.0
        rep.info["max_col_std"] = spread
        rep.info["min"], rep.info["max"] = float(np.nanmin(finite)), float(np.nanmax(finite))
        if spread <= CONST_TOL:
            rep.degenerate = True
            rep.flags.append(f"constant/near-constant predictions (max col std {spread:.3g}, "
                             f"min={rep.info['min']:.4g} max={rep.info['max']:.4g}) -> no per-row signal")
        in_01 = rep.info["min"] >= -1e-9 and rep.info["max"] <= 1.0 + 1e-9
        if k > 1 and in_01:
            rows = np.nan_to_num(finite, nan=1.0 / k)
            s = rows.sum(axis=1, keepdims=True)
            empty = float((s[:, 0] <= 1e-9).mean())
            off = float((np.abs(s[:, 0] - 1.0) > 0.05).mean())
            rep.info.update(empty_rows=empty, unnormalised_rows=off)
            if empty > 0.01:
                rep.degenerate = True
                rep.flags.append(f"{100 * empty:.1f}% of rows are all-zero (no prediction) -> the grader "
                                 f"clips them to ~uniform; refit/fill every row before shipping")
            if off <= 0.05 and k > 1:
                nrm = rows / np.where(s == 0, 1.0, s)
                mean_max = float(nrm.max(axis=1).mean())
                rep.info["mean_max_prob"] = mean_max
                if mean_max - 1.0 / k <= UNIFORM_TOL:
                    rep.degenerate = True
                    rep.flags.append(f"near-uniform rows (mean max prob {mean_max:.4f} vs 1/{k}="
                                     f"{1.0 / k:.4f}) -> log_loss ~= ln({k}) = {np.log(k):.4f}, learned nothing")
                am = nrm.argmax(axis=1)
                if len(np.unique(am)) == 1:
                    rep.degenerate = True
                    rep.flags.append(f"single-class collapse: every row predicts class {int(am[0])}")
                elif len(np.unique(am)) < k:
                    rep.notes.append(f"only {len(np.unique(am))}/{k} classes ever win argmax")
                hard = float(((rows <= 0.0) | (rows >= 1.0)).mean())
                if hard > 0:
                    rep.notes.append(f"{100 * hard:.2f}% of entries are exactly 0/1 -> clip for log_loss "
                                     "(submission.clean_probs)")
            elif empty <= 0.01:
                rep.notes.append(f"{100 * off:.0f}% of rows do not sum to 1 -> normalise (clean_probs)")
        elif k > 1:
            rep.notes.append(f"values outside [0,1] (min={rep.info['min']:.4g} max={rep.info['max']:.4g}) "
                             "-> looks like logits/scores, not probabilities")
        elif k == 1 and in_01:
            hards = float(((finite[:, 0] <= 0.0) | (finite[:, 0] >= 1.0)).mean())
            rep.notes.append(f"1-D scores, mean={float(np.nanmean(finite)):.4f}, std={spread:.4f}"
                             + (f", {100 * hards:.1f}% exactly 0/1 -> clip for log_loss" if hards else ""))
        if labels is not None:
            rep.info.update(_vs_labels(finite, k, labels, rep))
    return rep


def _vs_labels(finite: np.ndarray, k: int, labels: Any, rep: Audit) -> dict:
    """Compare the predictions with the training labels; flag anything no better than a dumb baseline."""
    try:
        y = np.asarray(labels).reshape(-1)
        if len(y) != len(finite):
            rep.notes.append(f"labels have {len(y)} rows but predictions {len(finite)} -> comparison skipped")
            return {}
        out: dict = {}
        if k > 1:
            rows = np.nan_to_num(finite, nan=1.0 / k)
            rows = np.clip(rows / np.where(rows.sum(1, keepdims=True) == 0, 1.0, rows.sum(1, keepdims=True)),
                           1e-15, 1.0)
            yi = y.astype(int)
            ll = float(-np.log(rows[np.arange(len(yi)), yi]).mean())
            base = float(np.log(k))
            out.update(logloss=ll, uniform_logloss=base)
            if ll >= base - 1e-3:
                rep.degenerate = True
                rep.flags.append(f"OOF log_loss {ll:.4f} >= uniform baseline {base:.4f} -> model learned nothing")
        else:
            p = np.clip(np.nan_to_num(finite[:, 0], nan=0.5), 1e-15, 1 - 1e-15)
            yb = y.astype(float)
            if set(np.unique(yb)) <= {0.0, 1.0}:
                base = float(-(yb * np.log(yb.mean()) + (1 - yb) * np.log(1 - yb.mean())).mean())
                ll = float(-(yb * np.log(p) + (1 - yb) * np.log(1 - p)).mean())
                out.update(logloss=ll, base_rate_logloss=base)
                if ll >= base - 1e-3:
                    rep.degenerate = True
                    rep.flags.append(f"OOF log_loss {ll:.4f} >= base-rate baseline {base:.4f} "
                                     "-> predictions are no better than the label prior")
        return out
    except Exception as exc:  # never let an audit break a run
        rep.notes.append(f"label comparison skipped ({type(exc).__name__}: {exc})")
        return {}


def frame_warnings(mat: Any, name: str = "submission") -> list[str]:
    """One-line warnings for a submission's probability columns (used by submission.validate)."""
    a = audit_array(mat, name)
    return [f"DEGENERATE submission {name}: {f} -> refit/re-predict, the grader would score ~uniform"
            for f in a.flags if a.degenerate]


def _labels_for(n_rows: int, data_dir: str | Path, target: Optional[str] = None) -> Optional[np.ndarray]:
    """Best-effort train labels for OOF comparison (skips big/unreadable/collinear cases)."""
    try:
        from tools.dataio import find_file, read_table
        p = find_file("train", data_dir)
        if p is None or not p.name.lower().endswith((".csv", ".tsv", ".parquet")):
            return None
        if p.stat().st_size > MAX_CSV_BYTES:
            return None
        tr = read_table(p)
        if len(tr) != n_rows:
            return None
        if target is None:
            cands = [c for c in tr.columns if str(c).lower() in ("target", "label", "y", "class", "prediction")]
            cands = cands or [tr.columns[-1]]
            target = cands[0]
        return tr[target].to_numpy()
    except Exception:
        return None


def scan(dirs: Sequence[str | Path] = (".", "work", "oof", "preds", "output"), data_dir: str | Path = "data",
         max_files: int = 40) -> list[Audit]:
    """Audit every prediction artifact near the task root (bounded, never raises)."""
    out: list[Audit] = []
    seen: set[str] = set()
    for d in dirs:
        base = Path(d)
        if not base.is_dir():
            continue
        try:
            files = sorted(base.iterdir())
        except OSError:
            continue
        for p in files:
            if len(out) >= max_files or not p.is_file() or str(p) in seen:
                continue
            low = p.name.lower()
            if low.endswith(".npy") and any(k in low for k in NPY_KEYS):
                seen.add(str(p))
                try:
                    arr = np.load(p, allow_pickle=True)
                except Exception as exc:
                    out.append(Audit(p.name, (), degenerate=True, flags=[f"unreadable .npy ({exc})"]))
                    continue
                lab = _labels_for(len(arr), data_dir) if "oof" in low else None
                out.append(audit_array(arr, p.name, labels=lab))
            elif low.endswith(".csv") and "sub" in low and p.stat().st_size <= MAX_CSV_BYTES:
                seen.add(str(p))
                out.append(_audit_csv(p))
    return out


def _audit_csv(p: Path) -> Audit:
    try:
        import pandas as pd
        df = pd.read_csv(p)
        num = df.select_dtypes("number")
        drop = [c for c in num.columns if str(c).lower() in ("id", "index", "row_id", "unnamed: 0")]
        mat = num[[c for c in num.columns if c not in drop]]
        if mat.shape[1] == 0:
            return Audit(p.name, (len(df), 0), notes=["no numeric prediction columns"])
        return audit_array(mat.to_numpy(dtype=float), p.name)
    except Exception as exc:
        return Audit(p.name, (), degenerate=True, flags=[f"unreadable csv ({type(exc).__name__}: {exc})"])


def report_text(audits: Sequence[Audit]) -> str:
    bad = [a for a in audits if a.degenerate]
    head = (f"[predaudit] {len(bad)}/{len(audits)} artifact(s) DEGENERATE — do NOT ship these"
            if bad else f"[predaudit] all {len(audits)} artifact(s) look informative")
    return "\n".join([head] + [a.text() for a in audits])


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m tools.predaudit")
    ap.add_argument("dirs", nargs="*", default=None, help="dirs to scan (default: ., work, oof, preds, output)")
    ap.add_argument("--data", default="data", help="data dir (for OOF label comparison)")
    ap.add_argument("-q", "--quiet", action="store_true", help="only print problems")
    a = ap.parse_args(argv)
    audits = scan(a.dirs or (".", "work", "oof", "preds", "output"), a.data)
    shown = [x for x in audits if x.degenerate or not a.quiet] if a.quiet else audits
    print(report_text(shown) if shown else "[predaudit] no oof*/test*/submission* artifacts found", flush=True)
    return 1 if any(x.degenerate for x in audits) else 0


if __name__ == "__main__":
    raise SystemExit(main())
