"""Replay tests for tools/arrays.py against real historical .npz task snapshots.

Run:  PYTHONPATH=. python tools/tests/test_arrays.py
Snapshots stay read-only; submissions are written to a temp dir. Budget kept small (<15s).
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from tools.arrays import frame, summarize
from tools.dataio import find_file, find_sample, read_table
from tools.safety import baseline
from tools.submission import validate

TMP = Path(tempfile.mkdtemp(prefix="arraystest_"))


def array_snapshots():
    """Snapshots whose train/test are .npz/.npy array datasets (dynamic discovery)."""
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        tr, te = find_file("train", d / "data"), find_file("test", d / "data")
        if tr is None or te is None:
            continue
        if tr.suffix.lower() in (".npz", ".npy") and te.suffix.lower() in (".npz", ".npy"):
            out.append(d)
    return out


def _require(n=2):
    snaps = array_snapshots()
    assert len(snaps) >= n, f"need >={n} npz snapshots, found {[s.name for s in snaps]}"
    return snaps


def test_summarize_reports_array_shapes():
    for s in _require()[:3]:
        txt = summarize(s / "data")
        assert "[arrays]" in txt and "x=(" in txt, f"{s.name}: {txt}"
        assert "-> per-channel stats over" in txt, f"{s.name}: no aggregate hint\n{txt}"


def test_frame_builds_matching_tables():
    for s in _require()[:3]:
        tr, te = frame(s / "data", max_rows=1200)
        samp = read_table(find_sample(s / "data"))
        assert len(te) == len(samp), f"{s.name}: test rows {len(te)} != sample {len(samp)}"
        assert 0 < len(tr) <= 1200, f"{s.name}: train rows {len(tr)}"
        assert list(tr.columns[1:]) == list(te.columns), f"{s.name}: feature columns differ"
        assert tr.columns[0] not in te.columns, f"{s.name}: label leaked into test features"
        # a 1-channel / 24-step series yields ~8 aggregate features; wider inputs must yield more
        n_ch = int(np.load(find_file("train", s / "data"))["x"].shape[1])
        need = 8 if n_ch <= 1 else 8 * n_ch
        assert tr.shape[1] >= need, f"{s.name}: too few features {tr.shape[1]} (channels={n_ch})"
        X = te.to_numpy(dtype=float)
        assert np.isfinite(X).all(), f"{s.name}: non-finite features"


def test_frame_rejects_tabular_dataset():
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    csv_snap = next((d for d in sorted(root.iterdir())
                     if (find_file("train", d / "data") or Path("x.csv")).suffix == ".csv"), None)
    assert csv_snap is not None, "no csv snapshot found to check the non-array path"
    try:
        frame(csv_snap / "data", max_rows=200)
    except ValueError as exc:
        assert "not .npz/.npy" in str(exc), str(exc)
    else:
        raise AssertionError("frame() must reject tabular datasets (safety handles those)")


def test_safety_baseline_models_arrays_end_to_end():
    """Regression: npz datasets used to fall back to a constant fill (0-score risk)."""
    snaps = _require()
    picked = [snaps[0]] + ([snaps[-1]] if snaps[-1] != snaps[0] else [])
    for s in picked:
        r = baseline(s / "data", out=str(TMP / f"{s.name}.csv"), budget_s=45, max_rows=1000)
        assert r.ok, f"{s.name}: {r.text()}"
        assert not r.fallback, f"{s.name}: fell back to trivial fill -> {r.problems}"
        assert r.cv is not None and np.isfinite(r.cv), f"{s.name}: no holdout score {r.cv}"
        rep = validate(r.path, s / "data")
        assert rep.ok, f"{s.name}: invalid submission {rep.text()}"


def test_arrays_path_stays_fast():
    snaps = _require()
    t0 = time.time()
    frame(snaps[0] / "data", max_rows=1500)
    assert time.time() - t0 < 10.0, "feature extraction is too slow for the 6-min task clock"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.1f}s)")
            except AssertionError as exc:
                fails += 1
                print(f"FAIL {name}: {exc}")
    raise SystemExit(1 if fails else 0)
