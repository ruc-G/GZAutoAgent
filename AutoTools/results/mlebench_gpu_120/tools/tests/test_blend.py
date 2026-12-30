"""Replay tests for tools.blend against REAL historical task snapshots.

Snapshots are discovered dynamically under $BTLS_SNAPSHOTS_DIR, so the suite survives new
batches; every snapshot is copied into /tmp first (the snapshot tree is read-only).
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools import blend  # noqa: E402
from tools.submission import contract, validate  # noqa: E402

SNAP = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", "")) if os.environ.get("BTLS_SNAPSHOTS_DIR") else None


def _snapshots():
    return sorted(p for p in SNAP.iterdir() if p.is_dir()) if SNAP and SNAP.is_dir() else []


def _stage(ws: Path) -> Path:
    """Copy a snapshot workspace into /tmp (data symlink kept, npy files copied, no submission)."""
    dst = Path(tempfile.mkdtemp(prefix="btls_blend_")) / ws.name
    dst.mkdir(parents=True)
    for f in ws.iterdir():
        if f.name == "submission":
            continue
        if f.is_dir() and f.name in ("oof", "work", "preds"):
            shutil.copytree(f, dst / f.name)
        elif f.is_symlink() or f.is_dir():
            os.symlink(os.path.realpath(f), dst / f.name)
        elif f.suffix == ".npy":
            shutil.copy2(f, dst / f.name)
    (dst / "submission").mkdir(exist_ok=True)
    return dst


def _usable(ws: Path, want_ndim: int, min_models: int = 2):
    """Snapshot whose discovered pairs match train.csv length and the wanted array rank."""
    try:
        c = contract(ws / "data")
        n_train = len(pd.read_csv(ws / "data" / "train.csv", nrows=1_000_000))
    except Exception:
        return None
    pairs = blend.discover((ws, ws / "oof"))
    good = {}
    for tag, (o, t) in pairs.items():
        try:
            A, B = np.load(o), np.load(t)
        except Exception:
            continue
        if A.ndim == want_ndim and B.ndim == want_ndim and len(A) == n_train and len(B) == c["n_rows"]:
            good[tag] = (o, t)
    return good if len(good) >= min_models else None


def _snap_for(want_ndim: int):
    for ws in _snapshots():
        if _usable(ws, want_ndim):
            return ws
    return None


def _run_case(want_ndim: int, metric: str):
    ws = _snap_for(want_ndim)
    if ws is None:
        print(f"  [skip] no snapshot with {min(2, 9)}+ usable {want_ndim}-D pairs")
        return
    work = _stage(ws)
    os.chdir(work)
    try:
        r = blend.run(data_dir="data", dirs=(".", "oof", "work"), metric=metric, verbose=False)
        print(f"  {ws.name}: {r.text().splitlines()[0]}")
        assert r.ok, r.text()
        assert r.weights and abs(sum(r.weights.values()) - 1.0) < 1e-6, r.weights
        assert r.rows_used > 0 and np.isfinite(r.cv), r.text()
        assert r.per_model and all(np.isfinite(v) for v in r.per_model.values())
        rep = validate("submission/submission.csv", "data")
        assert rep.ok, rep.text()
        sub = pd.read_csv("submission/submission.csv")
        samp = pd.read_csv(contract("data")["sample_path"])
        assert list(sub.columns) == list(samp.columns), (list(sub.columns), list(samp.columns))
    finally:
        os.chdir(ROOT)
        shutil.rmtree(work.parent, ignore_errors=True)


def test_blend_multiclass_real_snapshot():
    _run_case(want_ndim=2, metric="auto")


def test_blend_vector_real_snapshot():
    _run_case(want_ndim=1, metric="auto")


def test_blend_cli_real_snapshot():
    ws = _snap_for(1)
    if ws is None:
        return
    work = _stage(ws)
    try:
        rc = os.system(f'cd {work} && PYTHONPATH={ROOT} "{sys.executable}" -m tools.blend '
                       f'--data data --dir . --dir oof --metric auto > run.log 2>&1')
        print((work / "run.log").read_text()[-400:])
        assert rc == 0, rc
        assert (work / "submission" / "submission.csv").exists()
    finally:
        shutil.rmtree(work.parent, ignore_errors=True)


def test_blend_rank_is_not_used_for_logloss():
    """The metric-appropriate space must beat naive rank-averaging on a log-loss task."""
    rng = np.random.default_rng(0)
    n, k = 600, 4
    y = rng.integers(0, k, size=n)
    good = np.eye(k)[y] * 0.7 + 0.3 / k + rng.random((n, k)) / 100
    weak = np.eye(k)[y] * 0.3 + 0.7 / k + rng.random((n, k)) / 50
    oofs = {"good": good / good.sum(1, keepdims=True), "weak": weak / weak.sum(1, keepdims=True)}
    tests = {kk: v[:50] for kk, v in oofs.items()}
    w, pred, info = blend.blend(oofs, tests, y, metric="auto")
    assert info["mode"] == "logp" and info["metric"] == "logloss"
    assert pred.shape == (50, k) and np.allclose(pred.sum(1), 1.0, atol=1e-6)
    assert w.get("good", 0) > w.get("weak", 0), w
    assert info["cv"] < info["per_model"]["weak"], info  # log_loss: lower is better


def test_discover_tags_and_skips(tmp_path=None):
    d = Path(tempfile.mkdtemp(prefix="btls_disc_"))
    try:
        for name in ["oof_lgb.npy", "pred_lgb.npy", "xgb_oof.npy", "xgb_test.npy", "oof.npy",
                     "test.npy", "oof_blend.npy", "test_blend.npy", "orphan_oof.npy"]:
            np.save(d / name, np.zeros((3, 2)))
        pairs = blend.discover((d,))
        assert set(pairs) == {"lgb", "xgb", ""}, pairs          # blend outputs never re-used
        assert pairs["xgb"][0].endswith("xgb_oof.npy")
        assert "orphan" not in pairs                             # no matching test file
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_blend_reports_instead_of_raising():
    d = Path(tempfile.mkdtemp(prefix="btls_blend_empty_"))
    try:
        (d / "submission").mkdir()
        r = blend.run(data_dir=str(d / "data"), dirs=(d,), verbose=False)
        assert not r.ok and r.problems and "Error" in r.problems[-1]
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for fn in [test_discover_tags_and_skips, test_blend_rank_is_not_used_for_logloss,
               test_blend_reports_instead_of_raising, test_blend_multiclass_real_snapshot,
               test_blend_vector_real_snapshot, test_blend_cli_real_snapshot]:
        print(fn.__name__)
        fn()
    print("all blend tests passed")
