"""Replay tests for tools/predaudit.py against real historical task snapshots.

Run:  PYTHONPATH=. python tools/tests/test_predaudit.py
Snapshots are read-only; anything written goes to a temp dir.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.dataio import find_sample
from tools.predaudit import Audit, audit_array, frame_warnings, scan
from tools.submission import validate

TMP = Path(tempfile.mkdtemp(prefix="predaudit_"))


def snapshots():
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    if not root.is_dir():
        return []
    return [d for d in sorted(root.iterdir()) if (d / "data").is_dir() and find_sample(d / "data")]


def pred_files(snap):
    return sorted([p for p in snap.rglob("*.npy") if any(k in p.name.lower() for k in ("oof", "test", "pred"))]
                  + [p for p in snap.rglob("submission*.csv")])[:12]


def usable(n=2):
    """Snapshots that actually ship prediction artifacts (bounded, keeps the test fast)."""
    out = [s for s in snapshots() if pred_files(s)]
    assert len(out) >= n, f"need >= {n} snapshots with predictions, got {[s.name for s in out]}"
    return out


def test_scan_real_snapshots():
    snaps = usable(2)
    seen_healthy = seen_shape = 0
    for s in snaps[:6]:
        audits = scan([s, s / "submission", s / "work"], data_dir=s / "data", max_files=12)
        assert audits, f"{s.name}: scan found nothing although predictions exist"
        for a in audits:
            assert isinstance(a, Audit)
            assert "predaudit" in a.text()
            assert a.flags or a.notes or a.ok
            seen_shape += 1
            seen_healthy += int(a.ok)
    assert seen_shape >= 3 and seen_healthy >= 1, (seen_shape, seen_healthy)
    print(f"  PASS test_scan_real_snapshots: {seen_shape} real artifacts audited, {seen_healthy} healthy")


def test_real_degenerate_history_is_flagged():
    """Real arrays + the failure modes seen in past batches (zero rows, uniform fill, collapse)."""
    snaps = usable(2)
    hit_hist = hit_uniform = 0
    for s in snaps[:6]:
        for p in pred_files(s):
            try:
                arr = np.load(p, allow_pickle=True) if p.suffix == ".npy" else None
            except Exception:
                continue
            if arr is None or arr.size == 0:
                continue
            m = np.asarray(arr, dtype=float)
            m = m.reshape(len(m), -1) if m.ndim > 1 else m.reshape(-1, 1)
            if m.shape[0] < 4:
                continue
            # 1. the real artifact as shipped: must never raise and must be self-consistent
            rep = audit_array(arr, p.name)
            assert isinstance(rep.degenerate, bool)
            if rep.degenerate:
                hit_hist += 1  # a real degenerate artifact from a past run (e.g. all-zero test_pred)
            # 2. all-zero rows (pipeline died mid-fold / pte[fold:]*=0) -> flagged
            zeroed = np.zeros_like(m)
            rz = audit_array(zeroed, "zeroed")
            assert rz.degenerate and any("all-zero" in f or "constant" in f for f in rz.flags), rz.text()
            # 3. uniform fill (the fallback that scored log_loss == ln(K)) -> flagged
            if m.shape[1] > 1:
                uni = np.full_like(m, 1.0 / m.shape[1])
                ru = audit_array(uni, "uniform")
                assert ru.degenerate and any("uniform" in f for f in ru.flags), ru.text()
                hit_uniform += 1
                # 4. single-class collapse -> flagged
                col = np.zeros_like(m)
                col[:, m.shape[1] - 1] = 1.0
                rc = audit_array(col, "collapsed")
                assert rc.degenerate, rc.text()
            # 5. NaN rows must be reported, not raised
            bad = m.copy()
            bad[0, 0] = np.nan
            rb = audit_array(bad, "nan")
            assert any("NaN" in n for n in rb.notes), rb.text()
            # 6. OOF vs labels: uniform predictions must lose to the uniform baseline
            if p.name.lower().startswith("oof") and s.joinpath("data", "train.csv").is_file():
                tr = pd.read_csv(s / "data" / "train.csv", nrows=len(m) + 1)
                ycol = tr[tr.columns[-1]]
                if len(tr) == len(m) and m.shape[1] > 1 and ycol.dtype != object:
                    y = ycol.to_numpy()
                    if y.max() < m.shape[1]:
                        rl = audit_array(np.full_like(m, 1.0 / m.shape[1]), "oof_uniform", labels=y)
                        assert rl.degenerate and any("log_loss" in f for f in rl.flags), rl.text()
                        break
    assert hit_uniform >= 1, "no multi-column prediction artifacts found to degrade"
    print(f"  PASS test_real_degenerate_history_is_flagged "
          f"(real degenerate artifacts found: {hit_hist}, uniform cases: {hit_uniform})")


def test_degenerate_submission_reaches_validate_and_cli():
    """The guard must fire exactly where agents already look: validate() and the CLI."""
    from tools.predaudit import main as pa_main
    from tools.submission import contract

    fired = None
    for s in usable(2)[:6]:
        c = contract(s / "data")
        prob_cols = [t for t in c["target_cols"] if c["kinds"][t] == "prob"]
        if not prob_cols:
            continue
        samp = pd.read_csv(find_sample(s / "data"))
        fill = 1.0 / len(prob_cols) if len(prob_cols) > 1 else 0.5
        sub = pd.DataFrame({t: np.full(len(samp), fill) for t in prob_cols})
        for icol in reversed(c["id_cols"]):
            sub.insert(0, icol, samp[icol].to_numpy())
        d = TMP / s.name
        d.mkdir(parents=True, exist_ok=True)
        f = d / "submission.csv"
        sub[c["columns"]].to_csv(f, index=False)
        rep = validate(f, s / "data")
        assert rep.ok, rep.text()  # shape is fine -- only the audit can catch it
        assert any("DEGENERATE" in w for w in rep.warnings), rep.text()
        assert pa_main([str(d)]) == 1, f"{s.name}: CLI did not flag the uniform submission"
        assert pa_main([str(d), "--quiet"]) == 1
        fired = s.name
        break
    assert fired, "no snapshot with probability columns found"
    # frame_warnings is quiet on a healthy real matrix
    for p in pred_files(usable(1)[0]):
        if p.suffix != ".npy":
            continue
        m = np.asarray(np.load(p, allow_pickle=True), float)
        if m.ndim == 2 and m.shape[1] > 1 and np.isfinite(m).all() and np.std(m, axis=0).max() > 1e-3:
            assert frame_warnings(m, "healthy") == []
            break
    print(f"  PASS test_degenerate_submission_reaches_validate_and_cli ({fired})")


def _run():
    print("[test_predaudit]")
    for fn in (test_scan_real_snapshots, test_real_degenerate_history_is_flagged,
               test_degenerate_submission_reaches_validate_and_cli):
        fn()
    print("[test_predaudit] ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run())
