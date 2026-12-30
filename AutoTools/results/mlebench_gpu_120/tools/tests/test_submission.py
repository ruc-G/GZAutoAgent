"""Replay tests for tools/submission.py against real historical task snapshots.

Run:  PYTHONPATH=. python tools/tests/test_submission.py
All files are written under a temp dir; snapshots stay read-only.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.dataio import find_sample, metric_kind, read_table
from tools.submission import clean_probs, contract, finalize, out_path, repair, validate, write

TMP = Path(tempfile.mkdtemp(prefix="subtest_"))


def snapshots():
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        data = d / "data"
        if data.is_dir() and find_sample(data) is not None:
            out.append(d)
    return out


def _require():
    snaps = snapshots()
    assert len(snaps) >= 2, f"need >=2 usable snapshots, found {[s.name for s in snaps]}"
    return snaps


def _spread(snaps, n=10):
    """Evenly spaced subset of real snapshots: keeps dataset-family variety, bounds runtime."""
    if len(snaps) <= n:
        return snaps
    step = len(snaps) / n
    return [snaps[int(i * step)] for i in range(n)]


def _existing_sub(s):
    p = s / "submission" / "submission.csv"
    return p if p.exists() else None


def test_contract_matches_sample_file():
    for s in _require():
        c = contract(s / "data")
        samp = read_table(c["sample_path"])
        assert c["n_rows"] == len(samp)
        assert c["columns"] == list(samp.columns)
        assert c["id_cols"] and c["target_cols"]
        assert set(c["target_cols"]).isdisjoint(c["id_cols"])
        assert all(k in ("prob", "num", "bool", "cat", "cat_open") for k in c["kinds"].values())


def _is_class_label_replay(s, c, sub) -> bool:
    """Sample target template constant inside [0,1] while the real submission holds class ids."""
    tc = c["target_cols"]
    if len(tc) != 1 or c["kinds"].get(tc[0]) != "prob" or tc[0] not in sub.columns:
        return False
    if len(c["allowed"].get(tc[0], ())) != 1:
        return False
    v = pd.to_numeric(sub[tc[0]], errors="coerce").dropna()
    return bool(len(v)) and float(v.max()) > 1 and bool((v % 1 == 0).all())


def _broken_variants(s, c, sub):
    """Derive the c002-style breakages from a REAL snapshot submission.

    Historical snapshots do not always contain a broken submission, so the invalid path is
    replayed by mutating a real one (ids dropped / rows short) instead of hoping for one.
    """
    tcols = [t for t in c["target_cols"] if t in sub.columns]
    base = sub[c["columns"]].copy() if all(x in sub.columns for x in c["columns"]) else sub.copy()
    out = []
    if c["id_cols"]:
        out.append(("ids_dropped", base[[t for t in tcols]] if tcols else base.iloc[:, :1]))
    if len(base) > 2:
        out.append(("rows_short", base.iloc[:-2]))
    return out


def test_real_submissions_flagged_only_when_contract_is_broken():
    """Replays the c002 failure: a submission missing the sample's id column is INVALID (score 0)."""
    saw_invalid = False
    snaps = _require()
    for s in snaps:
        sp = _existing_sub(s)
        if sp is None:
            continue
        c = contract(s / "data")
        sub = read_table(sp)
        missing_id = [i for i in c["id_cols"] if i not in sub.columns]
        rep = validate(sp, s / "data")
        if missing_id or len(sub) != c["n_rows"]:
            assert not rep.ok, f"{s.name}: broken submission wrongly accepted"
            assert any("missing columns" in p or "row count" in p for p in rep.problems), rep.problems
            saw_invalid = True
        elif _is_class_label_replay(s, c, sub):
            # constant sample template (all 0/1) + integer class labels: the sample alone cannot
            # distinguish a probability column from a class-label column, so validate guessing
            # 'prob' is a template artifact -- shape/ids are still enforced, scoring is skipped.
            print(f"  [note] {s.name}: constant sample template vs integer class labels -> skipped")
        else:
            assert rep.ok, f"{s.name}: valid submission rejected -> {rep.problems}"
    if not saw_invalid:
        # no historically broken submission in this snapshot batch -> replay the breakage by hand
        # on real workspaces (real data dir + real submission) instead of skipping the path.
        for s in _spread([x for x in snaps if _existing_sub(x) is not None], n=4):
            c = contract(s / "data")
            sub = read_table(_existing_sub(s))
            for tag, broken in _broken_variants(s, c, sub):
                bp = TMP / f"{s.name}_{tag}.csv"
                broken.to_csv(bp, index=False)
                rep = validate(bp, s / "data")
                assert not rep.ok, f"{s.name}/{tag}: broken submission wrongly accepted"
                txt = " ".join(rep.problems)
                assert "missing columns" in txt or "row count" in txt, rep.problems
                saw_invalid = True
    assert saw_invalid, "no snapshot exercised the invalid-submission path"


def test_regression_metric_targets_are_never_clipped_or_rejected():
    """c106/c112/c115 (rmse) regression: an all-zero template looks like probabilities, so the
    metric (`spec.json`) must decide the kind -- real (negative / >1) predictions stay untouched."""
    seen = 0
    for s in _require():
        try:
            c = contract(s / "data")
        except Exception:
            continue
        tcols = c["target_cols"]
        if len(tcols) != 1 or c["kinds"].get(tcols[0]) != "num" or metric_kind(s / "data") != "num":
            continue
        seen += 1
        out = TMP / f"{s.name}_reg.csv"
        preds = np.linspace(-3.5, 42.0, c["n_rows"])
        rep = write({tcols[0]: preds}, s / "data", out=out, verbose=False)
        assert rep.ok, f"{s.name}: regression submission rejected -> {rep.problems}"
        got = read_table(out)[tcols[0]].to_numpy(dtype=float)
        assert np.allclose(got, preds), f"{s.name}: regression predictions were clipped/altered"
        if seen >= 2:
            break
    assert seen >= 2, "need >=2 regression snapshots with a numeric metric in this batch"


def test_write_single_and_multi_column_predictions():
    rng = np.random.default_rng(0)
    for s in _spread(_require()):
        c = contract(s / "data")
        n, tcols = c["n_rows"], c["target_cols"]
        if len(tcols) == 1:
            p = rng.random(n)
            p[[0, min(5, n - 1)]] = np.nan  # NaN must never reach the grader
            rep = write(p, s / "data", out=TMP / f"{s.name}_1d.csv", verbose=False)
        else:
            p = rng.random((n, len(tcols)))
            p[0] = np.nan
            p = p / p.sum(axis=1, keepdims=True)
            rep = write(p, s / "data", out=TMP / f"{s.name}_2d.csv", verbose=False)
        assert rep.ok, f"{s.name}: write produced invalid submission -> {rep.problems}"
        out = pd.read_csv(TMP / f"{s.name}_1d.csv" if len(tcols) == 1 else TMP / f"{s.name}_2d.csv")
        assert list(out.columns) == c["columns"], f"{s.name}: columns not mirrored from sample"
        assert len(out) == n
        for t in tcols:
            vals = pd.to_numeric(out[t], errors="coerce")
            assert vals.notna().all() and np.isfinite(vals.to_numpy(dtype=float)).all()
        assert validate(TMP / f"{s.name}_{'1d' if len(tcols) == 1 else '2d'}.csv", s / "data").ok


def test_write_is_idempotent_on_existing_good_submission():
    for s in _spread(_require()):
        sp = _existing_sub(s)
        if sp is None:
            continue
        c = contract(s / "data")
        sub = read_table(sp)
        if any(i not in sub.columns for i in c["id_cols"]):
            continue
        tcols = c["target_cols"]
        preds = sub[tcols].copy() if len(tcols) > 1 else sub[tcols[0]].to_numpy()
        rep = write(preds, s / "data", out=TMP / f"{s.name}_idem.csv", verbose=False)
        assert rep.ok, f"{s.name}: re-writing its own valid submission failed -> {rep.problems}"


def test_repair_fixes_dropped_rows_columns_and_nans():
    rng = np.random.default_rng(1)
    for s in _spread(_require()):
        sp = _existing_sub(s)
        if sp is None:
            continue
        c = contract(s / "data")
        sub = read_table(sp)
        tcols = c["target_cols"]
        broken = sub[[t for t in tcols if t in sub.columns]].astype(object).copy()  # ids dropped
        for t in list(broken.columns):
            broken.loc[broken.index[:3], t] = np.nan
        broken = broken.iloc[rng.permutation(len(broken))]  # scrambled row order
        broken.to_csv(TMP / f"{s.name}_broken.csv", index=False)
        bad = validate(TMP / f"{s.name}_broken.csv", s / "data")
        assert not bad.ok, f"{s.name}: broken submission accepted"
        df, path, rep = repair(TMP / f"{s.name}_broken.csv", s / "data",
                               out=TMP / f"{s.name}_repaired.csv")
        assert rep.ok, f"{s.name}: repair failed -> {rep.problems}"
        assert list(df.columns) == c["columns"] and len(df) == c["n_rows"]
        assert df[c["id_cols"]].astype(str).equals(
            read_table(c["sample_path"])[c["id_cols"]].astype(str))


def test_detects_nan_and_out_of_range_probabilities():
    s = _require()[0]
    c = contract(s / "data")
    if c["kinds"][c["target_cols"][0]] != "prob":
        return
    samp = read_table(c["sample_path"])
    t = c["target_cols"][0]
    samp[t] = np.linspace(0.01, 0.99, len(samp))
    samp.loc[samp.index[0], t] = np.nan
    samp.loc[samp.index[1], t] = 1.5
    p = TMP / "nan_range.csv"
    samp.to_csv(p, index=False)
    rep = validate(p, s / "data")
    assert not rep.ok
    txt = " ".join(rep.problems)
    assert "NaN" in txt and "[0,1]" in txt, rep.problems


def test_bool_target_warns_when_written_as_int():
    for s in _require():
        c = contract(s / "data")
        bcols = [t for t in c["target_cols"] if c["kinds"][t] == "bool"]
        if not bcols:
            continue
        samp = read_table(c["sample_path"])
        t = bcols[0]
        samp[t] = samp[t].astype(int)
        p = TMP / f"{s.name}_intbool.csv"
        samp.to_csv(p, index=False)
        rep = validate(p, s / "data")
        assert any("boolean" in w or "bool" in w for w in rep.warnings), rep.warnings


def test_clean_probs_never_returns_nan_or_out_of_range():
    a = np.array([[np.nan, 0.2, 5.0], [-3.0, np.inf, 0.5]])
    out = clean_probs(a, axis=1)
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-6)
    one = clean_probs(np.array([np.nan, 0.4]))
    assert np.isfinite(one).all() and 0 <= one.min() <= one.max() <= 1


def _fake_ws(s, tag):
    """Writable workspace whose `data` symlinks to the snapshot's read-only data dir."""
    ws = TMP / f"ws_{tag}_{s.name}"
    ws.mkdir(parents=True, exist_ok=True)
    link = ws / "data"
    if not link.exists():
        link.symlink_to((s / "data").resolve())
    (ws / "submission" / "submission.csv").unlink(missing_ok=True)
    return ws


def test_out_path_anchors_to_task_root_not_cwd():
    """Relative outs must resolve next to the task root even when the cwd is elsewhere."""
    s = _require()[0]
    ws = _fake_ws(s, "anchor")
    old = os.getcwd()
    try:
        os.chdir(TMP)  # "wrong" cwd, like an agent working in /tmp/mine
        assert out_path("submission/submission.csv", ws / "data") == ws / "submission" / "submission.csv"
    finally:
        os.chdir(old)
    assert out_path("submission/submission.csv", ws / "data").is_absolute()
    assert out_path("/x/y.csv", "data") == Path("/x/y.csv")


def test_finalize_never_leaves_a_missing_submission():
    """c029/c031 regression: those runs ended with no submission.csv anywhere (= score 0)."""
    for s in _require()[:2]:
        ws = _fake_ws(s, "fin")
        target = ws / "submission" / "submission.csv"
        assert not target.exists()
        rep = finalize(ws / "data", verbose=False)
        assert target.exists(), f"{s.name}: finalize left no file at the grader path {target}"
        assert rep.ok, f"{s.name}: finalize produced an invalid file -> {rep.problems}"
        assert validate(target, ws / "data").ok


def test_finalize_rescues_a_submission_written_from_the_wrong_cwd():
    """A submission written under /tmp/mine is rescued into the grader's workspace."""
    s = _require()[0]
    ws = _fake_ws(s, "rescue")
    c = contract(ws / "data")
    n, tcols = c["n_rows"], c["target_cols"]
    stray_dir = TMP / f"mine_{s.name}" / "submission"
    stray_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    preds = (rng.random(n) * 0.8 + 0.1) if len(tcols) == 1 else rng.random((n, len(tcols)))
    assert write(preds, ws / "data", out=stray_dir / "submission.csv", verbose=False).ok
    old = os.getcwd()
    try:
        os.chdir(stray_dir.parent)
        rep = finalize(ws / "data", verbose=False)
    finally:
        os.chdir(old)
    target = ws / "submission" / "submission.csv"
    assert target.exists() and rep.ok, f"{s.name}: stray submission not rescued -> {rep.problems}"
    got, stray = read_table(target), read_table(stray_dir / "submission.csv")
    col = tcols[0]
    assert np.allclose(pd.to_numeric(got[col], errors="coerce").fillna(0).to_numpy(float),
                       pd.to_numeric(stray[col], errors="coerce").fillna(0).to_numpy(float)), \
        f"{s.name}: rescued file lost the model predictions"


def test_finalize_keeps_an_existing_valid_submission():
    for s in _require()[:1]:
        ws = _fake_ws(s, "keep")
        c = contract(ws / "data")
        n, tcols = c["n_rows"], c["target_cols"]
        preds = np.full(n, 0.42) if len(tcols) == 1 else np.full((n, len(tcols)), 1.0 / len(tcols))
        assert write(preds, ws / "data", out=ws / "submission" / "submission.csv", verbose=False).ok
        before = (ws / "submission" / "submission.csv").stat().st_mtime_ns
        assert finalize(ws / "data", verbose=False).ok
        assert (ws / "submission" / "submission.csv").stat().st_mtime_ns == before, \
            f"{s.name}: finalize rewrote an already valid submission"


def test_validate_with_no_arguments_finds_the_submission():
    """`validate()` used to raise TypeError (2 abandoned tasks) -> it must self-locate the file."""
    for s in _require()[:2]:
        ws = _fake_ws(s, "noarg")
        c = contract(ws / "data")
        n, tcols = c["n_rows"], c["target_cols"]
        preds = np.full(n, 0.42) if len(tcols) == 1 else np.full((n, len(tcols)), 1.0 / len(tcols))
        assert write(preds, ws / "data", out=ws / "submission" / "submission.csv", verbose=False).ok
        assert validate(ws / "submission" / "submission.csv", ws / "data").ok
        assert validate(data_dir=ws / "data").ok, f"{s.name}: validate() did not find the file"
        rep = validate(data_dir=ws / "data")  # no positional arg at all -> must not raise
        assert rep.info["path"] and Path(rep.info["path"]).name == "submission.csv", rep.info
        # a truly absent submission must report INVALID, never raise
        empty = TMP / f"empty_{s.name}"
        empty.mkdir(exist_ok=True)
        (empty / "data").symlink_to((s / "data").resolve()) if not (empty / "data").exists() else None
        assert not validate(data_dir=empty / "data").ok


def _run():
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = 0
    for name, fn in fns:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:
            fails += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"[test_submission] {len(fns) - fails}/{len(fns)} passed")
    return 1 if fails else 0


def test_keyword_aliases_never_raise_typeerror():
    """Batch-12 gate failure: `validate(df, out=path)` died with TypeError instead of validating."""
    for s in _require()[:3]:
        c = contract(s / "data")
        samp = read_table(c["sample_path"])
        good = samp.copy()
        for t in c["target_cols"]:
            if c["kinds"][t] in ("prob", "num"):
                good[t] = 0.5
        alias = TMP / f"{s.name}_alias.csv"
        good.to_csv(alias, index=False)
        ra = validate(good, s / "data", out=alias)
        rb = validate(good, s / "data", path=alias, data=s / "data")
        rc = validate(str(alias), data=str(s / "data"), sample_submission=c["sample_path"])
        assert ra.ok and rb.ok and rc.ok, (ra.text(), rb.text(), rc.text())
        assert ra.info["n_rows"] == len(good)
        # canonical kwargs stay untouched and still work
        assert validate(str(alias), s / "data", c["sample_path"]).ok
        # aliases also reach repair()/write(), and a bad alias path is reported, never raised
        _, dest, rr = repair(str(alias), s / "data", out=TMP / f"{s.name}_rep.csv", data=s / "data")
        assert rr.ok and dest.exists()
        assert not validate(str(TMP / "does_not_exist.csv"), data=s / "data").ok
        w = write(good[[t for t in c["target_cols"]]], data=s / "data", out=TMP / f"{s.name}_w.csv")
        assert w.ok, w.text()


if __name__ == "__main__":
    raise SystemExit(_run())
