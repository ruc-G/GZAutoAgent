"""Replay tests for tools/safety.py against real historical task snapshots.

Run:  PYTHONPATH=. python tools/tests/test_safety.py
Writes only under a temp dir; snapshots stay read-only. Keeps row caps small so the
whole file stays well under the 15s budget.
"""
import contextlib
import io
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.dataio import find_file, find_sample, read_table
from tools.safety import _label_col, _split_cols, baseline, ensure, main
from tools.submission import contract, validate

TMP = Path(tempfile.mkdtemp(prefix="safetytest_"))


def snapshots():
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if (d / "data").is_dir() and find_sample(d / "data") is not None:
            out.append(d)
    return out


def _require():
    snaps = snapshots()
    assert len(snaps) >= 2, f"need >=2 usable snapshots, found {[s.name for s in snaps]}"
    return snaps


def _tabular_snaps(limit=3):
    """Snapshots whose train/test are real tables WITH numeric features -> the numeric model path runs
    (text-only tables such as SMILES take the tfidf path and are covered by _text_snaps)."""
    out = []
    for s in _require():
        d = s / "data"
        names = [p.name for p in d.iterdir() if p.is_file()]
        csvs = [n for n in names if n.lower().endswith((".csv", ".tsv", ".parquet"))]
        if not (any("train" in n for n in csvs) and any("test" in n for n in csvs)):
            continue
        try:  # header-only peek so the scan stays cheap
            c = contract(d)
            tr, te = read_table(find_file("train", d), nrows=50), read_table(find_file("test", d), nrows=50)
            if tr is None or te is None:
                continue
            if not _split_cols(tr, te, _label_col(tr, te, c), c)[0]:
                continue
        except Exception:
            continue
        out.append(s)
        if len(out) >= limit:
            break
    need = min(2, limit)
    assert len(out) >= need, f"need >={need} tabular snapshots, got {[s.name for s in out]}"
    return out


def test_ensure_writes_valid_submission_on_every_snapshot():
    for s in _require():
        out = TMP / f"{s.name}_ensure.csv"
        r = ensure(s / "data", out, force=True, verbose=False)
        assert r.ok and r.method == "trivial-fill", (s.name, r.text())
        rep = validate(out, s / "data")
        assert rep.ok, (s.name, rep.problems)
        assert len(read_table(out)) == len(read_table(find_sample(s / "data")))


def test_ensure_is_idempotent_and_forceable():
    s = _require()[0]
    out = TMP / "idem.csv"
    ensure(s / "data", out, force=True, verbose=False)
    out.write_text(out.read_text().replace("\n", "\n"))  # touch nothing but keep file
    r = ensure(s / "data", out, force=False, verbose=False)
    assert r.ok and r.method == "existing", r.text()
    r2 = ensure(s / "data", out, force=True, verbose=False)
    assert r2.ok and r2.method == "trivial-fill", r2.text()


def test_baseline_beats_trivial_fill_on_tabular_snapshots():
    """The bounded model must fit, stay inside the budget and leave a VALID submission."""
    for s in _tabular_snaps(2):
        out = TMP / f"{s.name}_base.csv"
        t0 = time.time()
        r = baseline(s / "data", out, budget_s=15, max_rows=3000, verbose=False)
        assert r.seconds < 15, (s.name, r.text())
        assert time.time() - t0 < 30, s.name
        assert r.ok, (s.name, r.text())
        rep = validate(out, s / "data")
        assert rep.ok, (s.name, rep.problems)
        assert r.method != "trivial-fill", f"{s.name}: unexpectedly fell back -> {r.text()}"
        assert r.cv is not None and r.cv == r.cv, f"{s.name}: no holdout score -> {r.text()}"


def _text_snaps(limit=2):
    """Snapshots whose train table carries a free-text column (same rule safety.baseline uses).

    Scanning the headers first keeps this test seconds instead of minutes: running baseline on
    every snapshot until a text one shows up used to eat the whole 90s test budget.
    """
    out = []
    for s in _require():
        try:
            c = contract(s / "data")
            tr_p, te_p = find_file("train", s / "data"), find_file("test", s / "data")
            if tr_p is None or te_p is None:
                continue
            train, test = read_table(tr_p, nrows=400), read_table(te_p, nrows=200)
            if train is not None and test is not None:
                if _split_cols(train, test, _label_col(train, test, c), c)[2]:
                    out.append(s)
        except Exception:
            continue
        if len(out) >= limit:
            break
    return out


def test_baseline_handles_text_snapshot_if_present():
    """Text tasks were the slowest to get a submission in past batches -> tfidf+linear path."""
    snaps = _text_snaps(2)
    if not snaps:
        print("  [skip] no free-text snapshot among the snapshots")
        return
    for s in snaps:
        out = TMP / f"{s.name}_txt.csv"
        try:
            r = baseline(s / "data", out, budget_s=10, max_rows=3000, verbose=False)
        except Exception as exc:  # a broken snapshot must never crash the safety net
            raise AssertionError(f"{s.name}: baseline raised {type(exc).__name__}: {exc}")
        assert r.ok and validate(out, s / "data").ok, (s.name, r.text())
        assert "tfidf" in r.method, (s.name, r.text())
        assert r.cv is not None and r.cv == r.cv, (s.name, r.text())
        assert r.seconds < 10, f"{s.name}: text baseline blew its budget ({r.seconds:.1f}s)"


def test_baseline_handles_non_tabular_dataset():
    """Non-table datasets must still yield a contract-valid file; .npz arrays get a real model."""
    cands = []
    for s in _require():
        names = [p.name for p in (s / "data").iterdir()]
        if any(n.lower().endswith((".csv", ".tsv")) and "train" in n.lower() for n in names):
            continue
        npz = any(n.lower().endswith(".npz") and "train" in n.lower() for n in names)
        cands.append((npz, s))
    cands.sort(key=lambda t: not t[0])  # .npz arrays first
    for is_npz, s in cands[:2]:
        out = TMP / f"{s.name}_fb.csv"
        r = baseline(s / "data", out, budget_s=8, max_rows=600, verbose=False)
        assert r.ok and validate(out, s / "data").ok, (s.name, r.text())
        if is_npz:  # featurised by tools.arrays -> not a constant fill anymore
            assert not r.fallback, (s.name, r.text())


def _path_only(s) -> bool:
    """True when the train table has (almost) no features -- the same trigger baseline uses to
    attach media frames (a snapshot with real feature columns never touches tools.media)."""
    try:
        c = contract(s / "data")
        tr = read_table(find_file("train", s / "data"), nrows=300)
        te = read_table(find_file("test", s / "data"), nrows=50)
        if tr is None or te is None:
            return False
        num, cat, text = _split_cols(tr, te, _label_col(tr, te, c), c)
        return not text and len(num) + len(cat) <= 8
    except Exception:
        return False


def _media_snaps():
    """One audio + one image snapshot whose csv only carries paths to a folder of media files."""
    audio, image = [], []
    for s in _require():
        for sub in sorted((s / "data").iterdir()):
            if sub.is_dir() and _path_only(s):
                first = list(sub.glob("*"))[:5]
                if len(first) < 5:
                    continue
                is_audio = any(q.suffix in (".wav", ".aif", ".aiff", ".flac", ".ogg") for q in first)
                (audio if is_audio else image).append((s, "audio" if is_audio else "image"))
                break
    out = audio[:1] + image[:1]  # first audio + first image snapshot (bounded, no extra rglob)
    assert len(out) >= 2, f"need an audio and an image snapshot, got {[s.name for s, _ in out]}"
    return out


def test_baseline_uses_media_frames_on_audio_image_snapshots():
    """A path-only csv (audio/image folder) must get real features, not a trivial fill."""
    for s, fam in _media_snaps():
        out = TMP / f"{s.name}_media.csv"
        t0 = time.time()
        r = baseline(s / "data", out, budget_s=8, max_rows=600, verbose=False)
        assert r.ok, (s.name, r.text())
        assert time.time() - t0 < 12, f"{s.name}: media baseline too slow ({time.time() - t0:.1f}s)"
        assert r.method != "trivial-fill", f"{s.name}: fell back -> {r.text()}"
        assert f"+{fam}" in r.method, f"{s.name}: no media features in method -> {r.text()}"
        assert r.cv is not None and r.cv == r.cv, f"{s.name}: no holdout -> {r.text()}"
        assert validate(out, s / "data").ok, (s.name, r.problems)


def test_cli_go_leaves_valid_submission():
    s = _tabular_snaps(1)[0]
    out = TMP / "cli_go.csv"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["go", "--data", str(s / "data"), "--out", str(out), "--budget", "15", "--rows", "2000"])
    assert rc == 0, buf.getvalue()[-500:]
    assert validate(out, s / "data").ok, buf.getvalue()[-500:]
    assert "[safety]" in buf.getvalue() and "[dataio]" in buf.getvalue()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        t0 = time.time()
        fn()
        print(f"PASS {fn.__name__} ({time.time() - t0:.2f}s)", flush=True)
    print(f"all {len(fns)} safety tests passed")
