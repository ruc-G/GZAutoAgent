"""Replay tests for tools/dataio.py against real historical task snapshots.

Run:  PYTHONPATH=. python tools/tests/test_dataio.py
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.dataio import (archive_sample, archives, extract, find_file, find_sample, find_task_data,
                          infer_id_columns, load_tables, looks_like_task_data, metric_kind, spec, subdirs,
                          summarize)


TMP = Path(tempfile.mkdtemp(prefix="dataiotest_"))


def snapshots():
    """Historical task dirs whose `data/` symlink resolves (dynamic discovery)."""
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        data = d / "data"
        if data.is_dir() and any(data.iterdir()):
            out.append(d)
    return out


def _require():
    snaps = snapshots()
    assert len(snaps) >= 2, f"need >=2 usable snapshots, found {[s.name for s in snaps]}"
    return snaps


def _with_sample():
    """(snapshot, sample_path) pairs where a plain template file exists (packed archives are
    reported by summarize()/archive_sample() instead -- see the archive tests below)."""
    out = [(s, find_sample(s / "data")) for s in _require()]
    out = [(s, sp) for s, sp in out if sp is not None]
    assert len(out) >= 2, f"need >=2 snapshots with a plain sample file, got {[s.name for s, _ in out]}"
    return out


def test_sample_submission_found_in_every_snapshot():
    packed = []
    for s in _require():
        sp = find_sample(s / "data")
        if sp is None:  # template packed inside a zip/tar (c089) -> must be REPORTED, not silent
            mem = archive_sample(s / "data")
            assert mem, f"{s.name}: neither a plain sample file nor a packed member resolved"
            assert mem.split("::", 1)[1] in summarize(s / "data"), f"{s.name}: packed template unreported"
            packed.append(s.name)
            continue
        assert sp.exists() and sp.suffix in (".csv", ".gz", ".parquet"), f"{s.name}: bad sample path {sp}"
    print(f"  {len(packed)} snapshot(s) ship the template inside an archive: {packed}")


def test_null_named_sample_submission_is_resolved():
    """Regression: names like `sample_submission_null.csv` broke `data/sample_submission.csv` guesses."""
    names = []
    for s, sp in _with_sample():
        names.append(sp.name)
        if sp.name != "sample_submission.csv":
            assert "sub" in sp.name.lower() or "answer" in sp.name.lower(), sp.name
    assert any(n != "sample_submission.csv" for n in names) or len(names) >= 2


def test_load_tables_rows_consistent():
    for s, _sp in _with_sample():
        d = load_tables(s / "data", nrows=200)
        assert d["sample"] is not None, f"{s.name}: sample table not loaded"
        assert len(d["sample"]) > 0
        tr_path = d["paths"].get("train")
        assert tr_path is not None and tr_path.exists(), f"{s.name}: train file not resolved"
        if tr_path.name.lower().endswith((".csv", ".tsv", ".parquet", ".gz", ".json", ".jsonl")):
            assert d["train"] is not None and len(d["train"].columns) >= 2, f"{s.name}: train not loaded"
        else:
            assert d["train"] is None, f"{s.name}: non-tabular train must not be parsed"


def test_record_list_json_tables_are_parsed():
    """c029 regression: `train.json`/`test.json` were invisible, so no model could be fitted."""
    seen = 0
    for s in _require():
        tr, te = find_file("train", s / "data"), find_file("test", s / "data")
        if tr is None or tr.suffix != ".json":
            continue
        seen += 1
        t = load_tables(s / "data", nrows=100)
        assert t["train"] is not None and t["train"].shape[1] >= 2, f"{s.name}: train.json not parsed"
        assert t["test"] is not None and len(t["test"]) > 0, f"{s.name}: test.json not parsed"
        assert t["test"].shape[1] >= 2
        txt = summarize(s / "data")
        assert "TRAIN" in txt and "TEST" in txt, f"{s.name}: json roles missing from summary"
    if seen == 0:  # no json task in this snapshot batch -> keep the check, don't fail the suite
        print("  [skip] no snapshot with a record-list .json train file in this batch")


def test_find_file_roles_point_at_distinct_tables():
    for s in _require():
        tr, te, sp = find_file("train", s / "data"), find_file("test", s / "data"), find_sample(s / "data")
        assert tr is not None and tr != sp, f"{s.name}: train role unresolved"
        assert te is not None, f"{s.name}: test role unresolved"
        assert te != tr and te != sp and tr != sp, f"{s.name}: roles collide {tr.name}/{te.name}/{sp.name}"


def test_id_and_target_columns_are_disjoint():
    for s, _sp in _with_sample():
        tables = load_tables(s / "data", nrows=50)
        samp, test = tables["sample"], tables["test"]  # test may be an .npz (None)
        assert samp is not None
        ids = infer_id_columns(samp, test)
        assert ids, f"{s.name}: no id columns inferred"
        targets = [c for c in samp.columns if c not in ids]
        assert targets, f"{s.name}: no target columns inferred for {list(samp.columns)}"
        if test is not None:
            assert not set(targets) & set(test.columns), f"{s.name}: target overlap {targets}"


def test_summarize_reports_contract_and_files():
    n_plain = 0
    for s in _require():
        txt = summarize(s / "data")
        assert "[contract]" in txt and "SAMPLE" in txt, f"{s.name}: incomplete summary ->\n{txt}"
        assert "[contract] NO sample" not in txt, f"{s.name}: template exists but was reported missing"
        sp = find_sample(s / "data")
        if sp is None:  # packed inside an archive -> the member must be named in the summary
            assert archive_sample(s / "data") in txt, f"{s.name}: packed template unnamed ->\n{txt}"
        else:
            assert sp.name in txt, f"{s.name}: sample file unnamed ->\n{txt}"
            n_plain += 1
    assert n_plain >= 2, "need >=2 snapshots exercising the plain sample-submission contract"


def test_spec_reports_metric_thresholds_and_kind():
    """The harness `spec.json` (sibling of data/) must be surfaced: metric drives prob-vs-number."""
    saw = 0
    for s in _require():
        sp = spec(s / "data")
        if not sp:
            continue
        saw += 1
        assert sp.get("metric"), f"{s.name}: spec without a metric -> {sp}"
        k = metric_kind(s / "data")
        assert k in ("prob", "num", None), f"{s.name}: bad metric kind {k}"
        if "pass_threshold" in sp:
            assert str(sp["metric"]) in summarize(s / "data"), f"{s.name}: metric missing from summary"
    assert saw >= 2, f"need >=2 snapshots with harness spec metadata, got {saw}"
    # metric -> kind mapping is the contract submission.py relies on for regression tasks
    assert metric_kind(snapshots()[0] / "data") in ("prob", "num", None)


def test_subdirs_counted_for_folder_datasets():
    total = 0
    for s in _require():
        sub = subdirs(s / "data")
        total += len(sub)
        for name, n in sub.items():
            assert n > 0, f"{s.name}: empty subdir {name}"
    assert total >= 0  # folder datasets are optional, but counting must not crash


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
    print(f"[test_dataio] {len(fns) - fails}/{len(fns)} passed")
    return 1 if fails else 0


# ----------------------------------------------------------------- archives
def snapshot_dirs_with_archives():
    """Snapshots whose data/ holds a .zip/.tar (Kaggle-style packs: audio, images, json)."""
    from tools.dataio import archives

    return [(s, archives(s / "data")) for s in snapshots() if archives(s / "data")]


def test_archives_are_detected_and_peeked_without_extracting():
    """Regression (c033 whale): train/test lived inside train2.zip/test2.zip, dataio showed nothing."""
    found = snapshot_dirs_with_archives()
    assert len(found) >= 2, f"need >=2 snapshots with archives, got {[s.name for s, _ in found]}"
    for snap, arch in found:
        for name, info in arch.items():
            assert info["n"] > 0, f"{snap.name}: {name} has no members"
            assert info["mb"] > 0
            assert info["exts"], f"{snap.name}: {name} no extension histogram"


def test_archive_members_resolve_train_test_roles():
    """A `train*.zip` / `test*.zip` must bind the role instead of leaving train/test unresolved."""
    checked = 0
    for snap, arch in snapshot_dirs_with_archives():
        for role in ("train", "test"):
            hit = find_file(role, snap / "data")
            if hit is not None and hit.name.lower().endswith((".zip", ".tar", ".tgz")):
                assert any(hit.name == a for a in arch), f"{snap.name}: {hit.name} not in archives()"
                checked += 1
    assert checked >= 2, f"expected archive-bound train/test roles, got {checked}"


def test_extract_is_bounded_and_cheap():
    """extract() must honour `limit` (never unpack a 100MB archive) and land under a temp dir."""
    import tempfile

    found = snapshot_dirs_with_archives()
    assert found, "no snapshot with archives available"
    snap, arch = next(((s, a) for s, a in found if any(i["n"] > 5 for i in a.values())), found[0])
    name = max(arch, key=lambda k: arch[k]["n"])
    with tempfile.TemporaryDirectory() as tmp:
        res = extract(snap / "data" / name, tmp, limit=3, budget_s=10)
        assert res["ok"], res
        assert res["n_extracted"] <= 3, res
        assert res["truncated"] is (arch[name]["n"] > 3)
        assert res["seconds"] < 10, res
        for p in res["paths"]:
            assert Path(p).exists() and Path(p).stat().st_size > 0
        assert str(res["paths"][0]).startswith(tmp)


def test_summarize_surfaces_archives_and_hint():
    """The one-screen overview must name the archive members and tell the agent what to do next."""
    found = snapshot_dirs_with_archives()
    assert found, "no snapshot with archives available"
    for snap, arch in found[:2]:
        txt = summarize(snap / "data")
        for name in arch:
            assert name in txt, f"{snap.name}: archive {name} missing from summarize()"
        assert "members=" in txt


def test_wrong_root_data_dir_is_flagged_and_the_real_one_located():
    """Batch #13: an agent worked in /home/coder/btls (a stale image dump with its own data/)
    and finished with "missing submission.csv" = score 0. summarize() must scream about it."""
    real = [s for s in snapshots() if looks_like_task_data(s / "data")]
    assert len(real) >= 2, "need >=2 real snapshots with a task data dir"
    for s in real[:4]:
        assert find_task_data(s / "data") == (s / "data").absolute(), s.name

    bogus = TMP / "stale_root"
    (bogus / "data").mkdir(parents=True, exist_ok=True)
    (bogus / "data" / "0001.jpg").write_bytes(b"\xff\xd8\xff")   # leftovers, no template/description
    assert not looks_like_task_data(bogus / "data")
    txt = summarize(bogus / "data")
    assert "WRONG DATA DIR" in txt and "NOT the task root" in txt, txt

    # a wrong cwd *inside* a real task root still resolves to that root's data/
    task = TMP / "taskroot"
    (task / "work").mkdir(parents=True, exist_ok=True)
    (task / "data").symlink_to(real[0] / "data") if not (task / "data").exists() else None
    assert find_task_data(task / "work") == (task / "data").absolute()


def test_huge_flat_data_dir_is_summarized_fast():
    """Batch #14 regression: a stale flat dir of ~35k images made summarize() hang forever
    (rc=124 on the run-FIRST command -> a whole turn + one score-0 run). Must stay O(n_files)."""
    import shutil
    import time

    snaps = [s for s in snapshots() if (s / "data").is_dir()]
    assert len(snaps) >= 2, "need >=2 real snapshots"
    with tempfile.TemporaryDirectory() as tmp:
        for s in snaps[:2]:
            d = Path(tmp) / s.name / "data"
            d.mkdir(parents=True)
            sp = find_sample(s / "data")
            shutil.copy(sp, d / sp.name)          # real template from the snapshot
            (d / "description.md").write_text("real task description\n")
            for i in range(4000):                 # the stale-image-dump shape
                (d / f"{i:05d}.jpg").write_bytes(b"\xff\xd8\xff")
            t0 = time.time()
            txt = summarize(d)
            el = time.time() - t0
            assert el < 10.0, f"{s.name}: summarize() took {el:.1f}s on a flat 4k-file dir"
            assert sp.name in txt and "[contract]" in txt, txt[:300]
            assert "more files" in txt, "big dirs must be capped, not listed line by line"

if __name__ == "__main__":
    raise SystemExit(_run())
