"""Replay tests for tools.submit: header guessing + submission validation."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _snaps  # noqa: E402
from tools import dataset_io as dio, submit as sb  # noqa: E402


def _run_root(snap):
    """Copy a snapshot into a writable temp task root (data symlinked)."""
    root = Path(tempfile.mkdtemp()) / snap.name
    root.mkdir(parents=True)
    os.symlink((snap / "data").resolve(), root / "data")
    if (snap / "submission.csv").exists():
        shutil.copy(snap / "submission.csv", root / "submission.csv")
    return root


def test_write_and_validate_on_real_snapshots():
    for snap in _snaps.small_snapshots():
        root = _run_root(snap)
        task = _snaps.bounded_task(snap, limit=50)
        test_rows = dio.split_rows("test", snap / "data")
        cols = dio.detect_columns(task["train"], task["test"])
        header = sb.guess_header(root / "data", test_df=task["test"])
        assert header == sb.guess_header(root / "data")
        assert sb.submission_path(root / "data") == (root / "submission.csv")
        y = task["train"][cols["label"]].tolist()
        # alternate non-constant predictions drawn from the real label domain
        preds = [str(y[i % len(y)]) for i in range(test_rows)]
        if len(set(preds)) < 2:  # single-class train slice: use two distinct strings
            preds = ["__a__" if i % 2 else "__b__" for i in range(test_rows)]
        rep = sb.write_submission(preds, data_dir=root / "data", header=header,
                                  label_values={str(v) for v in y})
        assert rep["rows"] == test_rows and rep["ok"], (snap, rep["issues"])
        assert rep["header"] == header and Path(rep["path"]).exists()

        # row-count mismatch and constant columns must be caught
        bad = sb.write_submission(preds[:-1], path=root / "short.csv", header=header)
        assert not bad["ok"] and any("row count" in i for i in bad["issues"]), bad["issues"]
        const = sb.write_submission([preds[0]] * test_rows, path=root / "const.csv",
                                    header=header)
        assert not const["ok"] and any("identical" in i for i in const["issues"])
        dom = sb.write_submission(["__nope__"] * test_rows, path=root / "dom.csv",
                                 header=header, label_values=y)
        assert any("label domain" in i for i in dom["issues"])


def test_existing_snapshot_submissions_are_judged_consistently():
    judged = 0
    for snap in _snaps.small_snapshots():
        sub = snap / "submission.csv"
        if not sub.exists() or sub.stat().st_size > 5_000_000:
            continue
        row = sb.validate_submission(sub)
        judged += 1
        assert row["ok"] == (not row["issues"]), row
        if len(row["columns"]) == 1:
            assert row["rows"] == dio.split_rows("test", snap / "data"), snap
            assert row["header"] == sb.guess_header(snap / "data")
        else:  # multi-column submission (e.g. multi-answer tasks) is flagged, not crashed
            assert any("1 column" in i for i in row["issues"]), row["issues"]
        if row["issues"]:
            print(f"  {snap.name}: {row['issues']}")
    assert judged >= 1, "expected at least one real submission.csv to validate"


def test_missing_file_reported():
    rep = sb.validate_submission(Path(tempfile.mkdtemp()) / "nope.csv")
    assert rep["ok"] is False and "missing file" in rep["issues"][0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK test_submit")
