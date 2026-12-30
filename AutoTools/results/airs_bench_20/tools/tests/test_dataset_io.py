"""Replay tests for tools.dataset_io against real historical task snapshots."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _snaps  # noqa: E402
from tools import dataset_io as dio  # noqa: E402


def test_describe_is_cheap_and_detects_roles():
    t0 = time.time()
    for snap in _snaps.small_snapshots():
        info = dio.describe(snap / "data")
        assert "train" in info["splits"], snap
        tr = info["splits"]["train"]
        assert tr["rows"] > 20 and tr["cols"], (snap, tr)
        det = info["detected"]
        assert det["label"] in tr["cols"], (snap, det)
        if det["text_cols"]:
            tests = _snaps.bounded_task(snap, limit=50)
            texts = dio.as_text(tests["train"], det["text_cols"])
            assert len(texts) == len(tests["train"]) and all(texts[:20])
        assert "rows" in dio.brief(snap / "data")
    assert time.time() - t0 < 15, "bounded metadata path must stay fast"


def test_bounded_load_matches_full_load_and_is_cwd_robust():
    cwd = os.getcwd()
    try:
        for snap in _snaps.small_snapshots():
            os.chdir(snap)  # agent scripts often `cd` away from the task root
            assert dio.find_data_dir().resolve() == (snap / "data").resolve()
            if (snap / "work").is_dir():
                os.chdir(snap / "work")
                assert dio.find_data_dir().resolve() == (snap / "data").resolve()
            os.chdir(cwd)
            task = dio.load_task(snap / "data")
            head = dio.peek("train", snap / "data", n=25)
            assert len(head) == min(25, len(task["train"]))
            assert list(head.columns) == list(task["train"].columns)
            assert dio.split_rows("train", snap / "data") == len(task["train"])
            assert len(dio.subset(10)(task["train"])) <= 10
    finally:
        os.chdir(cwd)


def test_list_columns_and_float_matrix_on_real_array_snapshot():
    snap = _snaps.list_array_snapshot()
    if snap is None:
        print("  (no list-column snapshot available in this batch; skipping)")
        return
    train = dio.peek("train", snap / "data", n=8)
    test = dio.peek("test", snap / "data", n=8)
    det = dio.detect_columns(train, test)
    assert det["list_cols"], (snap, det)  # never crashes on ndarray cells
    assert det["label"] is not None and det["label_is_list"] in (True, False)
    assert det["n_classes"] is None or isinstance(det["n_classes"], int)
    mat, kept, skipped = dio.to_float_matrix(train, [c for c in train.columns])
    assert mat.ndim == 2 and mat.shape[0] == len(train)
    assert kept and mat.shape[1] >= len(kept)
    assert set(kept) | set(skipped) == set(train.columns)


def test_missing_split_error_lists_available_splits():
    snap = _snaps.small_snapshots()[0]
    have = sorted(dio.available_splits(snap / "data"))
    missing = [s for s in ("validation", "test", "train") if s not in have]
    if not missing:
        return
    try:
        dio.load_split(missing[0], snap / "data")
    except FileNotFoundError as e:
        assert "available splits" in str(e) and have[0] in str(e), str(e)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_export_formats_round_trip():
    snap = _snaps.small_snapshots()[0]
    task = _snaps.bounded_task(snap, limit=30)
    import tempfile

    d = Path(tempfile.mkdtemp())
    (d / "train.csv").write_text(task["train"].head(20).to_csv(index=False))
    (d / "test.jsonl").write_text(task["test"].head(5).to_json(orient="records", lines=True))
    got = dio.load_task(d)
    assert len(got["train"]) == 20 and len(got["test"]) == 5
    assert len(dio.load_split("train", d, limit=3)) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK test_dataset_io")
