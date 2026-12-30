"""Replay tests for tools.textclf against real historical task snapshots."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _snaps  # noqa: E402
from tools import dataset_io as dio, textclf as tc  # noqa: E402

LIMIT = 1200  # bounded real rows: keeps the replay test in the seconds range


def test_cv_baseline_reports_reasonably():
    t0 = time.time()
    seen_applicable = 0
    for snap in _snaps.small_snapshots():
        train, X, y = _snaps.texts_and_labels(snap, limit=LIMIT)
        rep = tc.cv_baseline(X, y, n_splits=3, configs=["word-lr"])
        txt = tc.format_report(rep)
        assert "textclf" in txt
        if not rep["applicable"]:
            assert "NOT APPLICABLE" in txt and rep["reason"], snap
            continue
        seen_applicable += 1
        assert rep["majority_acc"] is not None
        assert rep["direction"] in ("raw", "flipped", "none")
        best = rep["results"][0]
        assert 0.0 <= best["acc"] <= 1.0
        assert best["auc"] is None or 0.0 <= best["auc"] <= 1.0
        assert isinstance(best["fold_aucs"], list)
        assert best["fold_direction"] in ("raw", "flipped", "unstable", "n/a")
        if rep["direction"] == "flipped":
            assert any("ANTI-CORRELATED" in f for f in rep["flags"]), snap
    assert seen_applicable >= 1, "no snapshot produced a usable baseline report"
    assert time.time() - t0 < 20


def test_fit_predict_shapes():
    tested = 0
    for snap in _snaps.small_snapshots():
        task = _snaps.bounded_task(snap, limit=LIMIT)
        cols = dio.detect_columns(task["train"], task["test"])
        y = task["train"][cols["label"]].tolist()
        if not cols["text_cols"] or not (2 <= len(set(y)) <= 20) or len(y) < 30:
            continue  # non-text / open-ended target: baseline not applicable here
        Xtr = dio.as_text(task["train"], cols["text_cols"])
        Xte = dio.as_text(task["test"], cols["text_cols"])
        pred = tc.fit_predict(Xtr, y, Xte, config="word-lr")
        assert len(pred) == len(Xte) and set(pred.tolist()) <= set(y)
        flipped = tc.fit_predict(Xtr, y, Xte, config="word-lr", direction="flipped")
        assert len(flipped) == len(Xte) and set(flipped.tolist()) <= set(y)
        if len(set(y)) == 2:
            assert (pred != flipped).all(), "flip must invert every binary prediction"
        tested += 1
    assert tested >= 1, "no snapshot had a text classification target"


def test_degenerate_inputs_are_reported_not_crashed():
    rep = tc.cv_baseline(["a", "b", "c"], ["x", "y", "z"])
    assert rep["applicable"] is False and "NOT APPLICABLE" in tc.format_report(rep)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK test_textclf")
