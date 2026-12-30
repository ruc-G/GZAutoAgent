"""Replay tests for tools.llmvote on real snapshot text with a stub model call.

The stub keeps the test free of LLM cost/latency while exercising the real
parallelism, voting, resume and refinement logic on real task inputs.
"""
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _snaps  # noqa: E402
from tools import dataset_io as dio, llmvote as lv  # noqa: E402

N_ITEMS = 6  # bounded: 2 snapshots x 6 items x k=2 keeps this well under 15s


def _items(snap, n=N_ITEMS):
    task = _snaps.bounded_task(snap, limit=n * 4)
    cols = dio.detect_columns(task["train"], task["test"])
    rows = [t for t in dio.as_text(task["test"], cols["text_cols"]) if t.strip()]
    if len(rows) < n:  # no text column (time-series/graph tasks): use any stringified rows
        rows = [f"row {i} " + " ".join(map(str, r)) for i, r in
                enumerate(task["test"].astype(str).head(n).itertuples(index=False))
                for r in [r[1:]]]
    return rows[:n]


def _has_text(snap):
    task = _snaps.bounded_task(snap, limit=20)
    cols = dio.detect_columns(task["train"], task["test"])
    return bool(cols["text_cols"]) and any(
        t.strip() for t in dio.as_text(task["test"], cols["text_cols"]))


def _snaps_with_items(k=2):
    cands = _snaps.small_snapshots(k=6)
    texty = [s for s in cands if _has_text(s)]
    out = [(s, _items(s)) for s in (texty + [c for c in cands if c not in texty])]
    out = [(s, it) for s, it in out if it][:k]
    assert len(out) >= 2, "need 2 snapshots with usable items"
    return out


def test_vote_predict_and_resume_on_snapshots():
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp())
    for snap, items in _snaps_with_items():
        calls = {"n": 0}

        def call(item, temperature, calls=calls):
            calls["n"] += 1
            toks = item.split()
            return toks[0].lower() if (temperature > 0 and len(toks) % 3) else toks[-1].lower()

        out = tmp / f"{snap.name}.json"
        recs = lv.vote_predict(items, call, k=2, workers=3, out_path=str(out))
        assert len(recs) == len(items)
        assert all(r["ans"] is not None for r in recs), snap
        assert all(r["votes"] >= 1 and r["n"] >= 1 for r in recs)
        assert json.loads(out.read_text())[0]["ans"] == recs[0]["ans"]

        before = calls["n"]
        again = lv.vote_predict(items, call, k=2, workers=3, out_path=str(out))
        assert calls["n"] == before, "resume must not re-call completed items"
        assert [r["ans"] for r in again] == [r["ans"] for r in recs]
    assert time.time() - t0 < 12


def test_evaluate_and_flat_answers_on_real_labels():
    snap, _ = _snaps_with_items()[0]
    task = _snaps.bounded_task(snap, limit=8)
    cols = dio.detect_columns(task["train"], task["test"])
    gold = [str(v) for v in task["train"][cols["label"]].tolist()[:8]]
    recs = [{"i": i, "ans": g, "votes": 3, "n": 3, "samples": [g]} for i, g in enumerate(gold)]
    recs[0]["ans"] = "__wrong__"
    rep = lv.evaluate(recs, gold)
    assert rep["n"] == 8 and rep["unresolved"] == 0
    assert rep["acc"] == round(7 / 8, 4) and rep["misses"][0][0] == 0
    recs[1]["ans"] = None
    flat = lv.flat_answers(recs, fallback="FALLBACK")
    assert flat[1] == "FALLBACK"


def test_refine_only_touches_weak_items():
    _, items = _snaps_with_items()[0]
    out = Path(tempfile.mkdtemp()) / "r.json"
    recs = lv.vote_predict(items, lambda it, t: it.split()[0].lower(), k=2,
                           workers=2, out_path=str(out))
    recs[0]["ans"] = None            # unresolved -> must be re-sampled
    recs[1]["votes"] = 1             # weak agreement -> must be re-sampled
    touched = {"ids": []}

    def call(item, temperature):
        touched["ids"].append(item[:10])
        return item.split()[0].lower()

    recs = lv.refine(recs, call, items, workers=2, out_path=str(out))
    assert recs[0]["ans"] is not None
    assert recs[1]["votes"] >= 2
    assert len(touched["ids"]) == 2, touched["ids"]


def test_llm_call_fn_is_built_from_sdk():
    fn = lv.llm_call_fn(lambda x: f"solve: {x}", lambda out: out, system="s")
    assert callable(fn)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK test_llmvote")
