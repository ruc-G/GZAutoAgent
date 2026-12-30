"""Replay tests for tools.envprobe against the live env + real snapshots."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _snaps  # noqa: E402
from tools import envprobe as ep  # noqa: E402


def test_probe_and_report_on_real_snapshot():
    t0 = time.time()
    snap = _snaps.small_snapshots()[0]
    p = ep.probe(snap / "data")
    assert p["python"] and p["cpus"]
    assert "torch" in p and "transformers_notes" in p
    assert isinstance(p["cached_hf_models"], list)
    data = p["data"]
    assert data["splits"]["train"]["rows"] > 20, snap
    assert data["splits"]["train"]["cols"], snap
    det = data["detected"]
    assert det["label"], (snap, det)
    txt = ep.report(snap / "data")
    assert "rows" in txt and "detected:" in txt and "cached HF models:" in txt
    assert time.time() - t0 < 20


def test_check_dataset_is_metadata_only_for_every_small_snapshot():
    t0 = time.time()
    for snap in _snaps.small_snapshots():
        cd = ep.check_dataset(snap / "data")
        assert cd["splits"]["train"]["cols"], cd
        assert cd["splits"]["train"]["rows"] > 20
        assert isinstance(cd["splits"]["train"]["list_cols"], list)
        assert "detected" in cd
    assert time.time() - t0 < 15, "check_dataset must not load full splits"


def test_safe_env_and_cached_models_are_concrete():
    applied = ep.safe_env()
    assert applied["HF_HUB_OFFLINE"] in ("0", "1")
    models = ep.cached_hf_models()
    assert isinstance(models, list) and all(isinstance(m, str) for m in models)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("OK test_envprobe")
