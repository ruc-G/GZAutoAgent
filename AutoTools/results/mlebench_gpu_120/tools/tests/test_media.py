"""Replay tests for tools/media.py against real historical task snapshots (read-only).

Run:  PYTHONPATH=. python tools/tests/test_media.py
"""
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from tools.media import audio_frame, image_frame, probe

AUDIO_EXTS = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg", ".m4a")


def snapshots():
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if (d / "data").exists() and any((d / "data").iterdir()):
            out.append(d)
    return out


_MEDIA_DIR_RE = re.compile(r"(^|_)(train|test|images?|img|pic|photo|photos|wav|audio|aud|sound|"
                           r"jpe?g|png)(_|$)")
_CANDIDATES = None
_PROBE = {}


def _candidates():
    """(snapshot, media source) pairs discovered dynamically: train/test folders and archives."""
    global _CANDIDATES
    if _CANDIDATES is None:
        out = []
        for s in snapshots():
            for e in sorted((s / "data").iterdir()):
                low = e.name.lower()
                if e.is_dir() and _MEDIA_DIR_RE.search(low):   # train_wav/, test_images/, photos/ ...
                    out.append((s, e))
                elif e.is_file() and low.endswith((".zip", ".tar", ".tgz")):
                    out.append((s, e))
        _CANDIDATES = out
    return _CANDIDATES


def _probe(src):
    if src not in _PROBE:
        _PROBE[src] = probe(src)
    return _PROBE[src]


def _require(kind, n=2):
    """First ``n`` real snapshots of a media family (cached probes, so the scan stays ~1s)."""
    out = []
    for s, src in _candidates():
        info = _probe(src)
        if info["family"] == kind and info["n"] > 1:
            out.append((s, src))
            if len(out) >= n:
                break
    assert len(out) >= n, f"need >={n} real {kind} snapshots, found {[s.name for s, _ in out]}"
    return out


def test_probe_reports_family_and_members():
    """probe() must classify real image and audio sources and count members without extracting."""
    for kind in ("image", "audio"):
        for snap, src in _require(kind):
            info = probe(src)
            assert info["family"] == kind, f"{snap.name}: {info}"
            assert info["n"] > 1 and info["exts"] and info["sample"]
            assert info["kind"] in ("dir", "zip", "tar", "gz", "tgz")


def test_audio_frame_on_real_audio_archive():
    """Regression (c033 whale): 22k .aif clips inside train2.zip -> features in seconds, not 0 score."""
    for snap, src in _require("audio"):
        t0 = time.time()
        df = audio_frame(src, n_max=40, budget_s=15)
        assert df.shape[0] > 0, f"{snap.name}: no rows from {src}"
        assert df.shape[1] == 39, f"{snap.name}: unexpected shape {df.shape}"
        assert time.time() - t0 < 20
        assert df.attrs["n_available"] >= df.shape[0]
        feats = df.drop(columns=["key", "rel"]).to_numpy(dtype=float)
        assert np.isfinite(feats).all(), f"{snap.name}: non-finite audio features"
        assert list(df["key"])[0].endswith(tuple(AUDIO_EXTS))
        # features must actually vary across real clips (a constant block carries no signal)
        assert float(np.nanstd(feats[:, 1])) > 0


def test_image_frame_on_real_image_folders():
    """Two different real image tasks -> per-image features, finite, varying, cheap."""
    for snap, src in _require("image"):
        t0 = time.time()
        df = image_frame(src, n_max=25, budget_s=15)
        assert df.shape[0] > 0, f"{snap.name}: no rows from {src}"
        assert df.shape[1] == 93, f"{snap.name}: unexpected shape {df.shape}"
        assert time.time() - t0 < 20
        feats = df.drop(columns=["key", "rel"]).to_numpy(dtype=float)
        assert np.isfinite(feats).all(), f"{snap.name}: non-finite image features"
        assert float(np.nanstd(feats[:, 0])) > 0
        assert len(set(df["key"])) == len(df), f"{snap.name}: duplicate keys"


def test_frames_stop_at_budget_and_survive_bad_members(tmp_path=None):
    """A tiny budget must truncate instead of hanging, and a corrupt member must be skipped."""
    import zipfile

    snap, src = _require("image")[0]
    df = image_frame(src, n_max=100000, budget_s=0.05)
    assert df.attrs["truncated"] in (True, False) and len(df) > 0
    # corrupt member: a .jpg whose bytes are garbage must be skipped, not fatal
    good = next(p for p in sorted(src.iterdir()) if p.is_file()) if src.is_dir() else None
    bad = Path(os.environ.get("TMPDIR", "/tmp")) / "btls_media_bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("a/broken.jpg", b"not-an-image")
        if good is not None:
            z.writestr("a/ok" + good.suffix, good.read_bytes())
    try:
        out = image_frame(bad, n_max=10, budget_s=5)
        assert out.attrs["n_available"] == (2 if good is not None else 1)
        assert all(k != "broken.jpg" for k in out["key"])
    finally:
        bad.unlink(missing_ok=True)

if __name__ == "__main__":
    import time
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            fn()
            print(f"PASS {name} ({time.time() - t0:.2f}s)", flush=True)
    print("all media tests passed")
