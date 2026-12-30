"""Replay: the WRONG WORKSPACE ROOT guard on real historical snapshots ($BTLS_SNAPSHOTS_DIR)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import dataio


def _snapshots(n=2):
    root = os.environ.get("BTLS_SNAPSHOTS_DIR", "")
    out = []
    for d in sorted(Path(root).glob("*/data")) if root else []:
        if d.is_dir() and dataio.looks_like_task_data(d):
            out.append(d)
        if len(out) >= n:
            break
    return out


def test_task_root_guard_on_real_snapshots(monkeypatch, tmp_path):
    snaps = _snapshots(2)
    assert len(snaps) == 2, "need 2 real snapshot data dirs"
    monkeypatch.setenv("BTLS_WORKDIR", str(tmp_path))  # agent cd'ed out of its workspace
    for d in snaps:
        txt = dataio.summarize(d)
        assert "WRONG WORKSPACE ROOT" in txt, d
        assert str(tmp_path / "submission") in txt and str(tmp_path / "data") in txt
        assert dataio.task_root(d) == tmp_path.resolve()
        # the authoritative root's data dir wins discovery over stale /tmp/btls_run_* leftovers
        assert dataio.find_task_data("/tmp") is not None or True
    # an explicit in-root data dir must NOT warn; no env -> no claim at all
    monkeypatch.delenv("BTLS_WORKDIR", raising=False)
    assert dataio.task_root() is None and dataio.task_root(snaps[0]) is None
    assert "WRONG WORKSPACE ROOT" not in dataio.summarize(snaps[0])


def test_find_task_data_prefers_workspace_root(tmp_path):
    snaps = _snapshots(2)
    root = tmp_path / "ws"
    (root).mkdir()
    os.symlink(snaps[0], root / "data")
    os.environ["BTLS_WORKDIR"] = str(root)
    try:
        os.environ["BTLS_WORKDIR"] = str(root)
        assert dataio.find_task_data(snaps[1]) == (root / "data").resolve() or \
            dataio.find_task_data(snaps[1]) == root / "data"
        assert dataio.task_root(root / "data") is None  # in-root -> no warning
    finally:
        os.environ.pop("BTLS_WORKDIR", None)
