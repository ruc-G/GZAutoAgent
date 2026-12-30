"""Replay tests for tools/envprobe.py against real historical task snapshots.

Run:  PYTHONPATH=. python tools/tests/test_envprobe.py
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.envprobe import probe, python_bin, report, search, workspace_root

TMP = Path(tempfile.mkdtemp(prefix="envtest_"))


def snapshots():
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if (d / "data").exists():
            out.append(d)
    return out


def _require():
    snaps = snapshots()
    assert len(snaps) >= 2, f"need >=2 usable snapshots, found {[s.name for s in snaps]}"
    return snaps


def test_probe_resolves_each_real_snapshot_root():
    for s in _require():
        i = probe(s)
        assert i["root"] == str(s.resolve()), f"{s.name}: root={i['root']}"
        assert i["data_exists"] and i["data_real"], f"{s.name}: data dir not resolved"
        assert Path(i["data_real"]).is_dir(), f"{s.name}: data_real missing"
        assert i["tools_pkg"] and Path(i["tools_pkg"], "__init__.py").exists(), f"{s.name}: tools pkg {i['tools_pkg']}"
        assert i["python_ok"], f"{s.name}: interpreter missing ({i['python']})"
        assert isinstance(i["caches"], dict)


def test_workspace_root_walks_up_to_data_dir():
    for s in _require():
        sub = Path(s) / "submission"          # nested dir: must resolve back to the task root
        assert workspace_root(sub) == Path(s).resolve(), f"{s.name}: walk-up failed"
        nested = TMP / s.name / "work" / "deep"
        nested.mkdir(parents=True, exist_ok=True)
        (TMP / s.name / "data").mkdir(exist_ok=True)
        assert workspace_root(nested) == (TMP / s.name).resolve()


def test_report_names_data_python_and_tools():
    for s in _require():
        txt = report(s)
        assert "[env] root=" in txt and "[env] data=" in txt, f"{s.name}: report incomplete\n{txt}"
        assert "python=" in txt and "tools_pkg=" in txt, f"{s.name}: report missing python/tools\n{txt}"
        assert "NO sample" not in txt and "[contract]" not in txt  # envprobe never parses tables
        assert "WARNING: no data/" not in txt, f"{s.name}: false missing-data warning"


def test_report_warns_when_data_dir_absent():
    empty = TMP / "no_data_here"
    empty.mkdir(exist_ok=True)
    txt = report(empty)
    assert "WARNING: no data/" in txt, txt


def test_search_finds_real_scripts_quickly():
    t0 = time.time()
    hits = 0
    for s in _require():
        found = search("*.py", roots=[s], max_depth=3)
        assert all(str(s) in f for f in found), f"{s.name}: hit outside root {found[:3]}"
        assert len(found) <= 60, f"{s.name}: limit not enforced"
        if any(f.endswith("pipeline.py") for f in found):
            hits += 1
    assert hits >= 2, f"expected pipeline.py in >=2 snapshots, got {hits}"
    assert time.time() - t0 < 8.0, "bounded search too slow"


def test_search_substring_and_missing_root():
    for s in _require()[:2]:
        assert any("pipeline" in f for f in search("pipeline", roots=[s], max_depth=2)), s.name
    assert search("*.py", roots=[TMP / "does_not_exist"]) == []


def test_search_does_not_follow_symlink_loops():
    loop = TMP / "loop"
    (loop / "a").mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(loop, loop / "a" / "self")
    except OSError:
        return
    t0 = time.time()
    res = search("*.py", roots=[loop], max_depth=6, time_budget=3.0)
    assert time.time() - t0 < 6.0 and isinstance(res, list)


def test_python_bin_prefers_ml_venv_when_present():
    p = python_bin()
    assert Path(p).exists(), p
    venv = "/home/coder/btls/.venv-mle/bin/python"
    if Path(venv).exists() and not os.environ.get("BTLS_PY"):
        assert p == venv, p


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
    print(f"[test_envprobe] {len(fns) - fails}/{len(fns)} passed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_run())
