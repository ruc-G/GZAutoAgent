"""Replay tests for tools/runner.py against real historical task snapshots.

Run:  PYTHONPATH=. python tools/tests/test_runner.py
Snapshots stay read-only: every log/script written by the tests lives under a temp dir.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.runner import check, main, procs, run, stop, wait_for

TMP = Path(tempfile.mkdtemp(prefix="runnertest_"))
ROOT = Path(__file__).resolve().parents[2]


def snapshots():
    root = Path(os.environ.get("BTLS_SNAPSHOTS_DIR", ""))
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if (d / "data").exists() and any(d.glob("*.py")):
            out.append(d)
    return out


def _require():
    snaps = snapshots()
    assert len(snaps) >= 2, f"need >=2 snapshots with data/ + scripts, found {[s.name for s in snaps]}"
    return snaps


def test_real_snapshot_scripts_parse_clean():
    """check() must agree with compile() on every real script — including the ones agents left
    broken in a snapshot (c028 shipped a duplicate-kwarg train_one.py that cost turns)."""
    n_ok = 0
    for s in _require():
        for p in sorted(s.glob("*.py"))[:6]:
            faults = check(p)
            try:
                compile(p.read_text(errors="replace"), str(p), "exec")
                broken = False
            except SyntaxError:
                broken = True
            if broken:
                assert faults, f"{p}: real syntax error not reported by check()"
            else:
                assert faults == [], f"{p}: false-positive syntax faults {faults}"
                n_ok += 1
    assert n_ok >= 2, n_ok
    assert check(TMP / "missing.py"), "missing file must be reported"


def test_broken_copy_of_real_script_is_caught_without_running():
    src = sorted(_require()[0].glob("pipeline.py"))[0]
    bad = TMP / "broken_pipeline.py"
    text = src.read_text(errors="replace")
    bad.write_text(text + "\ndef oops(:\n    pass\n")
    faults = check(bad)
    assert faults and faults[0].startswith("line "), faults

    marker = TMP / "should_not_exist.txt"
    bad.write_text(text + f"\nopen({str(marker)!r}, 'w').write('x')\n\ndef oops(:\n    pass\n")
    t0 = time.time()
    res = run(bad, timeout=30, log=TMP / "broken.log", verbose=False)
    assert res.skipped and not res.ok and res.returncode != 0, res
    assert not marker.exists(), "syntax-broken script must not execute"
    assert time.time() - t0 < 5.0, "syntax check should short-circuit fast"
    assert "SYNTAX" in res.text()


def test_run_marker_script_against_real_snapshot_data():
    """A real snapshot's data dir is read by a subprocess launched through run()."""
    for s in _require()[:2]:
        script = TMP / f"probe_{s.name}.py"
        log = TMP / f"probe_{s.name}.log"
        script.write_text(
            "from tools.dataio import load_tables\n"
            f"d = load_tables({str(s / 'data')!r}, nrows=5)\n"
            "print('MARKER', sorted(k for k, v in d['paths'].items()), 'rows', len(d['sample']))\n"
        )
        res = run(script, timeout=60, log=log, cwd=ROOT, verbose=False)
        assert res.ok and res.returncode == 0, res.text()
        assert "MARKER" in res.tail, res.tail
        assert "rows" in res.tail
        assert res.log == str(log) and log.exists() and "[runner]" in log.read_text()
        assert res.seconds < 55


def test_timeout_kills_process_group_and_keeps_log_tail():
    script = TMP / "sleeper.py"
    script.write_text("import time\nprint('starting long job', flush=True)\n"
                      "time.sleep(60)\nprint('never printed')\n")
    log = TMP / "sleeper.log"
    t0 = time.time()
    res = run(script, timeout=2, log=log, verbose=False)
    elapsed = time.time() - t0
    assert res.timed_out and not res.ok, res.text()
    assert elapsed < 20, f"timeout handling took {elapsed:.1f}s"
    assert "starting long job" in res.tail, res.tail
    assert "never printed" not in res.tail
    assert "TIMEOUT" in res.text()


def test_cli_check_exit_codes():
    from tools.runner import main

    good = TMP / "ok_script.py"
    good.write_text("print('hi')\n")
    assert main(["check", str(good)]) == 0
    bad = TMP / "bad_script.py"
    bad.write_text("def f(:\n")
    assert main(["check", str(bad)]) == 1


# ------------------------------------------------------- process control (procs/stop/wait_for)
def _spawn(script: Path, seconds: float = 60.0, log: Path | None = None, line: str = "child up"):
    script.write_text(f"import time\nprint({line!r}, flush=True)\ntime.sleep({seconds})\n")
    out = open(log, "wb") if log else subprocess.DEVNULL
    return subprocess.Popen([sys.executable, "-u", str(script)], stdout=out,
                            stderr=subprocess.STDOUT, start_new_session=True)


def test_procs_and_stop_kill_a_real_child_but_never_ourselves():
    """`pkill -f` used to kill the agent's own shell (rc=-15); stop() must not."""
    marker = f"faketrain_{os.getpid()}.py"
    proc = _spawn(TMP / marker, 60)
    try:
        time.sleep(0.3)
        assert any(p.pid == proc.pid for p in procs(marker)), "live child not listed by procs()"
        res = stop(marker, grace=2.0, verbose=False)
        assert proc.pid in res.stopped, res.text()
        assert proc.wait(timeout=10) is not None
        assert not any(p.pid == proc.pid for p in procs(marker))
        # self-protection: asking to kill ourselves is skipped, not fatal
        me = stop(pids=[os.getpid()], verbose=False)
        assert not me.stopped and me.skipped and me.ok, me.text()
        # broad pattern is refused outright (never wipe unrelated/system processes)
        broad = stop("python", verbose=False)
        assert broad.refused and not broad.stopped, broad.text()
        assert stop("no_such_script_zz.py", verbose=False).ok
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait()


def test_wait_for_real_snapshot_artifacts_and_logs():
    """Artifacts of real historical snapshots resolve without sleep/grep loops."""
    snaps = _require()
    n = 0
    for s in snaps[:4]:
        files = sorted(list(s.glob("*.npy")) + list(s.glob("*.log")))[:3]
        if not files:
            continue
        for f in files:
            r = wait_for([f], timeout=2.0, verbose=False)
            assert r.done and not r.missing, r.text()
            n += 1
        logs = sorted(s.glob("*.log"))
        if logs:
            r = wait_for(log=logs[0], pattern=".", timeout=2.0, verbose=False)
            assert r.done and r.matches, r.text()
    assert n >= 2, f"expected real snapshot artifacts across >=2 snapshots, saw {n}"


def test_wait_for_log_line_then_process_exit():
    marker = f"waitshort_{os.getpid()}.py"
    log = TMP / "waitshort.log"
    proc = _spawn(TMP / marker, 0.4, log=log, line="epoch 1 DONE")
    t0 = time.time()
    res = wait_for(log=log, pattern=r"epoch\s+\d+", proc_pattern=marker,
                   timeout=20, poll=0.2, verbose=False)
    assert res.done and res.matches, res.text()
    assert "epoch 1 DONE" in res.tail, res.tail
    assert time.time() - t0 < 10, "log wait should return as soon as the line appears"
    res2 = wait_for(proc_pattern=marker, timeout=15, poll=0.2, verbose=False)
    assert res2.done and "process exited" in res2.reason, res2.text()
    proc.wait(timeout=10)
    miss = wait_for([TMP / "never_zz.npy"], timeout=0.5, verbose=False)
    assert not miss.done and miss.missing and "never_zz.npy" in miss.text()


def test_cli_procs_wait_stop_exit_codes():
    snap = _require()[0]
    real = sorted(list(snap.glob("*.npy")) + list(snap.glob("*.log")) + [snap / "data"])[0]
    assert main(["procs", "pipeline.py"]) == 0
    assert main(["wait", "--paths", str(real), "--timeout", "5"]) == 0
    assert main(["wait", "--paths", str(TMP / "absent_zz.npy"), "--timeout", "1"]) == 1
    assert main(["stop", "python"]) == 1, "broad stop pattern must be refused"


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
    print(f"[test_runner] {len(fns) - fails}/{len(fns)} passed")
    return 1 if fails else 0


def test_long_run_hands_the_turn_back_instead_of_dying():
    """Regression: 4/4 tasks in batch #13 had a foreground command killed by the harness
    (rc=-15). run()/wait_for() must return before the shell budget and leave the child alive."""
    from tools.runner import fg_budget
    script = TMP / "slow_job.py"
    marker = f"handback_{os.getpid()}"
    script.write_text(
        "import time, pathlib\n"
        "for i in range(120):\n"
        f"    pathlib.Path({str(TMP / 'hb.txt')!r}).write_text(str(i))\n"
        "    print('tick', i, flush=True); time.sleep(0.5)\n")
    log = TMP / "slow_job.log"
    t0 = time.time()
    res = run(script, timeout=300, log=log, detach_after=1.5, verbose=False)
    assert res.running and not res.timed_out, res.text()
    assert time.time() - t0 < 20, "run() blocked past its foreground budget"
    assert "STILL RUNNING" in res.text() and res.log == str(log)
    # the detached child is still alive and writing
    alive = wait_for([TMP / "hb.txt"], log=log, pattern=r"tick [2-9]", timeout=15, poll=0.3, verbose=False)
    assert alive.done, alive.text()
    st = stop(str(script.name), verbose=False)
    assert st.ok, st.text()
    assert not procs(str(script.name)), "detached child survived stop()"


if __name__ == "__main__":
    raise SystemExit(_run())
