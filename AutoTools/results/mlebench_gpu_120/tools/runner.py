"""Run a task script safely: syntax-check first, then execute with a wall-clock budget.

    from tools.runner import check, run, time_left
    check('pipeline.py')                       # -> [] or ["line 12: invalid syntax"] (no execution)
    r = run('pipeline.py', timeout=600)        # unbuffered, tees to pipeline.log, kills on timeout
    r.ok, r.returncode, r.seconds, r.timed_out, r.running, r.tail, r.log
    # r.running=True -> the script is STILL ALIVE in the background: poll it next turn
    time_left()                                # seconds until BTLS_DEADLINE (None if unknown)
    procs('pipeline.py'); stop('pipeline.py')  # safe `ps`/`pkill -f` (never kills yourself)
    wait_for(['oof.npy'], log='pipeline.log', pattern=r'epoch', proc_pattern='pipeline.py', timeout=60)

Why: blind `python pipeline.py` runs returned `rc=124` with nothing to inspect, syntax errors only
surfaced after minutes of training, and `pkill -f pipeline.py` / long foreground runs killed the
agent's own shell (rc=-15) with the result thrown away.  So neither `run()` nor `wait_for()` blocks
past the shell timeout (~240s) or `BTLS_DEADLINE`: they hand the turn back ("STILL RUNNING", child
alive in its own session) and you poll it next turn.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

from tools.envprobe import python_bin

DEFAULT_TAIL = 25
FG_CAP = 200.0  # default per-command wall clock: stay under the harness' ~240s shell timeout

def time_left() -> Optional[float]:
    """Seconds until the task clock runs out (env ``BTLS_DEADLINE``, epoch s); None if unset."""
    try:
        return float(os.environ["BTLS_DEADLINE"]) - time.time()
    except (KeyError, ValueError, TypeError):
        return None

def fg_budget() -> float:
    """Longest safe foreground block: below the shell timeout (env ``BTLS_CMD_TIMEOUT``, 200s)
    and before the task clock, so no kill ever eats a command's result."""
    try:
        fg = max(20.0, float(os.environ.get("BTLS_CMD_TIMEOUT") or FG_CAP)) - 25.0
    except ValueError:
        fg = FG_CAP - 25.0
    left = time_left()
    return min(fg, max(5.0, left - 15.0)) if left is not None else fg

def _emit(text: str, verbose: bool) -> None:
    if verbose:
        print(text, flush=True)

@dataclass
class Result:
    ok: bool
    returncode: int
    seconds: float
    timed_out: bool = False
    running: bool = False
    tail: str = ""
    log: Optional[str] = None
    skipped: bool = False
    faults: list[str] = field(default_factory=list)

    def text(self) -> str:
        if self.skipped:
            head = f"[runner] NOT RUN ({self.seconds:.1f}s) — fix the syntax errors first"
        elif self.running:
            head = (f"[runner] STILL RUNNING after {self.seconds:.1f}s (NOT killed, turn handed back) — "
                    f"log: {self.log}\n  next turn: wait_for(paths=[...], log={self.log!r}, "
                    f"proc_pattern='<script>.py', timeout=150) or stop('<script>.py')")
        elif self.timed_out:
            head = f"[runner] TIMEOUT after {self.seconds:.1f}s (rc={self.returncode}) — killed; log: {self.log}"
        else:
            head = f"[runner] rc={self.returncode} ok={self.ok} in {self.seconds:.1f}s — log: {self.log}"
        parts = [head] + [f"  SYNTAX: {f}" for f in self.faults]
        return "\n".join(parts + (["--- last output ---", self.tail] if self.tail else []))

    def print(self) -> None:
        print(self.text(), flush=True)

def check(path: str | Path) -> list[str]:
    """Compile-check a Python file without executing it; ``[]`` means it parses."""
    p = Path(path)
    if not p.exists():
        return [f"{p}: file does not exist"]
    try:
        compile(p.read_text(errors="replace"), str(p), "exec")
    except SyntaxError as exc:
        return [f"line {exc.lineno}: {exc.msg}" + (f" (near {exc.text.strip()!r})" if exc.text else "")]
    except OSError as exc:
        return [f"{p}: unreadable ({exc})"]
    return []

def run(script: str | Path, timeout: float = 900, args: Sequence[str] = (), log: Optional[str | Path] = None,
        python: Optional[str] = None, cwd: Optional[str | Path] = None, tail_lines: int = DEFAULT_TAIL,
        check_first: bool = True, env: Optional[dict] = None, detach_after: Optional[float] = None,
        verbose: bool = True) -> Result:
    """Run ``script`` with the ML interpreter, streaming output to a log file.

    Returns a :class:`Result` (log tail always included); syntax errors short-circuit
    (``skipped=True``); on ``timeout`` the whole process group is killed.  When ``timeout``
    exceeds the foreground budget (``detach_after``, default :func:`fg_budget`) the call
    returns early with ``running=True`` and the child keeps running in its own session.
    """
    path = Path(script)
    faults = check(path) if check_first else []
    if faults:
        res = Result(ok=False, returncode=2, seconds=0.0, skipped=True, faults=faults, log=None)
        if verbose:
            res.print()
        return res
    logp = Path(log) if log else path.with_suffix(".log")
    logp.parent.mkdir(parents=True, exist_ok=True)
    cmd = [python or python_bin(), "-u", str(path), *[str(a) for a in args]]
    # cwd first so `from tools... import ...` resolves in the child
    envd = {**os.environ, **(env or {}), "PYTHONUNBUFFERED": (env or {}).get("PYTHONUNBUFFERED", "1")}
    envd["PYTHONPATH"] = os.pathsep.join(
        [str(Path.cwd())] + [q for q in envd.get("PYTHONPATH", "").split(os.pathsep) if q != str(Path.cwd())])
    start, timed_out, detached = time.time(), False, False
    hard = float(timeout)
    fg = min(hard, detach_after if detach_after is not None else fg_budget())
    with open(logp, "wb") as fh:
        fh.write(("[runner] " + " ".join(cmd) + "\n").encode())
        fh.flush()
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(cwd) if cwd else None,
                                env=envd, start_new_session=True)
        try:
            rc = proc.wait(timeout=fg)
        except subprocess.TimeoutExpired:
            if fg < hard:  # hand the turn back, keep the work alive in its own session
                detached, rc = True, 0
            else:
                timed_out = True
                _kill(proc)
                rc = proc.wait()
    seconds = time.time() - start
    res = Result(ok=(rc == 0 and not timed_out and not detached), returncode=rc, seconds=seconds,
                 timed_out=timed_out, running=detached, tail=_tail(logp, tail_lines), log=str(logp))
    if verbose:
        res.print()
    return res

def _kill(proc: subprocess.Popen, grace: float = 5.0) -> None:
    """Terminate the whole process group (child workers/dataloaders included)."""
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 1.0)):
        try:
            os.killpg(pgid, sig)
            proc.wait(timeout=wait)
            return
        except OSError:
            return
        except subprocess.TimeoutExpired:
            continue

def _tail(path: Path, n: int) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-max(1, n):])
    except OSError:
        return ""

# ------------------------------------------- process control (safe `ps`/`pkill -f` replacement)
class Proc(NamedTuple):
    pid: int
    ppid: int
    seconds: float
    cmd: str

    def text(self) -> str:
        return f"{self.pid:>7}  ppid={self.ppid:<7} {self.seconds:7.0f}s  {self.cmd[:110]}"

def _stat_fields(pid: int) -> list[str]:
    """``/proc/<pid>/stat`` fields after the comm field (state, ppid, ...); [] if unreadable."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError, ValueError):
        return []

def _protected() -> tuple[set[int], int]:
    """Pids never to signal: ourselves + ancestors, plus our own process group id."""
    keep, pid = set(), os.getpid()
    for _ in range(32):
        if pid <= 1 or pid in keep or not (f := _stat_fields(pid)):
            break
        keep.add(pid)
        pid = int(f[1])
    try:
        return keep, os.getpgid(0)
    except OSError:
        return keep, -1

def _alive(pid: int) -> bool:
    """True only for a live, non-zombie process."""
    f = _stat_fields(pid)
    return bool(f) and f[0] != "Z"

def procs(pattern: Optional[str] = None, limit: int = 25) -> list[Proc]:
    """Live processes from /proc; `pattern` is a substring of the full cmdline ('pipeline.py')."""
    hz, btime, now = float(os.sysconf("SC_CLK_TCK") or 100), 0.0, time.time()
    try:
        btime = next(float(ln.split()[1]) for ln in open("/proc/stat") if ln.startswith("btime"))
    except (OSError, IndexError, ValueError, StopIteration):
        pass
    out: list[Proc] = []
    for d in sorted(Path("/proc").iterdir()) if Path("/proc").is_dir() else []:
        try:
            pid = int(d.name)  # non-numeric /proc entries raise here
            raw = (d / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace").strip()
            parts = _stat_fields(pid)
            ppid, ticks = int(parts[1]), int(parts[19])
        except (OSError, IndexError, ValueError):
            continue
        if raw and (not pattern or pattern in raw):
            out.append(Proc(pid, ppid, max(0.0, now - (btime + ticks / hz)), raw))
    return out[:max(1, limit)]

@dataclass
class StopResult:
    stopped: list[int] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    refused: bool = False

    @property
    def ok(self) -> bool:
        return not self.refused

    def text(self) -> str:
        head = ("[runner.stop] REFUSED — name a script (e.g. 'pipeline.py') or narrow the pattern"
                if self.refused else f"[runner.stop] stopped={self.stopped or 'none'}")
        return "\n".join([head] + [f"  skip: {x}" for x in self.skipped])

def stop(pattern: Optional[str] = None, pids: Sequence[int] = (), grace: float = 5.0,
         max_kill: int = 4, verbose: bool = True) -> StopResult:
    """SIGTERM -> SIGKILL matching processes, never yourself (safe `pkill -f` replacement).

    Guards: self/ancestors/own group never signalled; `pattern` must name a script ('.py' or
    '/'); more than `max_kill` matches is refused outright.
    """
    keep, own_pgid = _protected()
    res, targets = StopResult(), list(pids)
    if not targets:
        if not pattern or ("/" not in pattern and ".py" not in pattern):
            res.refused, res.skipped = True, ["pattern must contain '.py' or '/'"]
        else:
            targets = [p.pid for p in procs(pattern, limit=max_kill + 8)]
            if len(targets) > max_kill:
                res.refused, res.skipped = True, [f"{len(targets)} matches: {targets}"]
        if res.refused:
            _emit(res.text(), verbose)
            return res
    if not targets:
        res.skipped.append(f"no process matches {pattern!r}")
        _emit(res.text(), verbose)
        return res
    for pid in targets:
        if pid in keep or pid <= 1:
            res.skipped.append(f"{pid} protected (self/ancestor/own group)")
            continue
        try:
            pgid = os.getpgid(pid)
        except OSError:
            res.skipped.append(f"{pid} already gone")
            continue
        use_pg = pgid != own_pgid and pgid > 1
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 1.0)):
            try:
                os.killpg(pgid, sig) if use_pg else os.kill(pid, sig)
            except OSError:
                break
            deadline = time.time() + wait
            while time.time() < deadline and _alive(pid):
                time.sleep(0.05)
            if not _alive(pid):
                break
        (res.skipped if _alive(pid) else res.stopped).append(pid)
    _emit(res.text(), verbose)
    return res

@dataclass
class WaitResult:
    done: bool
    reason: str
    seconds: float
    missing: list[str] = field(default_factory=list)
    matches: list[str] = field(default_factory=list)
    tail: str = ""

    def text(self) -> str:
        parts = [f"[runner.wait] {'DONE' if self.done else 'NOT DONE'} ({self.reason}) in {self.seconds:.1f}s"]
        parts += [f"  missing: {', '.join(self.missing)}"] * bool(self.missing)
        parts += ["  matched log lines:\n    " + "\n    ".join(self.matches)] * bool(self.matches)
        parts += [f"  --- log tail ---\n{self.tail}"] * bool(self.tail)
        return "\n".join(parts)

def wait_for(paths: Sequence[str | Path] = (), log: Optional[str | Path] = None,
             pattern: Optional[str] = None, proc_pattern: Optional[str] = None,
             timeout: float = 60.0, poll: float = 2.0, tail_lines: int = 12,
             verbose: bool = True) -> WaitResult:
    """ONE bounded call instead of a `sleep 55; grep/tail log` loop (never raises).

    Done as soon as: every `paths` file exists, OR regex `pattern` shows in `log`, OR the
    process matching `proc_pattern` exited.  `timeout` is capped by :func:`fg_budget`.
    """
    path_list = [Path(p) for p in paths]
    rx: Optional[re.Pattern] = None
    if pattern:
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            res = WaitResult(False, f"bad regex: {exc}", 0.0)
            _emit(res.text(), verbose)
            return res
    if not path_list and rx is None and not proc_pattern:
        res = WaitResult(False, "nothing to wait for (pass paths, log+pattern, or proc_pattern)", 0.0)
        _emit(res.text(), verbose)
        return res
    timeout = min(float(timeout), fg_budget())  # never outlive the shell timeout / task clock
    start, done, reason = time.time(), False, ""
    while True:
        missing = [str(p) for p in path_list if not p.exists()]
        matches = []
        if rx is not None and log:
            try:
                matches = [ln.strip() for ln in Path(log).read_text(errors="replace").splitlines() if rx.search(ln)]
            except OSError:
                matches = []
        if path_list and not missing:
            done, reason = True, "artifacts ready"
        elif rx is not None and matches:
            done, reason = True, f"{len(matches)} log line(s) matched"
        elif proc_pattern and not procs(proc_pattern, limit=1):
            done, reason = True, "process exited"
        elapsed = time.time() - start
        if done or elapsed >= timeout:
            break
        time.sleep(max(0.05, min(poll, timeout - elapsed)))
    tail = _tail(Path(log), tail_lines) if log and Path(log).exists() else ""
    res = WaitResult(done, reason or f"timeout after {timeout:.0f}s", time.time() - start,
                     missing, matches[-max(1, tail_lines):], tail)
    _emit(res.text(), verbose)
    return res

def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m tools.runner")
    ap.add_argument("cmd", choices=["check", "run", "procs", "stop", "wait"], nargs="?", default="run")
    ap.add_argument("target", nargs="?", default=None, help="script (check/run) or cmdline pattern (procs/stop)")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--log", default=None)
    ap.add_argument("--tail", type=int, default=DEFAULT_TAIL)
    ap.add_argument("--paths", nargs="*", default=[], help="wait: files to wait for")
    ap.add_argument("--pattern", default=None, help="wait: regex to look for in --log")
    ap.add_argument("--proc", dest="proc", default=None, help="wait/stop: cmdline substring")
    ap.add_argument("--pid", type=int, action="append", default=[], help="stop: explicit pid")
    ap.add_argument("--grace", type=float, default=5.0)
    ap.add_argument("--fg", type=float, default=None, help="run: seconds to block, then hand the turn back")
    ap.add_argument("rest", nargs="*", help="arguments forwarded to the script")
    a = ap.parse_args(argv)
    if a.cmd == "procs":
        for p in procs(a.target or a.proc):
            print(p.text())
        return 0
    if a.cmd == "stop":
        return 0 if stop(a.target or a.proc, pids=a.pid, grace=a.grace).ok else 1
    if a.cmd == "wait":
        res = wait_for(a.paths, log=a.log, pattern=a.pattern, proc_pattern=a.proc or a.target,
                       timeout=min(a.timeout, 600), tail_lines=a.tail)
        return 0 if res.done else 1
    if not a.target:
        print("[runner] a script path is required for check/run")
        return 2
    if a.cmd == "check":
        faults = check(a.target)
        print("\n".join(faults) if faults else f"[runner] {a.target} parses OK")
        return 1 if faults else 0
    res = run(a.target, timeout=a.timeout, args=a.rest, log=a.log, tail_lines=a.tail, detach_after=a.fg)
    return 0 if res.ok else (3 if res.running else 1)


if __name__ == "__main__":
    raise SystemExit(main())
