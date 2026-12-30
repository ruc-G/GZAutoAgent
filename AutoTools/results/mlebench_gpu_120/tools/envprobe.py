"""Bounded environment/asset discovery — run FIRST instead of `find /` sweeps.

    from tools.envprobe import report, probe, search
    print(report('.'))                 # cwd, data dir, tools pkg, ML python, model caches
    search('*.py', roots=['.'], max_depth=3)   # depth/time-bounded replacement for `find`

Why: unbounded `find / -name ...` and hardcoded `data/sample_submission.csv` guesses
burned whole turns on timeout (rc=124) and missing-file errors.  Everything here is
depth-limited, time-budgeted and never follows symlinks (no loops, no `/` scans).
"""
from __future__ import annotations

import fnmatch
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

CACHE_ENVS = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
              "HF_DATASETS_CACHE", "TORCH_HOME", "XDG_CACHE_HOME")
VENV_PYTHONS = ("/home/coder/btls/.venv-mle/bin/python",)
_GPU: dict = {}


def python_bin() -> str:
    """Best interpreter for ML work: ``$BTLS_PY`` -> repo ML venv -> current interpreter."""
    env = os.environ.get("BTLS_PY")
    if env and Path(env).exists():
        return env
    for cand in VENV_PYTHONS:
        if Path(cand).exists():
            return cand
    return sys.executable


def workspace_root(start: str | Path = ".") -> Path:
    """Nearest ancestor of ``start`` holding a ``data/`` dir (falls back to ``start``)."""
    p = Path(start).resolve()
    for cand in (p, *p.parents):
        if (cand / "data").is_dir():
            return cand
        if (cand / "data").exists():  # broken symlink: still the task root
            return cand
    return p


def _entries(path: Path, limit: int = 12) -> list[str]:
    try:
        with os.scandir(path) as it:
            return sorted(e.name for _, e in zip(range(limit), it))
    except OSError:
        return []


def _gpu() -> str:
    if "v" in _GPU:
        return _GPU["v"]
    exe = shutil.which("nvidia-smi")
    out = "no gpu (nvidia-smi absent)"
    if exe:
        try:
            r = subprocess.run([exe, "-L"], capture_output=True, text=True, timeout=3)
            first = (r.stdout or "").strip().splitlines()
            out = first[0] if r.returncode == 0 and first else "no gpu (nvidia-smi failed)"
        except Exception as exc:
            out = f"no gpu ({type(exc).__name__})"
    _GPU["v"] = out
    return out


def probe(root: str | Path = ".", gpu: bool = False) -> dict:
    """Locate everything a task needs: workspace root, data dir, tools pkg, python, caches."""
    ws = workspace_root(root)
    data = ws / "data"
    try:
        spec = importlib.util.find_spec("tools")
    except Exception:
        spec = None
    caches: dict[str, dict] = {}
    for name in CACHE_ENVS:
        val = os.environ.get(name)
        if val:
            p = Path(val)
            caches[name] = {"path": str(p), "exists": p.exists(), "entries": _entries(p)}
    seen = {Path(c["path"]).resolve() for c in caches.values() if c["exists"]}
    extra = [Path.home() / ".cache" / "huggingface" / "hub", Path("/tmp/mlebench_cache/hf"),
             Path("/tmp/mlebench_cache/torch"), Path("/tmp/mlebench_cache/monash"),
             Path.home() / ".cache" / "torch", ws / "cache"]
    for cand in extra:
        try:
            real = cand.resolve()
        except OSError:
            continue
        if cand.exists() and real not in seen:  # dedupe aliases (HF_HOME may symlink ~/.cache/huggingface)
            seen.add(real)
            caches[str(cand)] = {"path": str(cand), "exists": True, "entries": _entries(cand)}
    info = {
        "cwd": str(Path.cwd()),
        "root": str(ws),
        "data_dir": str(data),
        "data_exists": data.exists(),
        "data_real": str(data.resolve()) if data.exists() else None,
        "tools_pkg": str(Path(spec.origin).parent) if spec and spec.origin else None,
        "python": python_bin(),
        "python_ok": Path(python_bin()).exists(),
        "caches": caches,
        "writable": os.access(ws, os.W_OK),
    }
    if gpu:
        info["gpu"] = _gpu()
    return info


def report(root: str | Path = ".", gpu: bool = False) -> str:
    """One-screen text report of :func:`probe` (path + exists + a few entries)."""
    i = probe(root, gpu=gpu)
    lines = [f"[env] cwd={i['cwd']}", f"[env] root={i['root']}  writable={i['writable']}",
             f"[env] data={i['data_dir']}  exists={i['data_exists']}"
             + (f" -> {i['data_real']}" if i["data_real"] else ""),
             f"[env] tools_pkg={i['tools_pkg']}  (PYTHONPATH=. makes `from tools... import ...` work)",
             f"[env] python={i['python']}  exists={i['python_ok']}"]
    if gpu:
        lines.append(f"[env] gpu={i.get('gpu')}")
    if not i["caches"]:
        lines.append("[env] model caches: none found (no HF_HOME / ~/.cache/huggingface)")
    for name, c in i["caches"].items():
        lines.append(f"[env] cache {name}: {c['path']}  entries={c['entries'][:8]}")
    if not i["data_exists"]:
        lines.append("[env] WARNING: no data/ here — do not guess `data/sample_submission.csv`; "
                     "run `python -m tools.dataio <your data dir>` instead")
    return "\n".join(lines)


def search(pattern: str, roots: Optional[Iterable[str | Path]] = None, max_depth: int = 4,
           limit: int = 60, time_budget: float = 3.0, include_dirs: bool = False) -> list[str]:
    """Depth/time-bounded glob search (substring match if ``pattern`` has no wildcard).

    Replaces `find / -name ...` which times out.  Never follows symlinks, never scans `/`.
    """
    roots = [Path(r) for r in (roots or ("." ,))]
    globby = any(ch in pattern for ch in "*?[")
    deadline = time.time() + time_budget
    out: list[str] = []
    for root in roots:
        root = Path(root)
        depth0 = max_depth - 1 if root.resolve() == Path("/") else max_depth  # never deep-scan /
        stack = [(root, 0)]
        while stack and len(out) < limit and time.time() < deadline:
            d, depth = stack.pop()
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            for e in entries:
                if len(out) >= limit or time.time() >= deadline:
                    break
                name = e.name
                hit = fnmatch.fnmatch(name, pattern) if globby else (pattern in name)
                try:
                    is_dir = e.is_dir(follow_symlinks=False)
                except OSError:
                    is_dir = False
                if hit and (include_dirs or not is_dir):
                    out.append(str(Path(e.path)))
                if is_dir and depth < depth0 and not name.startswith("."):
                    stack.append((Path(e.path), depth + 1))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m tools.envprobe")
    ap.add_argument("cmd", choices=["report", "search"], nargs="?", default="report")
    ap.add_argument("pattern", nargs="?", default="")
    ap.add_argument("--root", default=".")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "search":
        for p in search(a.pattern, roots=[a.root], max_depth=a.max_depth):
            print(p)
        return 0
    print(report(a.root, gpu=a.gpu))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
