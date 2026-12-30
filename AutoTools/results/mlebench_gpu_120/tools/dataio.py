"""Format-agnostic discovery + loading of a task's ``data/`` directory.

    print(summarize('data'))            # overview + [spec] metrics + WRONG WORKSPACE ROOT guard
    d = load_tables('data', nrows=200)  # {'train': df, 'test': df, 'sample': df}

Sample/answer files are named inconsistently and data is often an image folder, ``.npz`` or
record-list ``.json``. Everything here is *bounded* (cached listings, capped output, budgets).
"""
from __future__ import annotations

import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

TABLE_EXTS = (".csv", ".csv.gz", ".tsv", ".tsv.gz", ".parquet", ".feather", ".jsonl", ".json")
ARRAY_EXTS = (".npz", ".npy", ".pt", ".pth", ".h5", ".hdf5")
ARCHIVE_EXTS = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2")
MEDIA_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".wav", ".mp3", ".flac", ".aif",
              ".aiff", ".ogg", ".m4a", ".mp4", ".avi", ".npy", ".txt")

_SAMPLE_RE = re.compile(r"(sample|dummy|example|blank|template).{0,4}(sub|answer)", re.I)
_SUB_RE = re.compile(r"sub(mi)?ssion", re.I)
_ID_RE = re.compile(r"(^_?id$|_id$|[a-z]Id$|^index$|^row_?id$)", re.I)

def _strip_ext(name: str) -> str:
    n = name.lower()
    for ext in (".csv.gz", ".tsv.gz", ".csv", ".tsv", ".parquet", ".feather", ".jsonl", ".json",
                ".npz", ".npy"):
        if n.endswith(ext):
            return n[: -len(ext)]
    return Path(n).stem


_LIST_CACHE: dict = {}
def list_files(data_dir: str | Path = "data") -> list[Path]:
    """Files directly under ``data_dir`` (sorted); mtime-cached for tight loops."""
    try:
        st = Path(data_dir).stat()
        key = (str(data_dir), st.st_mtime_ns, st.st_ino)
    except OSError:
        return []
    if key not in _LIST_CACHE:
        try:
            files = sorted(Path(e.path) for e in os.scandir(data_dir) if e.is_file())
        except OSError:
            return []
        if len(_LIST_CACHE) > 64:
            _LIST_CACHE.clear()
        _LIST_CACHE[key] = files
    return _LIST_CACHE[key]

def subdirs(data_dir: str | Path = "data", budget_s: float = 3.0, cap: int = 500_000) -> dict:
    """``{subdir_name: n_files}`` one level down (``train/``, ``test/`` images); time/count capped."""
    t0, out = time.time(), {}
    try:
        ents = sorted(os.scandir(Path(data_dir)), key=lambda e: e.name)
    except OSError:
        return {}
    for ent in ents:
        if not ent.is_dir():
            continue  # flat dirs of 100k images are counted by list_files(), never walked here
        n = 0
        for _root, _dirs, files in os.walk(ent.path):
            n += len(files)
            if n >= cap or time.time() - t0 > budget_s:
                break
        out[ent.name] = n
        if time.time() - t0 > budget_s:
            break
    return out

def find_sample(path: str | Path = "data") -> Optional[Path]:
    """Locate the submission template file regardless of its exact name."""
    tab = [p for p in list_files(path) if p.name.lower().endswith(TABLE_EXTS)]
    cands = [p for p in tab if _SAMPLE_RE.search(_strip_ext(p.name))]
    if not cands:
        cands = [p for p in tab if _SUB_RE.search(_strip_ext(p.name)) and "descri" not in p.name.lower()]
    if not cands:
        return None
    cands.sort(key=lambda p: (not _strip_ext(p.name).startswith("sample_submission"),
                              not _strip_ext(p.name).startswith("sample_sub"), len(p.name)))
    return cands[0]

def task_root(path: str | Path = "") -> Optional[Path]:
    """``$BTLS_WORKDIR`` = THIS task's workspace root; called with ``path`` it returns that root only when ``path`` lies OUTSIDE it (agent cd'ed into a stale workspace -> score 0)."""
    w = os.environ.get("BTLS_WORKDIR")
    r = Path(os.path.abspath(w)) if w else None
    if r is None or not str(path):
        return r
    q = Path(os.path.abspath(str(path)))
    return None if q == r or r in q.parents else r

def looks_like_task_data(path: str | Path = "data") -> bool:
    """True when ``path`` is a real task data dir (mlebench ships a description + a template)."""
    d = Path(path)
    if not d.is_dir():
        return False
    return find_sample(d) is not None or any(
        re.search(r"(descri|readme|overview)", q.name, re.I) for q in list_files(d))

def find_task_data(path: str | Path = "data", extra_roots: Sequence[str | Path] = ()) -> Optional[Path]:
    """REAL data dir when ``path`` holds another task's leftovers (bounded: path, ancestor ``data/``s,
    ``extra_roots``, 8 newest ``/tmp/btls_run_*/data``); ``None`` if nothing qualifies."""
    d = Path(os.path.abspath(str(path)))
    if looks_like_task_data(d):
        return d
    rt = task_root()  # authoritative workspace first: never guess between stale roots
    cands = ([rt / "data"] if rt else []) + [c for b in [d] + list(d.parents)[:4] for c in (b, b / "data")]
    cands += [Path(r) / "data" for r in extra_roots]
    cands += sorted(Path("/tmp").glob("btls_run_*/data"))[-8:] if Path("/tmp").is_dir() else []
    return next((c for c in cands if looks_like_task_data(c)), None)

def find_file(role: str, path: str | Path = "data") -> Optional[Path]:
    """Locate a file by role: ``'train'``, ``'test'``, ``'sample'``, ``'description'``."""
    if role == "sample":
        return find_sample(path)
    files = list_files(path)
    if role in ("description", "desc", "readme"):
        return next((p for p in files if re.search(r"(descri|readme|overview)", p.name, re.I)), None)
    tab = [p for p in files if p.name.lower().endswith(TABLE_EXTS) and _SAMPLE_RE.search(_strip_ext(p.name)) is None]
    other = [p for p in files if p not in tab and p.name.lower().endswith(ARRAY_EXTS + ARCHIVE_EXTS)]
    aliases = (role, "labels", "label") if role == "train" else (role,)  # c091 ships labels.csv
    exact = [p for p in tab if _strip_ext(p.name) == role]
    pre = [p for p in tab if _strip_ext(p.name).startswith(role)]
    mid = [p for p in tab if any(a in _strip_ext(p.name) for a in aliases)]
    # array archives (train.npz / test.npy) are valid role hits when no table exists
    for group in (exact, pre, mid, [p for p in other if role in _strip_ext(p.name)]):
        if group:
            return sorted(group, key=lambda p: len(p.name))[0]
    return None


_is_archive = lambda name: str(name).lower().endswith(ARCHIVE_EXTS)  # noqa: E731

def _archive_names(path: str | Path, limit: Optional[int] = None) -> list[str]:
    """Member file names inside a zip/tar (metadata only — nothing is extracted or read)."""
    p, names = Path(path), []
    try:
        if p.name.lower().endswith(".zip"):
            import zipfile
            with zipfile.ZipFile(p) as z:
                names = [n for n in z.namelist() if not n.endswith("/")]
        else:
            import tarfile
            with tarfile.open(p) as t:
                names = [m.name for m in t.getmembers() if m.isfile()]
    except Exception:
        return []
    return sorted(names)[:limit] if limit else sorted(names)

def archives(path: str | Path = "data") -> dict:
    """``{archive_name: {'n': members, 'exts': {ext: count}, 'mb': size}}`` for zip/tar under data/."""
    out: dict = {}
    for p in [q for q in list_files(path) if _is_archive(q.name)]:
        names = _archive_names(p)
        exts: dict = {}
        for n in names:
            e = Path(n).suffix.lower() or "(none)"
            exts[e] = exts.get(e, 0) + 1
        out[p.name] = {"n": len(names), "mb": round(p.stat().st_size / 1e6, 2),
                       "exts": dict(sorted(exts.items(), key=lambda kv: -kv[1])[:6])}
    return out

def _members(p: Path, names: list[str]):
    """Yield ``(name, bytes)`` for zip/tar members, read in place (no full unpack of the archive)."""
    if p.name.lower().endswith(".zip"):
        import zipfile
        with zipfile.ZipFile(p) as z:
            yield from ((n, z.read(n)) for n in names)
    else:
        import tarfile
        with tarfile.open(p) as t:
            yield from ((n, t.extractfile(t.getmember(n)).read()) for n in names)

def extract(archive: str | Path, dest: str | Path = "work/extracted", limit: Optional[int] = None,
            pattern: Optional[str] = None, budget_s: float = 20.0) -> dict:
    """Bounded unpack of a zip/tar (<=``limit`` members, <=``budget_s``s): ``{'ok','dest','n_total',
    'n_extracted','paths','seconds','truncated','error'}``. Prefer tools.media to read in place."""
    t0 = time.time()
    p, d = Path(archive), Path(dest)
    res = {"ok": False, "dest": str(d), "n_total": 0, "n_extracted": 0, "paths": [],
           "seconds": 0.0, "truncated": False, "error": None}
    try:
        d.mkdir(parents=True, exist_ok=True)
        names = [n for n in _archive_names(p) if not pattern or re.search(pattern, n, re.I)]
        res["n_total"], cap = len(names), limit or len(names)
        safe = [n for n in names if ".." not in Path(n).parts and not n.startswith("/")]
        for n, blob in _members(p, safe):
            if len(res["paths"]) >= cap or (res["paths"] and time.time() - t0 > budget_s):
                res["truncated"] = True
                break
            target = d / n
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
            res["paths"].append(str(target))
        res["ok"] = bool(res["paths"])
    except Exception as exc:  # bad/corrupt archive, permissions, missing zipfile support
        res["error"] = f"{type(exc).__name__}: {exc}"
    res["n_extracted"] = len(res["paths"])
    res["seconds"] = round(time.time() - t0, 2)
    return res

def _read_json(p: Path, nrows: Optional[int]) -> pd.DataFrame:
    """Record-list JSON (``[{col: val}, ...]``) or ``{"rows": [...]}`` wrapper -> DataFrame."""
    import json

    if p.stat().st_size > 300e6:
        raise ValueError(f"{p.name} is >300MB; stream it yourself instead of read_table")
    obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    if isinstance(obj, dict):
        rows = next((v for v in obj.values() if isinstance(v, list) and v and isinstance(v[0], dict)), None)
        obj = rows if rows is not None else [obj]
    if not isinstance(obj, list) or not obj:
        raise ValueError(f"{p.name}: not a record list / object map")
    return pd.DataFrame([r if isinstance(r, dict) else {"value": r} for r in obj[: (nrows or len(obj))]])

def read_table(path: str | Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Read any tabular file (csv/tsv/parquet/feather/jsonl/json, plain or gzipped)."""
    p = Path(path)
    low = p.name.lower()
    if low.endswith(".parquet"):
        return pd.read_parquet(p)
    if low.endswith(".feather"):
        return pd.read_feather(p)
    if low.endswith(".jsonl"):
        return pd.read_json(p, lines=True, nrows=nrows)
    if low.endswith(".json"):
        return _read_json(p, nrows)
    sep = "\t" if ".tsv" in low else ","
    return pd.read_csv(p, sep=sep, nrows=nrows)

def load_tables(data_dir: str | Path = "data", nrows: Optional[int] = None) -> dict:
    """Load ``train``/``test``/``sample`` -> ``{'train','test','sample','paths'}``; absent or non-tabular roles are ``None`` and never raise."""
    out: dict = {"train": None, "test": None, "sample": None, "paths": {}}
    for role in ("train", "test", "sample"):
        p = find_file(role, data_dir)
        if p is None:
            continue
        out["paths"][role] = p
        if not p.name.lower().endswith(TABLE_EXTS):
            continue  # arrays/folders: path known, not a table
        try:
            out[role] = read_table(p, nrows=nrows)
        except Exception as exc:  # unreadable / huge
            out.setdefault("errors", {})[role] = f"{type(exc).__name__}: {exc}"
    return out

def infer_id_columns(sample: pd.DataFrame, test: Optional[pd.DataFrame] = None) -> list[str]:
    """Columns of the submission template that are row identifiers (the rest are predicted targets)."""
    cols = list(sample.columns)
    shared = [c for c in cols if test is not None and c in set(test.columns)]
    return shared or [c for c in cols if _ID_RE.search(str(c))] or cols[:1]


_SPEC_CACHE: dict = {}

def spec(data_dir: str | Path = "data") -> Optional[dict]:
    """Harness metadata: ``spec.json`` beside the task data dir, else the metric named in the
    description.  ``{'metric','lower_is_better','n_classes','target_cols','pass_threshold',...}``."""
    if str(data_dir) in _SPEC_CACHE:
        return _SPEC_CACHE[str(data_dir)]
    import json
    d, out = Path(os.path.abspath(str(data_dir))), None
    for base in [d] + list(d.parents)[:3]:
        try:
            if (base / "spec.json").is_file():
                obj = json.loads((base / "spec.json").read_text(encoding="utf-8", errors="replace"))
                out = obj if isinstance(obj, dict) else None
                break
        except Exception:
            continue
    desc = find_file("description", data_dir) if out is None else None
    txt = Path(desc).read_text(encoding="utf-8", errors="replace") if desc else ""
    if out is None and (m := re.search(r"metric[^\n]{0,20}?\*{0,2}([a-z_0-9]+)", txt, re.I)):
        out = {"metric": m.group(1).lower()}
    _SPEC_CACHE[str(data_dir)] = out
    return out

def metric_kind(data_dir: str | Path = "data") -> Optional[str]:
    """"prob" when the metric scores probabilities (log_loss/auc/...), "num" for regression (rmse/mae/...), ``None`` when unknown -> caller should infer from the values."""
    m = str((spec(data_dir) or {}).get("metric") or "").lower()
    if any(k in m for k in ("log_loss", "logloss", "nll", "entropy", "auc", "map@", "map_", "eval")):
        return "prob"
    if any(k in m for k in ("rmse", "mse", "mae", "r2", "rmsle", "smape", "mape", "rms")):
        return "num"
    return None

def archive_sample(path: str | Path = "data") -> Optional[str]:
    """``'train.zip::sample_submission.csv'`` — a template packed inside an archive (no unzip)."""
    for p in [q for q in list_files(path) if _is_archive(q.name)]:
        for n in _archive_names(p):
            if n.lower().endswith(TABLE_EXTS) and _SAMPLE_RE.search(_strip_ext(Path(n).name)):
                return f"{p.name}::{n}"
    return None

def _role_map(d: Path) -> dict:
    """``{file: [role tags]}`` — resolved ONCE per dir, never per file inside a listing loop."""
    out: dict = {}
    for role, tag in (("sample", "SAMPLE"), ("train", "TRAIN"), ("test", "TEST")):
        if (hit := find_file(role, d)) is not None:
            out.setdefault(hit, []).append(tag)
    return out

def summarize(data_dir: str | Path = "data", max_cols: int = 14, max_files: int = 30,
              budget_s: float = 8.0) -> str:
    """Overview (files, shapes, cols, id cols, [spec] metric+thresholds) + workspace-root check;
    capped at ``max_files`` lines / ``budget_s``s so a huge stale dir never hangs the turn."""
    t0 = time.time()
    d = Path(data_dir)
    if not d.is_dir():
        return f"[dataio] data dir NOT FOUND: {d} (task root: {task_root() or '?'})"
    lines = [f"[dataio] {d.resolve()}"]
    if (r := task_root(d)) is not None:  # stale-root trap: grader only reads $BTLS_WORKDIR
        lines.append(f"!! WRONG WORKSPACE ROOT — {d} is NOT this task's workspace: `cd {r}`, grader reads "
                     f"{r/'submission'/'submission.csv'} (data {r/'data'}) — writing elsewhere = SCORE 0.")
    if not looks_like_task_data(d):
        real = find_task_data(d)
        lines.append("!! WRONG DATA DIR — no sample submission/description here: NOT the task root.")
        lines.append(f"!! real task data dir: {real} (task root: {real.parent if real else '?'})" if real
                     else "!! no task data dir found near cwd — run tools.envprobe report()")
        lines.append("!! work with ABSOLUTE paths there; files written in the wrong root = score 0.")
    keep = {k: v for k, v in (spec(d) or {}).items()
            if k in ("metric", "lower_is_better", "n_classes", "target_cols", "pass_threshold", "tier")}
    if keep:
        lines.append(f"[spec] {keep}  <- score against these thresholds")
    lines += [f"  dir  {k}/  ({n} files)" for k, n in subdirs(d).items()]
    files, roles = list_files(d), _role_map(d)
    arch = archives(d) if any(_is_archive(p.name) for p in files) else {}
    exts = Counter(Path(p.name).suffix.lower() or "(none)" for p in files)
    ranked = sorted(files, key=lambda p: 0 if p in roles else 1 if _is_archive(p.name)
                    or p.name.lower().endswith(TABLE_EXTS) else 2)
    for p in ranked[:max_files]:
        size = p.stat().st_size if p.exists() else 0
        head, tags = f"  file {p.name}  {size/1e6:.2f}MB", list(roles.get(p, []))
        if re.search(r"(descri|readme)", p.name, re.I):
            tags.append("DESC")
        if _is_archive(p.name):
            info = arch.get(p.name, {})
            ext_txt = " ".join(f"{k}x{v}" for k, v in (info.get("exts") or {}).items())
            lines.append(f"{head}  members={info.get('n', 0)} [{ext_txt}]  {','.join(tags)}".rstrip())
            continue
        if p.name.lower().endswith(TABLE_EXTS) and time.time() - t0 < budget_s:
            try:
                df = read_table(p, nrows=200)
                lines.append(f"{head}  rows~{df.shape[0]} cols={df.shape[1]}  {','.join(tags)}" f"\n        cols: {list(df.columns)[:max_cols]}")
                continue
            except Exception as exc:
                head += f"  ({type(exc).__name__})"
        lines.append(f"{head}  {','.join(tags)}".rstrip())
    if len(files) > max_files:
        top = " ".join(f"{k}x{v}" for k, v in sorted(exts.items(), key=lambda kv: -kv[1])[:6])
        lines.append(f"  ... +{len(files) - max_files} more files: {top}")
    samp = find_sample(d)
    if samp is not None:
        try:
            s, t = read_table(samp, nrows=5), find_file("test", d)
            tdf = read_table(t, nrows=5) if t is not None and t.name.lower().endswith(TABLE_EXTS) else None
            ids = infer_id_columns(s, tdf)
            targets = [c for c in s.columns if c not in ids]
            lines.append(f"[contract] sample={samp.name} id_cols={ids} target_cols={targets}")
        except Exception as exc:
            lines.append(f"[contract] sample={samp.name} unreadable: {type(exc).__name__}: {str(exc)[:120]}")
    elif mem := archive_sample(d):
        lines.append(f"[contract] SAMPLE template is packed INSIDE {mem} — read that member in place "
                     "(tools.media / dataio._members), never assume it is missing.")
    else:
        lines.append("[contract] NO sample submission found in data dir")
    tr, te = find_file("train", d), find_file("test", d)
    if any(p is None or not p.name.lower().endswith(TABLE_EXTS) for p in (tr, te)):
        if arch:
            lines.append(f"[hint] train/test live INSIDE {', '.join(arch)}: tools.media (probe/audio_frame/"
                     "image_frame read members in place, no unzip) or dataio.extract().")
        if any(p is not None and p.name.lower().endswith((".npz", ".npy")) for p in (tr, te)):
            lines.append("[hint] array data (.npz/.npy): tools.arrays.summarize/frame(data_dir); "
                         "`python -m tools.safety go` featurises + fits them into a valid CSV.")
        lines.append("[hint] non-tabular data: tools.safety ensure() FIRST (valid CSV in ~1s), then features.")
    lines.append("[finish] `python -m tools.submission finalize` — never end without a valid csv.")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    print(summarize(sys.argv[1] if len(sys.argv) > 1 else "data"))
