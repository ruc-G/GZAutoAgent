"""Channel 2 of the Metabolic Harness: Raw Trajectory & Pitfall Archive (stdlib only).

Stores immutable structured traces of completed runs (including objective verification
outcomes, tool call events, executed Python scripts, and error->recovery pitfalls)
and provides zero-dependency BM25 retrieval on demand—giving the online agent raw
cross-task reference without prescribing workflows or hijacking control flow.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator


_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2]


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _build_search_blob(record: dict[str, Any]) -> str:
    parts: list[str] = [
        str(record.get("task_id") or ""),
        str(record.get("prompt_summary") or ""),
        str(record.get("final_summary") or ""),
        str(record.get("model") or ""),
    ]
    for tc in record.get("tool_calls") or []:
        tname = tc.get("tool")
        if tname:
            parts.append(str(tname))
    for pf in record.get("pitfalls") or []:
        parts.append(str(pf.get("error_excerpt") or "")[:300])
        parts.append(str(pf.get("failed_cmd") or "")[:200])
        parts.append(str(pf.get("recovery_cmd") or "")[:200])
    for sc in record.get("scripts") or []:
        if sc.get("filename"):
            parts.append(str(sc["filename"]))
        # Include import/def lines for high-SNR indexing without bloating index
        code = str(sc.get("code") or "")
        for line in code.splitlines():
            s = line.strip()
            if s.startswith(("import ", "from ", "def ", "class ")):
                parts.append(s[:160])
    return "\n".join(p for p in parts if p)


class TraceArchive:
    """Concurrency-safe persistent archive of raw verified/unverified run traces."""

    def __init__(self, store_dir: Path) -> None:
        self.root = store_dir.resolve() / "traces"
        self.index_path = self.root / "index.json"
        self.lock_path = self.root / ".traces.lock"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                idx = self._load_index_unlocked()
                yield idx
                _atomic_write_json(self.index_path, idx)
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _load_index_unlocked(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"version": 1, "traces": {}}
        try:
            d = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(d, dict) and isinstance(d.get("traces"), dict):
                return d
        except Exception:
            pass
        return {"version": 1, "traces": {}}

    def _read_index_shared(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"version": 1, "traces": {}}
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            try:
                return self._load_index_unlocked()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def has_trace(self, trace_id: str) -> bool:
        idx = self._read_index_shared()
        return trace_id in idx.get("traces", {})

    def save_trace(self, record: dict[str, Any]) -> str:
        """Persist a full trace record and update the searchable BM25 index."""
        trace_id = str(record["trace_id"])
        self.root.mkdir(parents=True, exist_ok=True)
        rec_path = self.root / f"{trace_id}.json"
        _atomic_write_json(rec_path, record)

        ver = record.get("verified") or {}
        tools_used = sorted({str(tc["tool"]) for tc in (record.get("tool_calls") or []) if tc.get("tool")})
        blob = _build_search_blob(record)
        tokens = _tokenize(blob)
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1

        entry = {
            "trace_id": trace_id,
            "task_id": str(record.get("task_id") or trace_id),
            "run_id": str(record.get("run_id") or "root"),
            "model": str(record.get("model") or ""),
            "status": str(record.get("status") or ""),
            "timestamp": float(record.get("timestamp") or time.time()),
            "turns": int(record.get("turns") or 0),
            "cost_usd": float(record.get("cost_usd") or 0.0),
            "duration_s": float(record.get("duration_s") or 0.0),
            "verified_passed": ver.get("passed"),
            "verified_score": ver.get("score"),
            "tools_used": tools_used,
            "script_count": len(record.get("scripts") or []),
            "pitfall_count": len(record.get("pitfalls") or []),
            "prompt_excerpt": str(record.get("prompt_summary") or "")[:240],
            "final_excerpt": str(record.get("final_summary") or "")[:240],
            "doc_len": len(tokens),
            "tf": tf,
        }
        with self._locked() as idx:
            idx["traces"][trace_id] = entry
        return trace_id

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        rec_path = self.root / f"{trace_id}.json"
        if not rec_path.is_file():
            return None
        try:
            return json.loads(rec_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def list_traces(self, *, limit: int = 50, verified_only: bool = False) -> list[dict[str, Any]]:
        idx = self._read_index_shared()
        items = []
        for entry in idx.get("traces", {}).values():
            if verified_only and entry.get("verified_passed") is not True:
                continue
            items.append(self._public_summary(entry))
        items.sort(key=lambda x: x["timestamp"], reverse=True)
        return items[:limit]

    def iter_traces(self, *, verified_only: bool = False) -> list[dict[str, Any]]:
        """Load full trace records for offline deterministic mining."""
        idx = self._read_index_shared()
        entries = sorted(
            idx.get("traces", {}).values(),
            key=lambda x: float(x.get("timestamp") or 0.0),
        )
        out: list[dict[str, Any]] = []
        for entry in entries:
            if verified_only and entry.get("verified_passed") is not True:
                continue
            rec = self.get_trace(str(entry["trace_id"]))
            if rec is not None:
                out.append(rec)
        return out

    @staticmethod
    def _public_summary(entry: dict[str, Any], score: float | None = None) -> dict[str, Any]:
        out = {
            "trace_id": entry["trace_id"],
            "task_id": entry["task_id"],
            "model": entry.get("model", ""),
            "status": entry.get("status", ""),
            "verified_passed": entry.get("verified_passed"),
            "verified_score": entry.get("verified_score"),
            "turns": entry.get("turns", 0),
            "cost_usd": round(float(entry.get("cost_usd") or 0.0), 6),
            "tools_used": list(entry.get("tools_used") or []),
            "pitfall_count": entry.get("pitfall_count", 0),
            "script_count": entry.get("script_count", 0),
            "prompt_excerpt": entry.get("prompt_excerpt", ""),
            "final_excerpt": entry.get("final_excerpt", ""),
            "timestamp": entry.get("timestamp", 0.0),
        }
        if score is not None:
            out["relevance"] = round(score, 4)
        return out

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        verified_only: bool = False,
    ) -> list[dict[str, Any]]:
        """BM25 search across archived raw traces (mildly boosts verified-passing runs)."""
        idx = self._read_index_shared()
        docs = [
            e
            for e in idx.get("traces", {}).values()
            if not verified_only or e.get("verified_passed") is True
        ]
        if not docs:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            docs.sort(
                key=lambda e: (1 if e.get("verified_passed") is True else 0, float(e.get("timestamp") or 0.0)),
                reverse=True,
            )
            return [self._public_summary(e) for e in docs[:limit]]

        n_docs = len(docs)
        avg_dl = sum(max(1, int(e.get("doc_len") or 1)) for e in docs) / n_docs
        df: dict[str, int] = {}
        for tok in set(q_tokens):
            df[tok] = sum(1 for e in docs if tok in (e.get("tf") or {}))

        k1 = 1.5
        b = 0.75
        scored: list[tuple[float, dict[str, Any]]] = []
        for entry in docs:
            tf_map: dict[str, int] = entry.get("tf") or {}
            dl = max(1, int(entry.get("doc_len") or 1))
            bm25 = 0.0
            for tok in q_tokens:
                freq = tf_map.get(tok, 0)
                if freq <= 0:
                    continue
                n_qi = df.get(tok, 0)
                idf = math.log((n_docs - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                bm25 += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avg_dl))
            if bm25 <= 0.0:
                continue
            boost = 1.25 if entry.get("verified_passed") is True else 1.0
            scored.append((bm25 * boost, entry))

        scored.sort(key=lambda pair: (-pair[0], -float(pair[1].get("timestamp") or 0.0)))
        return [self._public_summary(e, score=sc) for sc, e in scored[:limit]]

    def search_pitfalls(self, query: str, *, limit: int = 5) -> list[dict[str, Any]]:
        """Search error->recovery pitfall snippets across archived trajectories."""
        q_tokens = set(_tokenize(query))
        hits: list[tuple[float, dict[str, Any]]] = []
        for rec in self.iter_traces(verified_only=False):
            pitfalls = rec.get("pitfalls") or []
            if not pitfalls:
                continue
            ver_boost = 1.2 if (rec.get("verified") or {}).get("passed") is True else 1.0
            for pf in pitfalls:
                blob = f"{rec.get('task_id', '')} {pf.get('error_excerpt', '')} {pf.get('failed_cmd', '')} {pf.get('recovery_cmd', '')}"
                toks = set(_tokenize(blob))
                if not q_tokens:
                    score = 1.0 * ver_boost
                else:
                    overlap = len(q_tokens & toks)
                    if overlap == 0:
                        continue
                    score = (overlap / len(q_tokens)) * ver_boost
                hits.append(
                    (
                        score,
                        {
                            "trace_id": rec["trace_id"],
                            "task_id": rec.get("task_id", ""),
                            "verified_passed": (rec.get("verified") or {}).get("passed"),
                            "exit_code": pf.get("exit_code"),
                            "failed_cmd": str(pf.get("failed_cmd") or "")[:400],
                            "error_excerpt": str(pf.get("error_excerpt") or "")[:500],
                            "recovery_cmd": str(pf.get("recovery_cmd") or "")[:400],
                            "relevance": round(score, 4),
                        },
                    )
                )
        hits.sort(key=lambda pair: -pair[0])
        return [item for _, item in hits[:limit]]

    def stats(self) -> dict[str, Any]:
        idx = self._read_index_shared()
        entries = list(idx.get("traces", {}).values())
        return {
            "traces_dir": str(self.root),
            "total_traces": len(entries),
            "verified_passed": sum(1 for e in entries if e.get("verified_passed") is True),
            "verified_failed": sum(1 for e in entries if e.get("verified_passed") is False),
            "unverified": sum(1 for e in entries if e.get("verified_passed") is None),
            "distinct_tasks": len({e.get("task_id") for e in entries if e.get("task_id")}),
            "total_pitfalls": sum(int(e.get("pitfall_count") or 0) for e in entries),
        }
