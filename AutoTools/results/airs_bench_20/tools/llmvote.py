"""Resumable parallel self-consistency (majority-vote) LLM prediction.

One call replaces the usual 3-5 throwaway scripts (probe / full run / rerun
missing / refine): it parallelises calls, votes, persists after every item so a
timeout never loses work, and can score itself against labelled train rows.
"""
from __future__ import annotations

import collections
import json
import os
import threading
from typing import Any, Callable, Iterable, Sequence


def llm_call_fn(
    prompt_fn: Callable[[Any], str],
    parse_fn: Callable[[Any], Any] | None = None,
    *,
    system: str | None = None,
    schema: dict | None = None,
    max_tokens: int = 1500,
) -> Callable[[Any, float], Any]:
    """Build a `call_fn(item, temperature)` on top of `btls_sdk.llm`.

    `btls_sdk` is imported lazily so the callable can be constructed (and the
    module imported) in environments where the runtime SDK is unavailable.
    """

    def call(item: Any, temperature: float) -> Any:
        try:
            from btls_sdk import llm

            out = llm(prompt_fn(item), system=system, schema=schema,
                      temperature=temperature, max_tokens=max_tokens)
        except Exception:
            return None
        return parse_fn(out) if parse_fn else out

    return call


def _map_parallel(fn: Callable[[Any], None], items: Sequence[Any],
                  max_workers: int = 8) -> None:
    """`btls_sdk.parallel` when present, else a stdlib thread pool (never raises)."""
    try:
        from btls_sdk import parallel as _par
    except Exception:
        _par = None
    items = list(items)
    if not items:
        return
    if _par is not None:
        _par(fn, items, max_workers=max_workers)
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items)))) as ex:
        for fut in [ex.submit(fn, it) for it in items]:
            fut.result()


def _atomic_dump(path: str, obj: Any) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def vote_predict(
    items: Sequence[Any],
    call_fn: Callable[[Any, float], Any],
    *,
    k: int = 3,
    sample_temp: float = 0.7,
    greedy_temp: float = 0.0,
    workers: int = 8,
    out_path: str | None = None,
    resume: bool = True,
    on_tie_greedy: bool = True,
) -> list[dict[str, Any]]:
    """Run k samples per item, majority-vote them, and return per-item records.

    `call_fn(item, temperature) -> answer (or None on failure)`.
    Records are persisted to `out_path` (JSON list) and skipped on resume.
    """
    recs: list[dict[str, Any]] = [{"i": i, "ans": None, "votes": 0, "n": 0, "samples": []}
                                 for i in range(len(items))]
    if resume and out_path and os.path.exists(out_path):
        try:
            old = json.load(open(out_path))
            if isinstance(old, list) and len(old) == len(items):
                recs = old
        except Exception:
            pass

    todo = [i for i, r in enumerate(recs) if r.get("ans") is None]
    lock = threading.Lock()

    def work(i: int) -> None:
        item = items[i]
        votes = collections.Counter()
        samples = list(recs[i].get("samples") or [])
        for _ in range(k):
            a = call_fn(item, sample_temp)
            if a is not None:
                votes[a] += 1
                samples.append(a)
        if not votes:
            a = call_fn(item, greedy_temp)
            if a is not None:
                votes[a] += 1
                samples.append(a)
        if votes:
            top = votes.most_common()
            best, cnt = top[0]
            if on_tie_greedy and len(top) > 1 and top[1][1] == cnt:
                a = call_fn(item, greedy_temp)
                if a is not None:
                    votes[a] += 1
                    samples.append(a)
                    best, cnt = votes.most_common(1)[0]
        else:
            best, cnt = None, 0
        with lock:
            recs[i] = {"i": i, "ans": best, "votes": cnt, "n": len(samples),
                       "samples": samples[-2 * k:]}
            if out_path:
                _atomic_dump(out_path, recs)

    _map_parallel(work, todo, max_workers=workers)
    if out_path:
        _atomic_dump(out_path, recs)
    return recs


def flat_answers(recs: Sequence[dict[str, Any]], fallback: Any = None) -> list[Any]:
    """Ordered answer list; unresolved items fall back to `fallback` (or the mode)."""
    answers = [r.get("ans") for r in recs]
    if fallback is None:
        known = [a for a in answers if a is not None]
        fallback = collections.Counter(known).most_common(1)[0][0] if known else None
    return [fallback if a is None else a for a in answers]


def evaluate(
    recs: Sequence[dict[str, Any]],
    gold: Sequence[Any],
    *,
    key: Callable[[Any], str] | None = None,
) -> dict[str, Any]:
    """Score records against labels: accuracy, unresolved count, and misses."""
    key = key or (lambda v: str(v))
    preds = flat_answers(recs)
    ok = sum(int(key(p) == key(g)) for p, g in zip(preds, gold))
    misses = [(i, preds[i], g) for i, g in enumerate(gold) if key(preds[i]) != key(g)]
    unresolved = sum(1 for r in recs if r.get("ans") is None)
    return {
        "acc": round(ok / max(1, len(gold)), 4),
        "n": len(gold),
        "unresolved": unresolved,
        "low_vote": sum(1 for r in recs if r.get("votes", 0) < 2),
        "misses": misses[:20],
    }


def refine(recs, call_fn, items, *, flags: Iterable[int] | None = None,
           extra_samples: int = 1, **kw) -> list[dict[str, Any]]:
    """Re-sample only the weak items (unresolved, single-vote, or `flags` ids)."""
    weak = set(flags or [])
    weak |= {r["i"] for r in recs if r.get("ans") is None or r.get("votes", 0) < 2}
    sub = [i for i in sorted(weak)]
    if not sub:
        return recs
    sub_recs = vote_predict([items[i] for i in sub], call_fn, k=extra_samples,
                            resume=False, **kw)
    for rec in sub_recs:
        i = sub[rec["i"]]
        old = recs[i]
        votes = collections.Counter((old.get("samples") or []) + (rec.get("samples") or []))
        if votes:
            best, cnt = votes.most_common(1)[0]
            recs[i] = {"i": i, "ans": best, "votes": cnt, "n": sum(votes.values()),
                       "samples": (old.get("samples") or []) + (rec.get("samples") or [])}
    return recs
