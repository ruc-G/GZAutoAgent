"""Shared replay-test helper: pick SMALL real snapshots + bounded loads.

Replay tests must stay < 15s, so they never touch multi-GB splits: snapshots are
discovered dynamically and filtered by data-dir size, and every load is bounded.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd


def snapshots_root() -> Path:
    root = Path(os.environ["BTLS_SNAPSHOTS_DIR"])
    assert root.is_dir(), f"missing BTLS_SNAPSHOTS_DIR: {root}"
    return root


def _data_bytes(d: Path) -> int:
    total = 0
    for p in d.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def small_snapshots(max_mb: float | None = None, k: int = 4) -> list[Path]:
    """Up to `k` smallest snapshots whose `data/` is under `max_mb` (naturally ordered)."""
    max_mb = float(os.environ.get("BTLS_TEST_SNAP_MB", max_mb or 2.5))
    root = snapshots_root()
    cands = []
    for d in sorted(root.iterdir()):
        data = d / "data"
        if data.exists() and data.is_dir():
            cands.append((_data_bytes(data), d))
    cands.sort(key=lambda t: (t[0], t[1].name))
    picked = [d for sz, d in cands if sz <= max_mb * 1e6][:k]
    if len(picked) < 2:  # nothing small in this batch: bounded loads keep it fast anyway
        picked = [d for _, d in cands[:max(2, k)]]
    assert len(picked) >= 2, f"need >=2 snapshots with data/, got {[d for _, d in cands]}"
    return picked


def list_array_snapshot() -> Path | None:
    """A snapshot whose train split has arrow `list<...>` columns (time series / graphs)."""
    from tools import dataset_io as dio

    root = snapshots_root()
    for d in sorted(root.iterdir()):
        try:
            meta = dio.split_meta("train", d / "data")
        except Exception:
            continue
        if meta.get("list_cols"):
            return d
    return None


def bounded_task(snap: Path, limit: int = 300) -> dict[str, Any]:
    """Bounded real load of a snapshot's splits (real data, small rows)."""
    from tools import dataset_io as dio

    return dio.load_task(snap / "data", limit=limit)


def texts_and_labels(snap: Path, limit: int = 300) -> tuple[pd.DataFrame, list[str], list[Any]]:
    from tools import dataset_io as dio

    task = bounded_task(snap, limit=limit)
    cols = dio.detect_columns(task["train"], task["test"])
    X = dio.as_text(task["train"], cols["text_cols"])
    y = task["train"][cols["label"]].tolist()
    return task["train"], X, y
