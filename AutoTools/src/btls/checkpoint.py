"""Lightweight content-addressed workspace checkpoint & rollback primitive (stdlib only).

OS-layer infrastructure for fast branch exploration and backtracking without imposing
any search algorithm or workflow policy on the agent.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import stat
import time
from pathlib import Path
from typing import Any

DEFAULT_IGNORED_DIRS = frozenset(
    {
        ".btls",
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "node_modules",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class WorkspaceCheckpointer:
    """Content-addressed file snapshot/restore engine scoped to a workspace."""

    def __init__(
        self,
        workdir: Path,
        checkpoint_dir: Path,
        *,
        max_file_bytes: int = 25 * 1024 * 1024,
        ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    ) -> None:
        self.workdir = workdir.resolve()
        self.root = checkpoint_dir.resolve()
        self.blobs_dir = self.root / "blobs"
        self.snaps_dir = self.root / "snapshots"
        self.max_file_bytes = max_file_bytes
        self.ignored_dirs = ignored_dirs

    def _blob_path(self, digest: str) -> Path:
        return self.blobs_dir / digest[:2] / digest

    def _scan_workspace(self) -> tuple[dict[str, dict[str, Any]], list[str]]:
        """Walk workdir and return (tracked_files, skipped_large_paths)."""
        tracked: dict[str, dict[str, Any]] = {}
        skipped: list[str] = []
        if not self.workdir.is_dir():
            return tracked, skipped

        for dirpath, dirnames, filenames in os.walk(self.workdir):
            cur = Path(dirpath)
            # Prune ignored directories and the checkpoint store itself if nested
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in self.ignored_dirs:
                    continue
                cand = (cur / d).resolve()
                if cand == self.root or self.root in cand.parents:
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = cur / fname
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                rel = fpath.relative_to(self.workdir).as_posix()
                try:
                    st = fpath.stat()
                except OSError:
                    continue
                if st.st_size > self.max_file_bytes:
                    skipped.append(rel)
                    continue
                digest = _sha256_file(fpath)
                tracked[rel] = {
                    "sha256": digest,
                    "size": st.st_size,
                    "mode": stat.S_IMODE(st.st_mode),
                }
        return tracked, skipped

    def _ensure_blob(self, src: Path, digest: str) -> None:
        dst = self._blob_path(digest)
        if dst.is_file():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".tmp_{digest}_{secrets.token_hex(3)}"
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def save(self, label: str = "") -> dict[str, Any]:
        """Snapshot all tracked workspace files into content-addressed storage."""
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self.snaps_dir.mkdir(parents=True, exist_ok=True)

        existing = self.list()
        seq = len(existing) + 1
        cp_id = f"cp_{seq:04d}_{secrets.token_hex(2)}"
        tracked, skipped = self._scan_workspace()
        for rel, meta in tracked.items():
            self._ensure_blob(self.workdir / rel, meta["sha256"])

        snap = {
            "id": cp_id,
            "label": label.strip(),
            "created_at": time.time(),
            "workdir": str(self.workdir),
            "file_count": len(tracked),
            "skipped_count": len(skipped),
            "skipped": skipped,
            "files": tracked,
        }
        (self.snaps_dir / f"{cp_id}.json").write_text(
            json.dumps(snap, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {
            "id": cp_id,
            "label": snap["label"],
            "file_count": snap["file_count"],
            "skipped_count": snap["skipped_count"],
            "created_at": snap["created_at"],
        }

    def _load_snapshot(self, checkpoint_id: str) -> dict[str, Any]:
        p = self.snaps_dir / f"{checkpoint_id}.json"
        if not p.is_file():
            # Allow matching by label if unique
            matches = [
                json.loads(f.read_text(encoding="utf-8"))
                for f in sorted(self.snaps_dir.glob("*.json"))
                if json.loads(f.read_text(encoding="utf-8")).get("label") == checkpoint_id
            ] if self.snaps_dir.is_dir() else []
            if len(matches) == 1:
                return matches[0]
            raise KeyError(f"checkpoint '{checkpoint_id}' not found")
        return json.loads(p.read_text(encoding="utf-8"))

    def list(self) -> list[dict[str, Any]]:
        if not self.snaps_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for f in sorted(self.snaps_dir.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                out.append(
                    {
                        "id": d["id"],
                        "label": d.get("label", ""),
                        "file_count": d.get("file_count", len(d.get("files") or {})),
                        "skipped_count": d.get("skipped_count", 0),
                        "created_at": d.get("created_at", 0.0),
                    }
                )
            except Exception:
                continue
        out.sort(key=lambda x: (x["created_at"], x["id"]))
        return out

    def diff(self, checkpoint_id: str) -> dict[str, Any]:
        snap = self._load_snapshot(checkpoint_id)
        snap_files: dict[str, dict[str, Any]] = snap.get("files") or {}
        cur_files, _ = self._scan_workspace()
        added = sorted(k for k in cur_files if k not in snap_files)
        deleted = sorted(k for k in snap_files if k not in cur_files)
        modified = sorted(
            k for k in cur_files if k in snap_files and cur_files[k]["sha256"] != snap_files[k]["sha256"]
        )
        return {
            "checkpoint_id": snap["id"],
            "label": snap.get("label", ""),
            "added": added,
            "modified": modified,
            "deleted": deleted,
        }

    def restore(self, checkpoint_id: str) -> dict[str, Any]:
        """Restore workspace to the exact tracked state of `checkpoint_id`."""
        snap = self._load_snapshot(checkpoint_id)
        snap_files: dict[str, dict[str, Any]] = snap.get("files") or {}
        snap_skipped = set(snap.get("skipped") or [])
        cur_files, cur_skipped = self._scan_workspace()
        protected = snap_skipped | set(cur_skipped)

        removed: list[str] = []
        restored: list[str] = []

        # 1. Remove tracked files created after the checkpoint
        for rel in sorted(cur_files):
            if rel not in snap_files and rel not in protected:
                target = self.workdir / rel
                try:
                    target.unlink()
                    removed.append(rel)
                except OSError:
                    pass

        # 2. Restore modified or deleted files from content-addressed blobs
        for rel, meta in sorted(snap_files.items()):
            cur_meta = cur_files.get(rel)
            if cur_meta is not None and cur_meta["sha256"] == meta["sha256"]:
                continue
            blob = self._blob_path(meta["sha256"])
            if not blob.is_file():
                raise FileNotFoundError(f"missing blob {meta['sha256']} for {rel}")
            target = self.workdir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(blob, target)
            try:
                os.chmod(target, int(meta.get("mode", 0o644)))
            except OSError:
                pass
            restored.append(rel)

        # 3. Clean up empty directories left behind by removed files
        for rel in removed:
            parent = (self.workdir / rel).parent
            while parent != self.workdir and self.workdir in parent.parents:
                try:
                    if not any(parent.iterdir()):
                        parent.rmdir()
                        parent = parent.parent
                    else:
                        break
                except OSError:
                    break

        return {
            "checkpoint_id": snap["id"],
            "label": snap.get("label", ""),
            "restored_count": len(restored),
            "removed_count": len(removed),
            "restored": restored[:50],
            "removed": removed[:50],
        }
