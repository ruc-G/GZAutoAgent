"""Editable provider-native transcript store with mid-turn adoption, validation, and rollback."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def validate_native_transcript(provider: str, data: Any) -> str | None:
    """Lightweight schema sanity check before sending an edited transcript to an API."""
    if not isinstance(data, list):
        return f"expected JSON array, got {type(data).__name__}"
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            return f"item[{idx}] must be an object, got {type(item).__name__}"
        if provider == "openai_chat":
            if "role" not in item:
                return f"item[{idx}] missing 'role'"
        elif provider == "anthropic":
            if item.get("role") not in ("user", "assistant"):
                return f"item[{idx}] role must be 'user' or 'assistant'"
            if "content" not in item:
                return f"item[{idx}] missing 'content'"
        elif provider == "gemini":
            if "parts" not in item or not isinstance(item["parts"], list):
                return f"item[{idx}] missing list field 'parts'"
        elif provider == "openai_responses":
            if "role" not in item and "type" not in item:
                return f"item[{idx}] must contain 'role' or 'type'"
    return None


def estimate_context_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough char/4 token estimate excluding giant base64 image blobs."""
    total_chars = 0
    image_tokens = 0

    def walk(obj: Any) -> None:
        nonlocal total_chars, image_tokens
        if isinstance(obj, str):
            if obj.startswith("data:image/") and ";base64," in obj[:80]:
                image_tokens += 1200
            elif len(obj) > 2000 and " " not in obj[:200]:
                # Likely raw base64 payload (Anthropic/Gemini image data)
                image_tokens += 1200
            else:
                total_chars += len(obj)
        elif isinstance(obj, list):
            for elem in obj:
                walk(elem)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in ("data", "image_url") and isinstance(v, str) and len(v) > 2000:
                    image_tokens += 1200
                else:
                    walk(v)

    walk(messages)
    return max(1, total_chars // 4 + image_tokens)


@dataclass
class TranscriptEditEvent:
    status: str  # "adopted" | "invalid"
    items_before: int
    items_after: int
    tail_kept: int = 0
    error: str | None = None
    note: str = ""


class TranscriptStore:
    """Persists native messages to transcript.json and safely adopts model edits.

    Key Freehand invariant:
    1. If the model edits transcript.json *mid-turn* inside a bash call, the file on disk
       reflects messages up to `saved_count`. In-flight items appended after `saved_count`
       (this turn's assistant tool call and tool result) are preserved as a tail on top
       of the model's edited prefix so API tool-call/result invariants stay intact.
    2. An edited transcript is promoted to `transcript.last_good.json` ONLY after the API
       actually accepts it (`mark_good=True`). If the API returns 400 rejecting the edited
       transcript, we revert cleanly to `transcript.last_good.json`.
    """

    def __init__(self, session_dir: Path, provider: str) -> None:
        self.session_dir = session_dir
        self.provider = provider
        self.path = session_dir / "transcript.json"
        self.state_dir = session_dir / ".state"
        self.last_good_path = self.state_dir / "transcript.last_good.json"
        self.snapshots_dir = session_dir / "snapshots"

        self.saved_sha: str = ""
        self.saved_count: int = 0
        self.edited_pending: bool = False
        self.edit_count: int = 0

    def save(
        self,
        messages: list[dict[str, Any]],
        *,
        mark_good: bool = False,
        snapshot_turn: int | None = None,
    ) -> None:
        raw = (json.dumps(messages, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        _atomic_write(self.path, raw)
        self.saved_sha = _sha256(raw)
        self.saved_count = len(messages)
        if mark_good:
            _atomic_write(self.last_good_path, raw)
            self.edited_pending = False
        if snapshot_turn is not None:
            snap = self.snapshots_dir / f"turn_{snapshot_turn:04d}.json"
            _atomic_write(snap, raw)

    def save_last_good(self, messages: list[dict[str, Any]]) -> None:
        """Persist a known-valid fallback snapshot without modifying transcript.json."""
        raw = (json.dumps(messages, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        _atomic_write(self.last_good_path, raw)

    def adopt_if_edited(
        self,
        current_messages: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], TranscriptEditEvent | None]:
        """Check whether transcript.json changed on disk; adopt or report validation error."""
        if not self.path.is_file():
            return current_messages, None
        raw = self.path.read_bytes()
        disk_sha = _sha256(raw)
        if disk_sha == self.saved_sha:
            return current_messages, None

        before = self.saved_count
        tail = current_messages[self.saved_count :] if len(current_messages) >= self.saved_count else []

        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            note = (
                f"[harness] transcript.json was edited but failed to parse ({exc}); "
                "kept previous transcript."
            )
            self.save(current_messages, mark_good=False)
            return current_messages, TranscriptEditEvent(
                status="invalid",
                items_before=before,
                items_after=len(current_messages),
                error=str(exc),
                note=note,
            )

        validation_err = validate_native_transcript(self.provider, parsed)
        if validation_err is not None:
            note = (
                f"[harness] transcript.json was edited but failed validation ({validation_err}); "
                "kept previous transcript."
            )
            self.save(current_messages, mark_good=False)
            return current_messages, TranscriptEditEvent(
                status="invalid",
                items_before=before,
                items_after=len(current_messages),
                error=validation_err,
                note=note,
            )

        merged = list(parsed) + list(tail)
        self.edit_count += 1
        self.edited_pending = True
        self.save(merged, mark_good=False)
        kept_msg = f", preserved {len(tail)} in-flight turn item(s)" if tail else ""
        note = (
            f"[harness] adopted edited transcript.json ({before} -> {len(parsed)} items{kept_msg})."
        )
        return merged, TranscriptEditEvent(
            status="adopted",
            items_before=before,
            items_after=len(parsed),
            tail_kept=len(tail),
            note=note,
        )

    def revert_to_last_good(self) -> list[dict[str, Any]] | None:
        """Restore the most recent API-accepted transcript."""
        if not self.last_good_path.is_file():
            return None
        try:
            data = json.loads(self.last_good_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, list):
            return None
        self.edited_pending = False
        self.save(data, mark_good=False)
        return data
