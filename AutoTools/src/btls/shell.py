"""Self-timed bash execution primitive with process-group cleanup and output spill."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BashResult:
    command: str
    exit_code: int
    output: str
    timed_out: bool
    timeout_s: int
    duration_s: float
    truncated: bool = False
    full_output_path: str | None = None

    def format_for_model(self) -> str:
        header = f"[exit {self.exit_code} | {self.duration_s:.1f}s"
        if self.timed_out:
            header += f" | TIMED OUT after {self.timeout_s}s"
        header += "]"
        body = self.output
        if not body:
            return f"{header}\n(no output)"
        return f"{header}\n{body}"


def truncate_middle(text: str, limit: int, full_path: Path | None = None) -> tuple[str, bool]:
    """Preserve head and tail of oversized tool output while pointing to full spill file."""
    if len(text) <= limit:
        return text, False
    head_n = limit // 2
    tail_n = limit - head_n
    omitted = len(text) - head_n - tail_n
    hint = f" Full output saved to {full_path}." if full_path else ""
    marker = f"\n\n... [{omitted} chars omitted.{hint}] ...\n\n"
    return text[:head_n] + marker + text[-tail_n:], True


class ShellExecutor:
    """Single Turing-complete action primitive: `bash -lc` with model-controlled timeouts."""

    def __init__(
        self,
        *,
        workdir: Path,
        session_dir: Path,
        env: dict[str, str],
        default_timeout_s: int = 120,
        max_timeout_s: int = 86400,
        max_output_chars: int = 32_000,
        deadline_ts: float | None = None,
    ) -> None:
        self.workdir = workdir
        self.session_dir = session_dir
        self.env = env
        self.default_timeout_s = default_timeout_s
        self.max_timeout_s = max_timeout_s
        self.max_output_chars = max_output_chars
        self.deadline_ts = deadline_ts
        self._cmd_seq = 0
        self._outputs_dir = self.session_dir / "outputs"

    def _resolve_timeout(self, requested: int | None) -> int:
        if requested is None:
            t = self.default_timeout_s
        else:
            try:
                t = int(requested)
            except (TypeError, ValueError):
                t = self.default_timeout_s
        t = max(1, min(t, self.max_timeout_s))
        if self.deadline_ts is not None:
            remaining = int(self.deadline_ts - time.time())
            t = max(1, min(t, max(1, remaining)))
        return t

    def run(self, command: str, timeout_s: int | None = None) -> BashResult:
        self._cmd_seq += 1
        eff_timeout = self._resolve_timeout(timeout_s)
        started = time.monotonic()
        timed_out = False

        eff_cmd = command
        if self.env.get("BTLS_PREPEND_PATH"):
            eff_cmd = f'export PATH="$BTLS_PREPEND_PATH:$PATH"\n{command}'
        proc = subprocess.Popen(
            ["bash", "-lc", eff_cmd],
            cwd=str(self.workdir),
            env=self.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        raw_bytes = b""
        try:
            out, _ = proc.communicate(timeout=eff_timeout)
            raw_bytes = out or b""
            exit_code = proc.returncode if proc.returncode is not None else 0
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            partial = exc.output if isinstance(exc.output, bytes) else (
                exc.output.encode("utf-8", errors="replace") if isinstance(exc.output, str) else b""
            )
            self._kill_process_group(proc)
            try:
                rest, _ = proc.communicate(timeout=3)
            except subprocess.TimeoutExpired:
                rest = b""
            raw_bytes = partial + (rest or b"")
            exit_code = 124

        duration_s = time.monotonic() - started
        text = raw_bytes.decode("utf-8", errors="replace")

        full_path: Path | None = None
        if len(text) > self.max_output_chars:
            self._outputs_dir.mkdir(parents=True, exist_ok=True)
            full_path = self._outputs_dir / f"cmd_{self._cmd_seq:04d}.log"
            full_path.write_text(text, encoding="utf-8")
        display, truncated = truncate_middle(text, self.max_output_chars, full_path)

        return BashResult(
            command=command,
            exit_code=exit_code,
            output=display,
            timed_out=timed_out,
            timeout_s=eff_timeout,
            duration_s=duration_s,
            truncated=truncated,
            full_output_path=str(full_path) if full_path else None,
        )

    @staticmethod
    def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
        try:
            pgid = os.getpgid(proc.pid)
        except ProcessLookupError:
            return
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return
            time.sleep(0.05)
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
