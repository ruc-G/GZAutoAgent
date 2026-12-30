"""Tests for self-timed bash shell execution, process-group kill, and output spill."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from btls.shell import ShellExecutor


class TestShellExecutor(unittest.TestCase):
    def test_basic_command_and_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sh = ShellExecutor(workdir=p, session_dir=p / "sess", env=dict(os.environ))
            ok = sh.run("echo hello-btls")
            self.assertEqual(ok.exit_code, 0)
            self.assertFalse(ok.timed_out)
            self.assertIn("hello-btls", ok.output)

            fail = sh.run("echo oops >&2; exit 7")
            self.assertEqual(fail.exit_code, 7)
            self.assertIn("oops", fail.output)

    def test_timeout_kills_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            pid_file = p / "child.pid"
            sh = ShellExecutor(workdir=p, session_dir=p / "sess", env=dict(os.environ))
            t0 = time.monotonic()
            res = sh.run(f"sleep 30 & echo $! > {pid_file}; wait", timeout_s=1)
            elapsed = time.monotonic() - t0
            self.assertTrue(res.timed_out)
            self.assertEqual(res.exit_code, 124)
            self.assertLess(elapsed, 6.0)
            # Background child in the same process group must also be terminated
            child_pid = int(pid_file.read_text(encoding="utf-8").strip())
            time.sleep(0.1)
            with self.assertRaises(ProcessLookupError):
                os.kill(child_pid, 0)

    def test_large_output_spills_to_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sh = ShellExecutor(
                workdir=p,
                session_dir=p / "sess",
                env=dict(os.environ),
                max_output_chars=500,
            )
            res = sh.run("python3 -c 'print(\"A\"*400 + \"MIDDLE\" + \"Z\"*400)'")
            self.assertEqual(res.exit_code, 0)
            self.assertTrue(res.truncated)
            self.assertIsNotNone(res.full_output_path)
            full_text = Path(res.full_output_path).read_text(encoding="utf-8")
            self.assertIn("MIDDLE", full_text)
            self.assertIn("chars omitted", res.output)
            self.assertIn(res.full_output_path, res.output)


if __name__ == "__main__":
    unittest.main()
