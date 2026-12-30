"""Harbor adapter: runs pure-stdlib `btls` directly inside the benchmark container.

Usage:
    harbor run -d terminal-bench-sample@2.0 \
        --agent-import-path btls.integrations.harbor:BtlsAgent \
        -m openai/deepseek-flash \
        --ak provider=openai_chat \
        --ak api_base=https://api.openai.com/v1

The host stages `src/btls/` (stdlib-only Python, zero dependencies) into the container,
starts `python3 -m btls run`, polls `tree/ledger.json` for Harbor's token/cost context,
and downloads the complete `btls_tree/` back into the trial's `agent/` directory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

try:
    from harbor.agents.base import BaseAgent
    from harbor.environments.base import BaseEnvironment
    from harbor.models.agent.context import AgentContext
except ImportError as exc:
    raise ImportError(
        "btls Harbor adapter requires `harbor` (Python 3.12+): `uv pip install harbor`"
    ) from exc

import btls

log = logging.getLogger("btls.harbor")
PKG_DIR = Path(__file__).resolve().parents[1]


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


class BtlsAgent(BaseAgent):
    """Harbor BaseAgent adapter for `btls` (Freehand-inspired self-orchestrating harness)."""

    SUPPORTS_ATIF = False

    _PY_BOOTSTRAP = (
        "command -v python3 >/dev/null 2>&1 || { "
        "if command -v apt-get >/dev/null 2>&1; then export DEBIAN_FRONTEND=noninteractive; "
        "apt-get update -qq && apt-get install -y -qq --no-install-recommends python3; "
        "elif command -v apk >/dev/null 2>&1; then apk add --no-cache python3; "
        "elif command -v microdnf >/dev/null 2>&1; then microdnf install -y python3; "
        "elif command -v dnf >/dev/null 2>&1; then dnf install -y python3; "
        "elif command -v yum >/dev/null 2>&1; then yum install -y python3; "
        "elif command -v zypper >/dev/null 2>&1; then zypper -n install python3; "
        "fi; }"
    )

    _ROOT_CANDIDATES = ("/btls", "$HOME/.btls/session", "/tmp/.btls_session", "/var/tmp/.btls_session")

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        logger: logging.Logger | None = None,
        mcp_servers: Any = None,
        skills_dir: str | None = None,
        *args: Any,
        extra_env: dict[str, str] | None = None,
        load_trajectory: Any = None,
        environment_logs_dir: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            logs_dir,
            model_name,
            logger,
            mcp_servers,
            skills_dir,
            *args,
            extra_env=extra_env,
            load_trajectory=load_trajectory,
            environment_logs_dir=environment_logs_dir,
        )
        self.overrides: dict[str, Any] = dict(kwargs)
        self.root = str(self.overrides.pop("session_root", "/btls"))
        self._user = "root"
        self._context: AgentContext | None = None
        self._t0 = 0.0

    @staticmethod
    def name() -> str:
        return "btls"

    def version(self) -> str | None:
        return btls.__version__

    def _resolve_model(self) -> str:
        raw = str(self.overrides.get("model") or self.model_name or "deepseek-flash")
        if "/" in raw:
            return raw.split("/", 1)[-1]
        return raw

    def _resolve_provider(self) -> str:
        if self.overrides.get("provider"):
            return str(self.overrides["provider"])
        return "openai_chat"

    def _resolve_api_base(self) -> str:
        return str(
            self.overrides.get("api_base")
            or os.environ.get("BTLS_API_BASE")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        )

    def _resolve_api_key(self) -> str:
        for k in ("BTLS_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
            val = (self._extra_env or {}).get(k) if hasattr(self, "_extra_env") else None
            if val:
                return val
            val2 = os.environ.get(k)
            if val2:
                return val2
        return ""

    async def _pick_root(self, environment: BaseEnvironment) -> None:
        cands = [self.root, *(c for c in self._ROOT_CANDIDATES if c != self.root)]
        probe = "; ".join(
            f'r="{c}"; mkdir -p "$r/src" "$r/tree" 2>/dev/null && '
            'touch "$r/.w" 2>/dev/null && { rm -f "$r/.w"; echo "$r"; exit 0; }'
            for c in cands
        )
        r = await environment.exec(f"sh -c {shlex.quote(probe)}")
        chosen = (r.stdout or "").strip().splitlines()
        if chosen:
            self.root = chosen[-1].strip()

    async def setup(self, environment: BaseEnvironment) -> None:
        r = await environment.exec("id -un 2>/dev/null || echo root")
        if r.return_code == 0 and (r.stdout or "").strip():
            self._user = r.stdout.strip().splitlines()[-1]
        await self._pick_root(environment)
        py = await environment.exec(f"sh -c {shlex.quote(self._PY_BOOTSTRAP)} 2>&1")
        if py.return_code != 0:
            raise RuntimeError(f"btls: python3 unavailable in container: {(py.stdout or '')[-500:]}")

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        self._context = context
        self._t0 = time.time()

        model = self._resolve_model()
        provider = self._resolve_provider()
        api_base = self._resolve_api_base()
        api_key = self._resolve_api_key()
        max_turns = int(self.overrides.get("max_turns", 200))
        max_depth = int(self.overrides.get("max_depth", 2))
        cmd_timeout = int(self.overrides.get("cmd_timeout", 120))
        max_tokens = int(self.overrides.get("max_tokens", 16384))
        effort = self.overrides.get("reasoning_effort")
        max_cost = self.overrides.get("tree_max_cost") or self.overrides.get("max_cost")

        # Determine container workdir (Terminal-Bench uses /app; fallback to pwd)
        wd_res = await environment.exec("pwd")
        workdir = (wd_res.stdout or "/app").strip().splitlines()[-1] or "/app"

        # Stage pure-stdlib src/btls/ (excluding integrations/ so harbor isn't imported in container)
        stage = f"{self.root}.stage"
        with tempfile.TemporaryDirectory(prefix="btls-harbor-") as tmp_s:
            tmp = Path(tmp_s)
            dst_pkg = tmp / "src" / "btls"
            shutil.copytree(
                PKG_DIR,
                dst_pkg,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "integrations"),
            )
            dst_pkg.parent.chmod(0o755)
            for item in dst_pkg.parent.rglob("*"):
                item.chmod(0o755 if item.is_dir() else 0o644)

            task_text = (
                f"<environment>\ncwd: {workdir} (container user: {self._user})\n</environment>\n\n"
                f"{instruction}"
            )
            task_file = tmp / "task.md"
            task_file.write_text(task_text, encoding="utf-8")
            task_file.chmod(0o644)

            ca_src = Path("/etc/ssl/certs/ca-certificates.crt")
            has_ca = ca_src.is_file()
            if has_ca:
                shutil.copy2(ca_src, tmp / "ca-certificates.crt")
                (tmp / "ca-certificates.crt").chmod(0o644)

            await environment.exec(f"rm -rf {shlex.quote(stage)} && mkdir -p {shlex.quote(stage)}")
            await environment.upload_dir(tmp / "src", f"{stage}/src")
            await environment.upload_file(task_file, f"{stage}/task.md")
            if has_ca:
                await environment.upload_file(tmp / "ca-certificates.crt", f"{stage}/ca-certificates.crt")

        q = shlex.quote(self.root)
        st = shlex.quote(stage)
        ca_copy = f"cp {st}/ca-certificates.crt {q}/ca-certificates.crt; " if has_ca else ""
        install_cmd = (
            f"set -e; mkdir -p {q}/src {q}/tree; "
            f"cp -r {st}/src/. {q}/src/; cp {st}/task.md {q}/task.md; "
            f"{ca_copy}"
            f"rm -rf {st} 2>/dev/null || true; chmod -R u+rwX {q}"
        )
        ins = await environment.exec(f"sh -c {shlex.quote(install_cmd)} 2>&1")
        if ins.return_code != 0:
            raise RuntimeError(f"btls: failed staging into {self.root}: {(ins.stdout or '')[-600:]}")

        cli_parts = [
            "python3",
            "-m",
            "btls",
            "run",
            "--provider",
            provider,
            "--api-base",
            api_base,
            "--model",
            model,
            "--cwd",
            workdir,
            "--tree-dir",
            f"{self.root}/tree",
            "--max-turns",
            str(max_turns),
            "--max-depth",
            str(max_depth),
            "--cmd-timeout",
            str(cmd_timeout),
            "--max-tokens",
            str(max_tokens),
            "--prompt-file",
            f"{self.root}/task.md",
        ]
        if effort:
            cli_parts.extend(["--effort", str(effort)])
        if max_cost is not None:
            cli_parts.extend(["--tree-max-cost", str(max_cost)])

        run_cmd = (
            f"PYTHONPATH={shlex.quote(f'{self.root}/src')} "
            + " ".join(shlex.quote(c) for c in cli_parts)
            + f" > {shlex.quote(f'{self.root}/stdout.log')} 2> {shlex.quote(f'{self.root}/stderr.log')}"
        )
        env: dict[str, str] = {}
        if api_key:
            env["BTLS_API_KEY"] = api_key
        if has_ca:
            env["SSL_CERT_FILE"] = f"{self.root}/ca-certificates.crt"

        log.info("btls: model=%s provider=%s api=%s cwd=%s", model, provider, api_base, workdir)
        poller = asyncio.create_task(self._poll_ledger(environment))
        try:
            res = await environment.exec(f"bash -lc {shlex.quote(run_cmd)}", cwd=workdir, env=env)
            log.info("btls: exited %s", res.return_code)
        finally:
            poller.cancel()
            try:
                await poller
            except (asyncio.CancelledError, Exception):
                pass
            try:
                await self._refresh(environment)
                await environment.download_dir(f"{self.root}/tree", self.logs_dir / "btls_tree")
                for lf in ("stdout.log", "stderr.log"):
                    try:
                        await environment.download_file(f"{self.root}/{lf}", self.logs_dir / lf)
                    except Exception:
                        pass
            except Exception:
                log.warning("btls: failed downloading logs/tree", exc_info=True)

    async def _poll_ledger(self, environment: BaseEnvironment) -> None:
        while True:
            await asyncio.sleep(30)
            try:
                await self._refresh(environment)
            except Exception:
                log.debug("btls: ledger poll failed", exc_info=True)

    async def _refresh(self, environment: BaseEnvironment) -> None:
        r = await environment.exec(f"cat {shlex.quote(f'{self.root}/tree/ledger.json')} 2>/dev/null")
        if r.return_code != 0 or not (r.stdout or "").strip():
            return
        data = json.loads(r.stdout)
        runs = data.get("runs") or {}
        if not isinstance(runs, dict):
            return
        ctx = self._context
        if ctx is None:
            return
        llm_ops = data.get("llm_ops") or {}
        tool_calls = data.get("tool_calls") or {}
        tot_in = sum(int(v.get("input_tokens") or 0) for v in runs.values()) + int(llm_ops.get("input_tokens") or 0)
        tot_cac = sum(int(v.get("cached_input_tokens") or 0) for v in runs.values()) + int(
            llm_ops.get("cached_input_tokens") or 0
        )
        tot_out = sum(int(v.get("output_tokens") or 0) for v in runs.values()) + int(llm_ops.get("output_tokens") or 0)
        tot_cost = sum(float(v.get("cost_usd") or 0.0) for v in runs.values()) + float(llm_ops.get("cost_usd") or 0.0)
        tot_turns = sum(int(v.get("turns") or 0) for v in runs.values())
        tot_edits = sum(int(v.get("transcript_edits") or 0) for v in runs.values())
        ctx.n_input_tokens = tot_in
        ctx.n_cache_tokens = tot_cac
        ctx.n_output_tokens = tot_out
        ctx.cost_usd = round(tot_cost, 6)
        ctx.metadata = {
            "harness": "btls",
            "version": btls.__version__,
            "total_runs": len(runs),
            "turns": tot_turns,
            "transcript_edits": tot_edits,
            "llm_ops_count": int(llm_ops.get("count") or 0),
            "llm_ops_cost_usd": round(float(llm_ops.get("cost_usd") or 0.0), 6),
            "tool_calls_count": int(tool_calls.get("count") or 0),
            "run_elapsed_s": round(time.time() - self._t0, 1),
            "runs": {
                k: {
                    "status": v.get("status"),
                    "turns": v.get("turns"),
                    "cost_usd": v.get("cost_usd"),
                    "edits": v.get("transcript_edits"),
                }
                for k, v in runs.items()
            },
        }
