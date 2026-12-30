"""Configuration, provider defaults, and token pricing table (stdlib only)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1,000,000 tokens."""

    input_per_m: float
    cached_input_per_m: float
    cache_write_per_m: float
    output_per_m: float

    def cost_usd(
        self,
        *,
        input_tokens: int,
        cached_input_tokens: int,
        cache_write_tokens: int,
        output_tokens: int,
    ) -> float:
        uncached = max(0, input_tokens - cached_input_tokens - cache_write_tokens)
        return (
            uncached * self.input_per_m
            + cached_input_tokens * self.cached_input_per_m
            + cache_write_tokens * self.cache_write_per_m
            + output_tokens * self.output_per_m
        ) / 1_000_000.0


DEFAULT_PRICING: list[tuple[str, ModelPricing]] = [
    # OpenAI
    ("gpt-6-astra", ModelPricing(10.0, 1.0, 12.5, 50.0)),
    ("gpt-5", ModelPricing(2.5, 0.25, 2.5, 15.0)),
    ("gpt-4.1-mini", ModelPricing(0.40, 0.10, 0.40, 1.60)),
    ("gpt-4.1", ModelPricing(2.00, 0.50, 2.00, 8.00)),
    ("gpt-4o-mini", ModelPricing(0.15, 0.075, 0.15, 0.60)),
    ("gpt-4o", ModelPricing(2.50, 1.25, 2.50, 10.00)),
    ("o3", ModelPricing(2.00, 0.50, 2.00, 8.00)),
    ("o4-mini", ModelPricing(1.10, 0.275, 1.10, 4.40)),
    # Anthropic
    ("claude-opus-5", ModelPricing(4.0, 0.20, 5.0, 20.0)),
    ("claude-opus-4", ModelPricing(15.0, 1.50, 18.75, 75.0)),
    ("claude-sonnet-5", ModelPricing(3.0, 0.30, 3.75, 15.0)),
    ("claude-sonnet-4", ModelPricing(3.0, 0.30, 3.75, 15.0)),
    ("claude-haiku", ModelPricing(0.80, 0.08, 1.00, 4.00)),
    # Google Gemini
    ("gemini-4", ModelPricing(4.0, 0.20, 4.0, 20.0)),
    ("gemini-2.5-pro", ModelPricing(1.25, 0.31, 1.25, 10.0)),
    ("gemini-2.5-flash", ModelPricing(0.15, 0.0375, 0.15, 0.60)),
    # DeepSeek / GLM
    ("deepseek-reasoner", ModelPricing(0.55, 0.14, 0.55, 2.19)),
    ("deepseek-chat", ModelPricing(0.27, 0.07, 0.27, 1.10)),
    ("deepseek-flash", ModelPricing(0.20, 0.05, 0.20, 0.80)),
    ("deepseek", ModelPricing(0.55, 0.14, 0.55, 2.19)),
    ("glm-5.3-flash", ModelPricing(0.15, 0.0375, 0.15, 0.60)),
    ("glm-5", ModelPricing(0.50, 0.10, 0.50, 2.00)),
]


def resolve_pricing(model: str) -> ModelPricing | None:
    """Match pricing from env overrides or built-in prefix table."""
    env_in = os.environ.get("BTLS_PRICE_IN")
    env_out = os.environ.get("BTLS_PRICE_OUT")
    if env_in is not None and env_out is not None:
        p_in = float(env_in)
        p_out = float(env_out)
        p_cached = float(os.environ.get("BTLS_PRICE_CACHED", str(p_in * 0.25)))
        p_write = float(os.environ.get("BTLS_PRICE_CACHE_WRITE", str(p_in)))
        return ModelPricing(p_in, p_cached, p_write, p_out)

    low = model.lower().strip()
    if "/" in low:
        low = low.rsplit("/", 1)[-1]
    for prefix, pricing in DEFAULT_PRICING:
        if low.startswith(prefix):
            return pricing
    return None


PROVIDER_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "openai_responses": ("BTLS_API_KEY", "OPENAI_API_KEY"),
    "openai_chat": ("BTLS_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY"),
    "anthropic": ("BTLS_API_KEY", "ANTHROPIC_API_KEY"),
    "gemini": ("BTLS_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
}

PROVIDER_DEFAULT_BASE: dict[str, str] = {
    "openai_responses": "https://api.openai.com/v1",
    "openai_chat": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}


def infer_provider(model: str, explicit: str | None = None) -> str:
    """Infer native wire protocol from explicit flag, env, or model name."""
    if explicit:
        return explicit
    env_provider = os.environ.get("BTLS_PROVIDER")
    if env_provider:
        return env_provider
    low = model.lower()
    if low.startswith("claude"):
        return "anthropic"
    if low.startswith("gemini"):
        return "gemini"
    if low.startswith(("gpt-6", "gpt-5", "o3", "o4")):
        return "openai_responses"
    return "openai_chat"


def resolve_api_key(provider: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    for env_name in PROVIDER_ENV_KEYS.get(provider, ("BTLS_API_KEY",)):
        val = os.environ.get(env_name)
        if val:
            return val
    return ""


def resolve_api_base(provider: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit.rstrip("/")
    env_base = os.environ.get("BTLS_API_BASE")
    if env_base:
        return env_base.rstrip("/")
    if provider in ("openai_chat", "openai_responses") and os.environ.get("OPENAI_BASE_URL"):
        return os.environ["OPENAI_BASE_URL"].rstrip("/")
    if provider == "anthropic" and os.environ.get("ANTHROPIC_BASE_URL"):
        return os.environ["ANTHROPIC_BASE_URL"].rstrip("/")
    return PROVIDER_DEFAULT_BASE.get(provider, "https://api.openai.com/v1")


@dataclass
class RunConfig:
    """Host boundaries and runtime configuration for a single agent run."""

    model: str
    provider: str
    api_base: str
    api_key: str
    workdir: Path
    session_dir: Path
    tree_dir: Path
    run_id: str
    parent_run_id: str | None = None
    name: str | None = None
    task_id: str | None = None
    depth: int = 0
    max_depth: int = 3
    max_turns: int = 200
    max_cost_usd: float | None = None
    tree_max_cost_usd: float | None = None
    max_time_s: float | None = None
    deadline_ts: float | None = None
    default_cmd_timeout_s: int = 120
    max_cmd_timeout_s: int = 86400
    max_output_chars: int = 32_000
    max_tokens: int = 16_384
    reasoning_effort: str | None = None
    request_timeout_s: int = 120
    stream: bool = True
    tool_sources: list[str] = field(default_factory=list)
    store_dir: Path | None = None
    traces_store_dir: Path | None = None  # Read-only TraceArchive access (e.g., for Librarian without auto-recording)
    tools_dir: Path | None = None
    verify_cmd: str | None = None  # Host-only deterministic verifier (NEVER exposed to agent env/meta)
    verify_timeout_s: int = 180
    auto_record: bool = True
    max_snapshots: int = 32
    auto_maintain_every: int = 0
    auto_maintain_model: str | None = None
    auto_maintain_python: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    system_prompt_override: str | None = None
    quiet: bool = False

    def effective_tools_dir(self) -> Path | None:
        if self.tools_dir is not None:
            return self.tools_dir
        if self.store_dir is not None:
            return self.store_dir / "tools"
        return None

    def to_metadata(self) -> dict[str, Any]:
        """Serialize non-secret metadata (intentionally omits api_key and verify_cmd)."""
        tdir = self.effective_tools_dir()
        return {
            "model": self.model,
            "provider": self.provider,
            "api_base": self.api_base,
            "workdir": str(self.workdir),
            "session_dir": str(self.session_dir),
            "tree_dir": str(self.tree_dir),
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "name": self.name,
            "task_id": self.task_id,
            "depth": self.depth,
            "max_depth": self.max_depth,
            "max_turns": self.max_turns,
            "max_cost_usd": self.max_cost_usd,
            "tree_max_cost_usd": self.tree_max_cost_usd,
            "max_time_s": self.max_time_s,
            "deadline_ts": self.deadline_ts,
            "default_cmd_timeout_s": self.default_cmd_timeout_s,
            "reasoning_effort": self.reasoning_effort,
            "stream": self.stream,
            "tool_sources": list(self.tool_sources),
            "store_dir": str(self.store_dir) if self.store_dir else None,
            "tools_dir": str(tdir) if tdir else None,
            "has_verifier": bool(self.verify_cmd),
        }
