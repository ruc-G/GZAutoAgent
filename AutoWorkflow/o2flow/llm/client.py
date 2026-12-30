"""Async LLM client supporting Sub2API (OpenAI-compatible Chat) and ChatGPT OAuth (Responses API).

Handles concurrency throttling, automatic exponential backoff retries, proxy bypass for
Sub2API, reasoning-model content fallback, and per-call token/USD cost accounting.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

# Reference pricing (USD per 1M tokens: input, cached_input, output)
PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-6.3-astra": (8.00, 0.40, 40.00),
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "deepseek-v4-pro": (0.66, 0.022, 1.98),
    "deepseek-flash": (0.15, 0.003, 0.60),
    "glm-5.4": (0.50, 0.05, 1.50),
    "glm-5.3": (0.40, 0.04, 1.20),
    "glm-5.3-flash": (0.05, 0.005, 0.15),
    "glm-5.3-flashx": (0.05, 0.005, 0.15),
}


def estimate_cost_usd(model: str, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    low = (model or "").lower().strip()
    rates = PRICING_PER_1M.get(low)
    if rates is None:
        for k in sorted(PRICING_PER_1M.keys(), key=len, reverse=True):
            if low.startswith(k) or low.endswith("-" + k):
                rates = PRICING_PER_1M[k]
                break
    if not rates:
        return 0.0
    r_in, r_cached, r_out = rates
    uncached = max(0, int(input_tokens) - int(cached_tokens))
    return round((uncached * r_in + int(cached_tokens) * r_cached + int(output_tokens) * r_out) / 1_000_000.0, 8)


@dataclass
class LLMConfig:
    model: str
    provider: str = "openai-chat"  # "openai-chat" | "openai-responses"
    api_base: str = "https://sub2api.xinzhu-ai.com.cn/v1"
    auth: str = "api_key"  # "api_key" | "chatgpt"
    api_key_env: str = "DEEPSEEK_API_KEY"
    api_key_file: str = "~/.freehand/sub2api.key"
    temperature: float | None = 0.0
    max_tokens: int = 2048
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    timeout_s: float = 120.0
    max_concurrency: int = 16
    max_retries: int = 4


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    raw_reasoning: str = ""


class UsageTracker:
    """Thread- and coroutine-safe cumulative LLM usage tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: int = 0
        self.input_tokens: int = 0
        self.cached_tokens: int = 0
        self.output_tokens: int = 0
        self.reasoning_tokens: int = 0
        self.cost_usd: float = 0.0
        self.latency_s: float = 0.0

    def record(self, resp: LLMResponse) -> None:
        with self._lock:
            self.calls += 1
            self.input_tokens += resp.input_tokens
            self.cached_tokens += resp.cached_tokens
            self.output_tokens += resp.output_tokens
            self.reasoning_tokens += resp.reasoning_tokens
            self.cost_usd += resp.cost_usd
            self.latency_s += resp.latency_s

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "input_tokens": self.input_tokens,
                "cached_tokens": self.cached_tokens,
                "output_tokens": self.output_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "cost_usd": round(self.cost_usd, 6),
                "latency_s": round(self.latency_s, 3),
            }


class LLMClient:
    """Async LLM client with pooled HTTP connections and cost tracking."""

    def __init__(self, cfg: LLMConfig, tracker: UsageTracker | None = None) -> None:
        self.cfg = cfg
        self.tracker = tracker or UsageTracker()
        self._sem: asyncio.Semaphore | None = None
        self._session: aiohttp.ClientSession | None = None
        self._session_loop: asyncio.AbstractEventLoop | None = None
        self._oauth_store: Any = None

    def _get_api_key(self) -> str:
        if self.cfg.auth == "chatgpt":
            return self._get_chatgpt_oauth_token()
        for env_name in (self.cfg.api_key_env, "DEEPSEEK_API_KEY", "SUB2API_API_KEY", "OPENAI_API_KEY"):
            if env_name:
                v = os.environ.get(env_name, "").strip()
                if v:
                    return v
        if self.cfg.api_key_file:
            p = Path(self.cfg.api_key_file).expanduser()
            if p.is_file():
                v = p.read_text(encoding="utf-8").strip()
                if v:
                    return v
        raise RuntimeError(
            f"Missing API key for model={self.cfg.model}. "
            f"Set {self.cfg.api_key_env} or create {self.cfg.api_key_file}."
        )

    def _get_chatgpt_oauth_token(self) -> str:
        if self._oauth_store is None:
            for candidate in ("/home/coder/FreehandZhutai/runtime", str(Path(__file__).resolve().parents[3] / "FreehandZhutai" / "runtime")):
                if Path(candidate).is_dir() and candidate not in sys.path:
                    sys.path.insert(0, candidate)
            import auth as _fh_auth  # type: ignore
            self._oauth_store = _fh_auth.Store()
        return str(self._oauth_store.access_token())

    def _ensure_session(self) -> tuple[aiohttp.ClientSession, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        if self._session is None or self._session.closed or self._session_loop is not loop:
            timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_s)
            connector = aiohttp.TCPConnector(limit=max(32, self.cfg.max_concurrency * 2), ssl=False)
            # trust_env=False for sub2api direct bypass; True if user explicitly configures proxy for openai.com
            trust_env = "sub2api.xinzhu-ai.com.cn" not in self.cfg.api_base
            self._session = aiohttp.ClientSession(timeout=timeout, connector=connector, trust_env=trust_env)
            self._sem = asyncio.Semaphore(self.cfg.max_concurrency)
            self._session_loop = loop
        assert self._sem is not None
        return self._session, self._sem

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        session, sem = self._ensure_session()
        temp = self.cfg.temperature if temperature is None else temperature
        mtok = self.cfg.max_tokens if max_tokens is None else max_tokens
        eff = self.cfg.reasoning_effort if reasoning_effort is None else reasoning_effort

        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            t0 = time.monotonic()
            try:
                async with sem:
                    if self.cfg.provider == "openai-responses":
                        resp = await self._call_responses(session, prompt, system, mtok, json_mode, eff)
                    else:
                        resp = await self._call_chat(session, prompt, system, temp, mtok, json_mode, eff)
                resp.latency_s = round(time.monotonic() - t0, 3)
                self.tracker.record(resp)
                return resp
            except Exception as exc:
                last_err = exc
                if attempt >= self.cfg.max_retries:
                    break
                is_429 = "429" in str(exc) or "rate_limit" in str(exc).lower() or "concurrency" in str(exc).lower()
                base = 2.0 if is_429 else 1.0
                sleep_s = min(30.0, base * (1.7 ** attempt) + (0.37 * ((attempt + 1) % 5)))
                await asyncio.sleep(sleep_s)
        raise RuntimeError(f"LLM call failed after {self.cfg.max_retries + 1} attempts ({self.cfg.model}): {last_err}")

    async def _call_chat(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        system: str | None,
        temperature: float | None,
        max_tokens: int,
        json_mode: bool,
        reasoning_effort: str | None,
    ) -> LLMResponse:
        key = self._get_api_key()
        url = self.cfg.api_base.rstrip("/") + "/chat/completions"
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "max_tokens": int(max_tokens),
        }
        if temperature is not None:
            body["temperature"] = float(temperature)
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            body["reasoning_effort"] = reasoning_effort
        if self.cfg.extra_body:
            body.update(self.cfg.extra_body)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "O2Flow/0.1",
        }
        async with session.post(url, json=body, headers=headers) as r:
            raw_text = await r.text()
            if r.status >= 400:
                raise RuntimeError(f"HTTP {r.status}: {raw_text[:400]}")
            data = json.loads(raw_text)

        if data.get("error"):
            raise RuntimeError(f"API error: {data['error']}")
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        finish_reason = str(choice.get("finish_reason") or "")
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        if not content and reasoning:
            if finish_reason == "length":
                raise RuntimeError(
                    f"Model exhausted max_tokens={max_tokens} during reasoning with empty content."
                )
            content = reasoning

        u = data.get("usage") or {}
        in_tok = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
        out_tok = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
        cached_tok = int(
            (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            or u.get("prompt_cache_hit_tokens")
            or 0
        )
        reason_tok = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        cost = estimate_cost_usd(self.cfg.model, in_tok, cached_tok, out_tok)
        return LLMResponse(
            text=content,
            model=self.cfg.model,
            input_tokens=in_tok,
            cached_tokens=cached_tok,
            output_tokens=out_tok,
            reasoning_tokens=reason_tok,
            cost_usd=cost,
            raw_reasoning=reasoning,
        )

    async def _call_responses(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        system: str | None,
        max_tokens: int,
        json_mode: bool,
        reasoning_effort: str | None,
    ) -> LLMResponse:
        token = self._get_api_key()
        url = self.cfg.api_base.rstrip("/") + "/responses"
        plan = self.cfg.auth == "chatgpt"
        instructions = system or "You are a precise problem-solving assistant."
        if json_mode and "json" not in instructions.lower():
            instructions += " Return valid JSON only."
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "instructions": instructions,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
            "store": False,
            "stream": plan,
        }
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}
        if not plan and max_tokens:
            body["max_output_tokens"] = int(max_tokens)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "freehand",
        }
        async with session.post(url, json=body, headers=headers) as r:
            if r.status >= 400:
                err_txt = await r.text()
                raise RuntimeError(f"HTTP {r.status}: {err_txt[:400]}")
            if not plan:
                data = await r.json()
            else:
                data = {}
                chunks: list[str] = []
                async for raw_line in r.content:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    t = ev.get("type", "")
                    if t == "response.output_text.delta" and ev.get("delta"):
                        chunks.append(str(ev["delta"]))
                    elif t in ("response.completed", "response.incomplete"):
                        data = ev.get("response") or {}
                        break
                    elif t in ("response.failed", "error"):
                        raise RuntimeError(f"Responses stream error: {payload[:300]}")
                if chunks and not data.get("output_text"):
                    data["output_text"] = "".join(chunks)

        text_parts: list[str] = []
        for item in data.get("output") or []:
            if isinstance(item, dict) and item.get("type") == "message":
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("type") in ("output_text", "text") and c.get("text"):
                        text_parts.append(str(c["text"]))
        text = "".join(text_parts).strip() or str(data.get("output_text") or "").strip()
        u = data.get("usage") or {}
        in_tok = int(u.get("input_tokens") or 0)
        out_tok = int(u.get("output_tokens") or 0)
        cached_tok = int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        reason_tok = int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        cost = estimate_cost_usd(self.cfg.model, in_tok, cached_tok, out_tok)
        return LLMResponse(
            text=text,
            model=self.cfg.model,
            input_tokens=in_tok,
            cached_tokens=cached_tok,
            output_tokens=out_tok,
            reasoning_tokens=reason_tok,
            cost_usd=cost,
        )
