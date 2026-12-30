"""Stdlib-only native LLM provider adapters with SSE streaming & stateless operator support.

Supported wire protocols:
  - openai_responses  (OpenAI /v1/responses)
  - openai_chat       (OpenAI / DeepSeek / OpenRouter / vLLM /v1/chat/completions)
  - anthropic         (Anthropic /v1/messages)
  - gemini            (Google Gemini /models/{model}:generateContent / streamGenerateContent)
"""

from __future__ import annotations

import http.client
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None
    raw_arguments: str = ""
    parse_error: str | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ModelResponse:
    assistant_items: list[dict[str, Any]]
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop_reason: str = ""


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str = "",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.retryable = retryable

    def rejects_transcript(self) -> bool:
        """True when HTTP 400/422 likely indicates an invalid edited transcript."""
        return self.status_code in (400, 422)


def _parse_json_args(raw: Any) -> tuple[dict[str, Any] | None, str, str | None]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False), None
    raw_str = "" if raw is None else str(raw)
    if not raw_str.strip():
        return {}, raw_str, None
    try:
        parsed = json.loads(raw_str)
    except Exception as exc:
        return None, raw_str, f"invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, raw_str, f"arguments must be a JSON object, got {type(parsed).__name__}"
    return parsed, raw_str, None


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def _extract_error_summary(body: str) -> str:
    if not body:
        return ""
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err.get("detail") or err)[:300]
            if isinstance(err, str):
                return err[:300]
            if "message" in parsed:
                return str(parsed["message"])[:300]
    except Exception:
        pass
    return body.strip()[:300]


def _compute_backoff(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            val = float(retry_after)
            if 0 < val <= 60:
                return val
        except ValueError:
            pass
    base = min(30.0, 1.0 * (2**attempt))
    return base * (0.75 + 0.5 * random.random())


def _iter_sse_events(resp: Any) -> Iterator[tuple[str | None, str]]:
    """Yield (event_name, data_str) tuples from an HTTP response stream."""
    event_name: str | None = None
    data_lines: list[str] = []
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            if data_lines:
                yield event_name, "\n".join(data_lines)
                event_name = None
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            part = line[5:]
            if part.startswith(" "):
                part = part[1:]
            data_lines.append(part)
    if data_lines:
        yield event_name, "\n".join(data_lines)


def _http_post(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: int = 600,
    max_retries: int = 6,
    expect_sse: bool = False,
) -> tuple[bool, Any]:
    """POST JSON with retry/backoff. Returns (is_sse, events_list_or_json_dict)."""
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "User-Agent": "btls/0.2", **headers}
    if expect_sse:
        req_headers.setdefault("Accept", "text/event-stream, application/json")
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_loopback_url(url)
        else urllib.request.build_opener()
    )

    last_err: ProviderError | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body_bytes, headers=req_headers, method="POST")
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if expect_sse and "text/event-stream" in ctype:
                    events = list(_iter_sse_events(resp))
                    return True, events
                raw = resp.read().decode("utf-8", errors="replace")
                # Some proxies omit Content-Type: text/event-stream even when returning SSE
                if expect_sse and raw.lstrip().startswith(("data:", "event:")):
                    events = list(_iter_sse_events(line.encode("utf-8") for line in raw.splitlines(True)))
                    return True, events
                return False, json.loads(raw)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            retryable = exc.code in (408, 409, 429, 500, 502, 503, 504)
            detail = _extract_error_summary(err_body) or str(exc)
            last_err = ProviderError(
                f"HTTP {exc.code}: {detail}",
                status_code=exc.code,
                body=err_body,
                retryable=retryable,
            )
            if not retryable or attempt >= max_retries:
                raise last_err
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            time.sleep(_compute_backoff(attempt, retry_after))
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = ProviderError(
                f"Network/stream error: {exc}",
                status_code=None,
                body=str(exc),
                retryable=True,
            )
            if attempt >= max_retries:
                raise last_err
            time.sleep(_compute_backoff(attempt, None))

    assert last_err is not None
    raise last_err


def _append_footer(output: str, footer_lines: list[str]) -> str:
    if not footer_lines:
        return output
    suffix = "\n".join(footer_lines)
    if not output:
        return suffix
    return f"{output}\n\n{suffix}"


class ProviderAdapter:
    """Base interface for native provider wire adapters."""

    protocol: str = ""

    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str,
        max_tokens: int = 16_384,
        reasoning_effort: str | None = None,
        request_timeout_s: int = 600,
        stream: bool = True,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.request_timeout_s = request_timeout_s
        self.stream = stream
        self.extra_headers = dict(extra_headers or {})

    def make_user_message(self, text: str) -> dict[str, Any]:
        raise NotImplementedError

    def append_note_message(self, messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
        """Append a harness note while preserving provider role-alternation rules."""
        return [*messages, self.make_user_message(text)]

    def make_tool_result_items(
        self,
        results: list[tuple[ToolCall, str]],
        footer_lines: list[str],
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def call(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_spec: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> ModelResponse:
        raise NotImplementedError

    def _effective_tools(
        self,
        tool_spec: dict[str, Any] | None,
        tools: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        if tools is not None:
            return list(tools)
        if tool_spec is not None:
            return [tool_spec]
        return []


class OpenAIResponsesAdapter(ProviderAdapter):
    protocol = "openai_responses"

    def make_user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "input_text", "text": text}]}

    def make_tool_result_items(
        self,
        results: list[tuple[ToolCall, str]],
        footer_lines: list[str],
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for idx, (tc, out) in enumerate(results):
            content = _append_footer(out, footer_lines) if idx == len(results) - 1 else out
            items.append({"type": "function_call_output", "call_id": tc.id, "output": content})
        return items

    def _parse_response_obj(self, data: dict[str, Any]) -> ModelResponse:
        raw_output = data.get("output") or []
        assistant_items: list[dict[str, Any]] = []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for item in raw_output:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            assistant_items.append(item)
            if itype == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                        t = part.get("text")
                        if isinstance(t, str) and t:
                            text_parts.append(t)
            elif itype == "function_call":
                call_id = str(item.get("call_id") or item.get("id") or f"call_{len(tool_calls)}")
                args, raw_args, perr = _parse_json_args(item.get("arguments"))
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=str(item.get("name") or ""),
                        arguments=args,
                        raw_arguments=raw_args,
                        parse_error=perr,
                    )
                )

        if not text_parts and isinstance(data.get("output_text"), str) and data["output_text"]:
            text_parts.append(data["output_text"])

        usage_d = data.get("usage") or {}
        details = usage_d.get("input_tokens_details") or {}
        usage = Usage(
            input_tokens=int(usage_d.get("input_tokens") or 0),
            cached_input_tokens=int(details.get("cached_tokens") or 0),
            cache_write_tokens=0,
            output_tokens=int(usage_d.get("output_tokens") or 0),
        )
        return ModelResponse(
            assistant_items=assistant_items,
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=str(data.get("status") or ""),
        )

    def _parse_sse(self, events: list[tuple[str | None, str]]) -> ModelResponse:
        final_resp: dict[str, Any] | None = None
        fallback_items: list[dict[str, Any]] = []
        text_deltas: list[str] = []
        for ev_name, data_str in events:
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except Exception:
                continue
            etype = ev.get("type") or ev_name or ""
            if etype in ("response.completed", "response.incomplete", "response.done"):
                if isinstance(ev.get("response"), dict):
                    final_resp = ev["response"]
            elif etype == "response.failed":
                err = (ev.get("response") or {}).get("error") or ev
                raise ProviderError(f"Responses stream failed: {err}", body=data_str, retryable=True)
            elif etype == "response.output_item.done" and isinstance(ev.get("item"), dict):
                fallback_items.append(ev["item"])
            elif etype == "response.output_text.delta" and isinstance(ev.get("delta"), str):
                text_deltas.append(ev["delta"])

        if final_resp is not None:
            return self._parse_response_obj(final_resp)
        return self._parse_response_obj(
            {"output": fallback_items, "output_text": "".join(text_deltas), "status": "completed"}
        )

    def call(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_spec: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> ModelResponse:
        url = f"{self.api_base}/responses"
        headers = {**self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        eff_tools = self._effective_tools(tool_spec, tools)
        payload: dict[str, Any] = {
            "model": self.model,
            "instructions": system_prompt,
            "input": messages,
            "max_output_tokens": self.max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if eff_tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                }
                for t in eff_tools
            ]
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        if json_mode:
            payload["text"] = {"format": {"type": "json_object"}}
        if self.stream:
            payload["stream"] = True

        is_sse, data = _http_post(
            url,
            headers=headers,
            payload=payload,
            timeout_s=self.request_timeout_s,
            expect_sse=self.stream,
        )
        if is_sse:
            return self._parse_sse(data)
        return self._parse_response_obj(data)


class OpenAIChatAdapter(ProviderAdapter):
    protocol = "openai_chat"

    def make_user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": text}

    def make_tool_result_items(
        self,
        results: list[tuple[ToolCall, str]],
        footer_lines: list[str],
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for idx, (tc, out) in enumerate(results):
            content = _append_footer(out, footer_lines) if idx == len(results) - 1 else out
            items.append({"role": "tool", "tool_call_id": tc.id, "content": content})
        return items

    def _parse_json(self, data: dict[str, Any]) -> ModelResponse:
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("Empty choices in chat completion response", body=json.dumps(data))
        choice = choices[0]
        msg = choice.get("message") or {}

        stored_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content")}
        if msg.get("reasoning_content") is not None:
            stored_msg["reasoning_content"] = msg["reasoning_content"]
        raw_tcs = msg.get("tool_calls") or []
        if raw_tcs:
            stored_msg["tool_calls"] = raw_tcs

        tool_calls: list[ToolCall] = []
        for idx, raw_tc in enumerate(raw_tcs):
            fn = raw_tc.get("function") or {}
            args, raw_args, perr = _parse_json_args(fn.get("arguments"))
            tool_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                    raw_arguments=raw_args,
                    parse_error=perr,
                )
            )

        content_val = msg.get("content")
        if isinstance(content_val, str):
            text = content_val.strip()
        elif isinstance(content_val, list):
            text = "\n".join(
                str(p.get("text", ""))
                for p in content_val
                if isinstance(p, dict) and p.get("type") == "text"
            ).strip()
        else:
            text = ""

        usage_d = data.get("usage") or {}
        prompt_details = usage_d.get("prompt_tokens_details") or {}
        cached = int(
            prompt_details.get("cached_tokens")
            or usage_d.get("prompt_cache_hit_tokens")
            or 0
        )
        usage = Usage(
            input_tokens=int(usage_d.get("prompt_tokens") or 0),
            cached_input_tokens=cached,
            cache_write_tokens=0,
            output_tokens=int(usage_d.get("completion_tokens") or 0),
        )
        return ModelResponse(
            assistant_items=[stored_msg],
            text=text,
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=str(choice.get("finish_reason") or ""),
        )

    def _parse_sse(self, events: list[tuple[str | None, str]]) -> ModelResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, Any]] = {}
        finish_reason = ""
        usage_d: dict[str, Any] = {}

        for _, data_str in events:
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except Exception:
                continue
            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                usage_d = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = str(c0["finish_reason"])
            delta = c0.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content_parts.append(delta["content"])
            if isinstance(delta.get("reasoning_content"), str):
                reasoning_parts.append(delta["reasoning_content"])
            for tc_delta in delta.get("tool_calls") or []:
                idx = int(tc_delta.get("index", 0))
                slot = tc_acc.setdefault(
                    idx,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc_delta.get("id"):
                    slot["id"] = str(tc_delta["id"])
                fn = tc_delta.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += str(fn["arguments"])

        content_str: str | None = "".join(content_parts) if content_parts else None
        raw_tcs = [tc_acc[i] for i in sorted(tc_acc)]
        msg: dict[str, Any] = {"role": "assistant", "content": content_str}
        if reasoning_parts:
            msg["reasoning_content"] = "".join(reasoning_parts)
        if raw_tcs:
            msg["tool_calls"] = raw_tcs

        return self._parse_json(
            {
                "choices": [{"message": msg, "finish_reason": finish_reason}],
                "usage": usage_d,
            }
        )

    def call(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_spec: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> ModelResponse:
        url = f"{self.api_base}/chat/completions"
        headers = {**self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        eff_tools = self._effective_tools(tool_spec, tools)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "max_tokens": self.max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if eff_tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in eff_tools
            ]
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.stream:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        try:
            is_sse, data = _http_post(
                url,
                headers=headers,
                payload=payload,
                timeout_s=self.request_timeout_s,
                expect_sse=self.stream,
            )
        except ProviderError as exc:
            # Some older OpenAI-compatible servers reject `stream_options` with 400
            if self.stream and exc.status_code == 400 and "stream_options" in (exc.body or ""):
                payload.pop("stream_options", None)
                is_sse, data = _http_post(
                    url,
                    headers=headers,
                    payload=payload,
                    timeout_s=self.request_timeout_s,
                    expect_sse=True,
                )
            else:
                raise

        if is_sse:
            return self._parse_sse(data)
        return self._parse_json(data)


class AnthropicAdapter(ProviderAdapter):
    protocol = "anthropic"

    def make_user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "content": [{"type": "text", "text": text}]}

    def append_note_message(self, messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
        if messages and messages[-1].get("role") == "user":
            out = list(messages)
            last = dict(out[-1])
            content = last.get("content")
            if isinstance(content, list):
                last["content"] = [*content, {"type": "text", "text": text}]
            elif isinstance(content, str):
                last["content"] = f"{content}\n\n{text}"
            else:
                last["content"] = [{"type": "text", "text": text}]
            out[-1] = last
            return out
        return [*messages, self.make_user_message(text)]

    def make_tool_result_items(
        self,
        results: list[tuple[ToolCall, str]],
        footer_lines: list[str],
    ) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        for idx, (tc, out) in enumerate(results):
            content = _append_footer(out, footer_lines) if idx == len(results) - 1 else out
            blocks.append({"type": "tool_result", "tool_use_id": tc.id, "content": content})
        return [{"role": "user", "content": blocks}]

    def _parse_json(self, data: dict[str, Any]) -> ModelResponse:
        blocks = data.get("content") or []
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for idx, blk in enumerate(blocks):
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text" and isinstance(blk.get("text"), str):
                text_parts.append(blk["text"])
            elif btype == "tool_use":
                args, raw_args, perr = _parse_json_args(blk.get("input"))
                tool_calls.append(
                    ToolCall(
                        id=str(blk.get("id") or f"toolu_{idx}"),
                        name=str(blk.get("name") or ""),
                        arguments=args,
                        raw_arguments=raw_args,
                        parse_error=perr,
                    )
                )

        usage_d = data.get("usage") or {}
        uncached_in = int(usage_d.get("input_tokens") or 0)
        cache_read = int(usage_d.get("cache_read_input_tokens") or 0)
        cache_write = int(usage_d.get("cache_creation_input_tokens") or 0)
        usage = Usage(
            input_tokens=uncached_in + cache_read + cache_write,
            cached_input_tokens=cache_read,
            cache_write_tokens=cache_write,
            output_tokens=int(usage_d.get("output_tokens") or 0),
        )
        return ModelResponse(
            assistant_items=[{"role": "assistant", "content": blocks}],
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=str(data.get("stop_reason") or ""),
        )

    def _parse_sse(self, events: list[tuple[str | None, str]]) -> ModelResponse:
        blocks: dict[int, dict[str, Any]] = {}
        partial_json: dict[int, list[str]] = {}
        usage_d: dict[str, Any] = {}
        stop_reason = ""

        for ev_name, data_str in events:
            try:
                ev = json.loads(data_str)
            except Exception:
                continue
            etype = ev.get("type") or ev_name or ""
            if etype == "message_start":
                u = (ev.get("message") or {}).get("usage") or {}
                usage_d.update(u)
            elif etype == "content_block_start":
                idx = int(ev.get("index", 0))
                blk = dict(ev.get("content_block") or {})
                blocks[idx] = blk
                if blk.get("type") == "tool_use":
                    partial_json[idx] = []
            elif etype == "content_block_delta":
                idx = int(ev.get("index", 0))
                delta = ev.get("delta") or {}
                dtype = delta.get("type")
                blk = blocks.setdefault(idx, {"type": "text", "text": ""})
                if dtype == "text_delta":
                    blk["text"] = blk.get("text", "") + str(delta.get("text") or "")
                elif dtype == "thinking_delta":
                    blk["thinking"] = blk.get("thinking", "") + str(delta.get("thinking") or "")
                elif dtype == "signature_delta":
                    blk["signature"] = blk.get("signature", "") + str(delta.get("signature") or "")
                elif dtype == "input_json_delta":
                    partial_json.setdefault(idx, []).append(str(delta.get("partial_json") or ""))
            elif etype == "content_block_stop":
                idx = int(ev.get("index", 0))
                if idx in partial_json and blocks.get(idx, {}).get("type") == "tool_use":
                    raw = "".join(partial_json[idx]).strip()
                    if raw:
                        try:
                            blocks[idx]["input"] = json.loads(raw)
                        except Exception:
                            blocks[idx]["input"] = raw
            elif etype == "message_delta":
                delta = ev.get("delta") or {}
                if delta.get("stop_reason"):
                    stop_reason = str(delta["stop_reason"])
                if isinstance(ev.get("usage"), dict):
                    usage_d.update(ev["usage"])
            elif etype == "error":
                raise ProviderError(f"Anthropic stream error: {ev}", body=data_str, retryable=True)

        for idx, parts in partial_json.items():
            if blocks.get(idx, {}).get("type") == "tool_use" and parts:
                raw = "".join(parts).strip()
                if raw and not blocks[idx].get("input"):
                    try:
                        blocks[idx]["input"] = json.loads(raw)
                    except Exception:
                        blocks[idx]["input"] = raw

        ordered = [blocks[i] for i in sorted(blocks)]
        return self._parse_json({"content": ordered, "usage": usage_d, "stop_reason": stop_reason})

    def call(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_spec: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> ModelResponse:
        url = f"{self.api_base}/messages"
        headers = {
            "anthropic-version": "2023-06-01",
            **self.extra_headers,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key

        eff_tools = self._effective_tools(tool_spec, tools)
        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_prompt,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if eff_tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in eff_tools
            ]
        if self.stream:
            payload["stream"] = True

        is_sse, data = _http_post(
            url,
            headers=headers,
            payload=payload,
            timeout_s=self.request_timeout_s,
            expect_sse=self.stream,
        )
        if is_sse:
            return self._parse_sse(data)
        return self._parse_json(data)


class GeminiAdapter(ProviderAdapter):
    protocol = "gemini"

    def make_user_message(self, text: str) -> dict[str, Any]:
        return {"role": "user", "parts": [{"text": text}]}

    def append_note_message(self, messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
        if messages and messages[-1].get("role") == "user":
            out = list(messages)
            last = dict(out[-1])
            parts = last.get("parts")
            if isinstance(parts, list):
                last["parts"] = [*parts, {"text": text}]
            else:
                last["parts"] = [{"text": text}]
            out[-1] = last
            return out
        return [*messages, self.make_user_message(text)]

    def make_tool_result_items(
        self,
        results: list[tuple[ToolCall, str]],
        footer_lines: list[str],
    ) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        for idx, (tc, out) in enumerate(results):
            content = _append_footer(out, footer_lines) if idx == len(results) - 1 else out
            fr: dict[str, Any] = {"name": tc.name, "response": {"output": content}}
            if tc.id and not tc.id.startswith("gemini_call_"):
                fr["id"] = tc.id
            parts.append({"functionResponse": fr})
        return [{"role": "user", "parts": parts}]

    def _parse_json(self, data: dict[str, Any]) -> ModelResponse:
        candidates = data.get("candidates") or []
        if not candidates:
            raise ProviderError("Empty candidates in Gemini response", body=json.dumps(data))
        cand = candidates[0]
        content = cand.get("content") or {"role": "model", "parts": []}
        parts = content.get("parts") or []

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                continue
            if "text" in part and not part.get("thought"):
                t = part.get("text")
                if isinstance(t, str) and t:
                    text_parts.append(t)
            if "functionCall" in part and isinstance(part["functionCall"], dict):
                fc = part["functionCall"]
                args, raw_args, perr = _parse_json_args(fc.get("args"))
                call_id = str(fc.get("id") or f"gemini_call_{idx}")
                tool_calls.append(
                    ToolCall(
                        id=call_id,
                        name=str(fc.get("name") or ""),
                        arguments=args,
                        raw_arguments=raw_args,
                        parse_error=perr,
                    )
                )

        usage_d = data.get("usageMetadata") or {}
        out_tokens = int(usage_d.get("candidatesTokenCount") or 0) + int(
            usage_d.get("thoughtsTokenCount") or 0
        )
        usage = Usage(
            input_tokens=int(usage_d.get("promptTokenCount") or 0),
            cached_input_tokens=int(usage_d.get("cachedContentTokenCount") or 0),
            cache_write_tokens=0,
            output_tokens=out_tokens,
        )
        stored = {"role": content.get("role") or "model", "parts": parts}
        return ModelResponse(
            assistant_items=[stored],
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=str(cand.get("finishReason") or ""),
        )

    def _parse_sse(self, events: list[tuple[str | None, str]]) -> ModelResponse:
        merged_parts: list[dict[str, Any]] = []
        usage_d: dict[str, Any] = {}
        finish_reason = ""
        for _, data_str in events:
            try:
                chunk = json.loads(data_str)
            except Exception:
                continue
            if isinstance(chunk.get("usageMetadata"), dict):
                usage_d.update(chunk["usageMetadata"])
            cands = chunk.get("candidates") or []
            if not cands:
                continue
            c0 = cands[0]
            if c0.get("finishReason"):
                finish_reason = str(c0["finishReason"])
            for part in (c0.get("content") or {}).get("parts") or []:
                if not isinstance(part, dict):
                    continue
                if "text" in part and merged_parts and "text" in merged_parts[-1] and bool(
                    part.get("thought")
                ) == bool(merged_parts[-1].get("thought")):
                    merged_parts[-1]["text"] += part["text"]
                else:
                    merged_parts.append(dict(part))
        return self._parse_json(
            {
                "candidates": [
                    {"content": {"role": "model", "parts": merged_parts}, "finishReason": finish_reason}
                ],
                "usageMetadata": usage_d,
            }
        )

    def call(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tool_spec: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
    ) -> ModelResponse:
        model_path = urllib.parse.quote(self.model, safe="")
        if self.stream:
            url = f"{self.api_base}/models/{model_path}:streamGenerateContent?alt=sse"
        else:
            url = f"{self.api_base}/models/{model_path}:generateContent"
        headers = {**self.extra_headers}
        if self.api_key:
            headers["x-goog-api-key"] = self.api_key

        eff_tools = self._effective_tools(tool_spec, tools)
        gen_cfg: dict[str, Any] = {"maxOutputTokens": self.max_tokens}
        if temperature is not None:
            gen_cfg["temperature"] = float(temperature)
        if top_p is not None:
            gen_cfg["topP"] = float(top_p)
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": messages,
            "generationConfig": gen_cfg,
        }
        if eff_tools:
            decls = []
            for t in eff_tools:
                params = dict(t["parameters"])
                params.pop("additionalProperties", None)
                decls.append(
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": params,
                    }
                )
            payload["tools"] = [{"functionDeclarations": decls}]

        is_sse, data = _http_post(
            url,
            headers=headers,
            payload=payload,
            timeout_s=self.request_timeout_s,
            expect_sse=self.stream,
        )
        if is_sse:
            return self._parse_sse(data)
        return self._parse_json(data)


ADAPTERS: dict[str, type[ProviderAdapter]] = {
    "openai_responses": OpenAIResponsesAdapter,
    "openai_chat": OpenAIChatAdapter,
    "anthropic": AnthropicAdapter,
    "gemini": GeminiAdapter,
}


def create_adapter(
    *,
    provider: str,
    model: str,
    api_base: str,
    api_key: str,
    max_tokens: int = 16_384,
    reasoning_effort: str | None = None,
    request_timeout_s: int = 600,
    stream: bool = True,
    extra_headers: dict[str, str] | None = None,
) -> ProviderAdapter:
    cls = ADAPTERS.get(provider)
    if cls is None:
        raise ValueError(f"Unsupported provider '{provider}'. Choose from: {', '.join(ADAPTERS)}")
    return cls(
        model=model,
        api_base=api_base,
        api_key=api_key,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        request_timeout_s=request_timeout_s,
        stream=stream,
        extra_headers=extra_headers,
    )
