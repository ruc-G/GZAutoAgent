"""Minimal OS system prompt and single bash tool schema for the solving agent.

Principle: give the online solver a thin shell/runtime surface + optional concise
`tools/INDEX.md` (maintained offline by the Librarian Agent), with ZERO forced workflows
and ZERO reflection/registration chores.
"""

from __future__ import annotations

from typing import Any

IMAGE_PART_HINTS: dict[str, str] = {
    "openai_responses": (
        '{"type": "input_image", "image_url": "data:image/png;base64,<b64>"}'
        " inside a user message content array"
    ),
    "openai_chat": (
        '{"type": "image_url", "image_url": {"url": "data:image/png;base64,<b64>"}}'
        " inside a user message content array"
    ),
    "anthropic": (
        '{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "<b64>"}}'
        " inside a user message content array"
    ),
    "gemini": (
        '{"inlineData": {"mimeType": "image/png", "data": "<b64>"}}'
        " inside a user content parts array"
    ),
}


CORE_PROMPT_TEMPLATE = """You are an autonomous agent running inside a minimal loop: each turn sends this conversation to you, executes the bash command(s) you call, and returns their results. Nothing else is decided for you. How you approach the task, organize work, and manage your context are entirely yours to decide.

Tool: bash(command, timeout_s?).
You set timeout_s (default {default_timeout_s}s, up to {max_timeout_s}s) to match each command's expected runtime.

Editable memory: your live conversation history is stored in {transcript_path} (provider-native JSON array) and written after every turn. If you edit it (directly or via `btls_sdk.memory`), your edited version becomes the context sent on the next turn (reverted with an error note if invalid). To inspect an image, call `btls_sdk.memory.attach_image(path)` or insert {image_part} into {transcript_path}.

Runtime primitives:
- `btls py [-c CODE | --vars | --reset]` runs a persistent Python kernel whose variables stay in RAM across turns (with `btls_sdk` and mounted `btls_tools` pre-imported).
- `btls checkpoint [save [label] | restore <id> | list | diff <id>]` snapshots or rolls back workspace files.
- `from btls_sdk import llm, agent, parallel, tools, traces, checkpoint, memory, state` works in `btls py` or any Python script: `llm(prompt, schema=...)` invokes a stateless LLM operator (default `{model}`, optional `model=...`) billed to the shared tree budget; `parallel(fn, items, max_workers=8)` maps concurrently; `agent(task, ...)` or `btls run --name <id> --out <file> "<task>"` launches child `btls` runs sharing {tree_dir}, $BTLS_ARTIFACTS, and host limits (depth {depth}/{max_depth}).{ext_tools_section}{traces_section}{toolkit_section}

After each turn, one `[meter]` line reports turn count, context size, cumulative tokens/cost (self and tree, including `llm()` ops and tool calls), and elapsed time. When finished, reply without calling a tool."""


def build_system_prompt(
    *,
    provider: str,
    transcript_path: str,
    tree_dir: str,
    depth: int,
    max_depth: int,
    model: str = "$BTLS_MODEL",
    default_timeout_s: int = 120,
    max_timeout_s: int = 86400,
    tool_namespaces: dict[str, int] | None = None,
    tools_index: str = "",
    trace_count: int = 0,
    override: str | None = None,
) -> str:
    if override is not None:
        return override
    image_part = IMAGE_PART_HINTS.get(provider, IMAGE_PART_HINTS["openai_chat"])

    ext_tools_section = ""
    if tool_namespaces:
        ns_summary = ", ".join(f"{ns} ({cnt})" for ns, cnt in sorted(tool_namespaces.items()))
        ext_tools_section = (
            f"\n- Mounted external APIs (`btls_tools`): {ns_summary}. "
            "Discover on demand via `tools.search(query)` / `tools.doc('ns.fn')` "
            "(or `btls tools search/doc`), then import `from btls_tools import <ns>`."
        )

    traces_section = ""
    if trace_count > 0:
        traces_section = (
            f"\n- Past trajectory archive ({trace_count} traces): search on demand via "
            "`traces.search(query)` / `traces.pitfalls(query)` / `traces.read(trace_id)` "
            "(or `btls traces search/pitfalls/read`)."
        )

    toolkit_section = ""
    if tools_index.strip():
        toolkit_section = (
            "\n\nShared Python toolkit (`$BTLS_TOOLS_PKG`, already on `PYTHONPATH`—import via "
            "`from tools.<module> import ...` or run scripts directly; optional fast paths, ignore "
            "and write raw bash/Python whenever faster):\n"
            f"{tools_index.strip()}"
        )

    return CORE_PROMPT_TEMPLATE.format(
        default_timeout_s=default_timeout_s,
        max_timeout_s=max_timeout_s,
        transcript_path=transcript_path,
        image_part=image_part,
        tree_dir=tree_dir,
        depth=depth,
        max_depth=max_depth,
        model=model,
        ext_tools_section=ext_tools_section,
        traces_section=traces_section,
        toolkit_section=toolkit_section,
    )


def bash_tool_schema(default_timeout_s: int = 120, max_timeout_s: int = 86400) -> dict[str, Any]:
    """Canonical neutral tool spec translated to each provider's native wire schema."""
    return {
        "name": "bash",
        "description": (
            f"Execute a shell command via `bash -lc` in the working directory. "
            f"Returns combined stdout+stderr and exit code. Kills the command's process group "
            f"after timeout_s seconds (default {default_timeout_s}, max {max_timeout_s}). "
            f"For background jobs, redirect stdio and detach (e.g. `CMD > out.log 2>&1 &`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute via bash -lc.",
                },
                "timeout_s": {
                    "type": "integer",
                    "description": (
                        f"Optional timeout in seconds (1..{max_timeout_s}, default {default_timeout_s})."
                    ),
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    }
