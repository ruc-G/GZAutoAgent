"""Concise 1-line resource meter appended after every turn.

Tells the model where it stands (context, tokens, self & tree cost, child runs,
programmatic LLM ops & tool calls, elapsed time) without prescribing what to do.
"""

from __future__ import annotations

from .ledger import TreeSummary


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _fmt_usd(amount: float) -> str:
    if amount >= 1.0:
        return f"${amount:.2f}"
    if amount >= 0.01:
        return f"${amount:.3f}"
    return f"${amount:.4f}"


def format_meter_line(
    *,
    turn: int,
    max_turns: int | None,
    context_tokens: int,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    self_cost_usd: float,
    cost_known: bool,
    elapsed_s: float,
    max_time_s: float | None = None,
    max_cost_usd: float | None = None,
    tree_max_cost_usd: float | None = None,
    tree: TreeSummary | None = None,
) -> str:
    turn_str = f"turn {turn}" if not max_turns else f"turn {turn}/{max_turns}"
    tok_str = (
        f"total in {_fmt_tokens(input_tokens)} "
        f"(cached {_fmt_tokens(cached_input_tokens)}) "
        f"out {_fmt_tokens(output_tokens)}"
    )

    if cost_known:
        self_part = _fmt_usd(self_cost_usd)
        if max_cost_usd is not None:
            self_part += f"/{_fmt_usd(max_cost_usd)}"
    else:
        self_part = "$?"

    parts = [turn_str, f"ctx ~{_fmt_tokens(context_tokens)} tok", tok_str]

    has_tree_activity = tree is not None and (
        tree.total_runs > 1 or tree.llm_ops_count > 0 or tree.tool_calls_count > 0
    )
    if has_tree_activity and tree is not None:
        tree_cost = _fmt_usd(tree.tree_cost_usd) if cost_known else "$?"
        if tree_max_cost_usd is not None:
            tree_cost += f"/{_fmt_usd(tree_max_cost_usd)}"
        sub_bits = []
        if tree.done_children:
            sub_bits.append(f"{tree.done_children} done")
        if tree.running_children:
            sub_bits.append(f"{tree.running_children} running")
        if tree.failed_children:
            sub_bits.append(f"{tree.failed_children} failed")
        if tree.llm_ops_count:
            sub_bits.append(f"{tree.llm_ops_count} llm_ops")
        if tree.tool_calls_count:
            sub_bits.append(f"{tree.tool_calls_count} tool_calls")
        sub_str = f" ({', '.join(sub_bits)})" if sub_bits else ""
        parts.append(f"self {self_part} | tree {tree_cost}{sub_str}")
    else:
        if tree_max_cost_usd is not None and max_cost_usd is None and cost_known:
            self_part = f"{_fmt_usd(self_cost_usd)}/{_fmt_usd(tree_max_cost_usd)}"
        parts.append(self_part)

    elapsed_min = elapsed_s / 60.0
    if max_time_s is not None:
        parts.append(f"{elapsed_min:.1f}/{max_time_s / 60.0:.1f} min elapsed")
    else:
        parts.append(f"{elapsed_min:.1f} min elapsed")

    return "[meter] " + " | ".join(parts)
