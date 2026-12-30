"""Unified Tool abstraction for O2Flow.

All building blocks (both LLM reasoning primitives like custom/sc_ensemble/review/revise
and deterministic executors like programmer/run_bash) are uniformly modeled and named as `tools`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification rendered into the Offline Optimizer prompt."""

    name: str
    signature: str
    description: str
    returns: str


@dataclass
class ToolCallRecord:
    tool_name: str
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    ok: bool = True
    error: str = ""


@dataclass
class ExecutionStats:
    """Aggregated telemetry for one workflow execution on one query."""

    records: list[ToolCallRecord] = field(default_factory=list)

    def add(self, rec: ToolCallRecord) -> None:
        self.records.append(rec)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.cost_usd for r in self.records), 8)

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_calls(self) -> int:
        return len(self.records)

    def tool_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.records:
            counts[r.tool_name] = counts.get(r.tool_name, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "total_cost_usd": self.total_cost_usd,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "tool_counts": self.tool_counts(),
        }
