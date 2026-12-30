"""btls: Minimal OS Agent Harness + Self-Maintaining Tool Store."""

from __future__ import annotations

from .agent import AgentRunner, RunResult, VerificationResult
from .batch import BatchConfig, BatchRunner, BatchSummary, BatchTask, load_tasks_jsonl
from .config import RunConfig
from .store import MaintainResult, ToolStore, maintain_tools, maybe_auto_maintain

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "AgentRunner",
    "RunConfig",
    "RunResult",
    "VerificationResult",
    "ToolStore",
    "MaintainResult",
    "maintain_tools",
    "maybe_auto_maintain",
    "BatchTask",
    "BatchConfig",
    "BatchRunner",
    "BatchSummary",
    "load_tasks_jsonl",
]
