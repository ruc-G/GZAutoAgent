"""Frozen pretrained text embeddings + lightweight structural features for queries and workflows."""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from o2flow.tools import DEFAULT_MATH_TOOLS


def extract_query_scalars(problem: str) -> np.ndarray:
    """8 lightweight domain-agnostic / math-aware scalar features for a query."""
    s = str(problem or "")
    n_chars = max(1, len(s))
    words = s.split()
    n_words = max(1, len(words))
    latex_cmds = len(re.findall(r"\\[a-zA-Z]+", s))
    digits = sum(ch.isdigit() for ch in s)
    frac_sqrt = len(re.findall(r"\\(frac|dfrac|sqrt|sum|prod|int)", s))
    trig_log = 1.0 if re.search(r"\\?(sin|cos|tan|cot|sec|csc|log|ln|arcsin|arccos|arctan|pi)\b", s) else 0.0
    mod_div = 1.0 if re.search(r"\b(mod|modulo|divisible|remainder|prime|gcd|lcm|divisor|factor|integer)\b", s, re.I) else 0.0
    prob_cnt = 1.0 if re.search(r"\b(probability|ways|choose|arrange|permutation|combination|expected|distinct|cards|dice)\b", s, re.I) else 0.0
    return np.array(
        [
            math.log1p(n_chars) / 6.0,
            math.log1p(n_words) / 5.0,
            min(3.0, latex_cmds / 10.0),
            digits / n_chars,
            min(3.0, frac_sqrt / 5.0),
            trig_log,
            mod_div,
            prob_cnt,
        ],
        dtype=np.float32,
    )


def extract_workflow_scalars(
    meta: dict[str, Any],
    known_tools: tuple[str, ...] = DEFAULT_MATH_TOOLS,
) -> np.ndarray:
    """16 structural & offline telemetry features for a workflow."""
    tsig = meta.get("tool_signature") or {}
    sm = meta.get("structure_metrics") or {}
    m = meta.get("metrics") or {}

    tool_vec = [min(5.0, float(tsig.get(t, 0))) / 5.0 for t in known_tools]
    # Pad/trim to 6 slots
    tool_vec = (tool_vec + [0.0] * 6)[:6]

    struct_vec = [
        min(2.0, float(sm.get("num_lines", 0.0)) / 100.0),
        min(2.0, float(sm.get("ast_depth", 0.0)) / 15.0),
        min(2.0, float(sm.get("num_branches", 0.0)) / 5.0),
        min(2.0, float(sm.get("num_loops", 0.0)) / 3.0),
        min(2.0, float(sm.get("num_awaits", 0.0)) / 10.0),
        float(sm.get("uses_gather", 0.0)),
        min(2.0, float(sm.get("unique_tools", 0.0)) / 6.0),
        min(2.0, float(sm.get("prompt_chars_k", 0.0)) / 3.0),
        min(2.0, math.log1p(float(m.get("avg_cost_usd", 0.0)) * 1000.0) / 5.0),
        min(2.0, math.log1p(float(m.get("avg_latency_s", 0.0))) / 5.0),
    ]
    return np.array(tool_vec + struct_vec, dtype=np.float32)


def build_workflow_text(wf_id: str, code: str, meta: dict[str, Any]) -> str:
    """Compact textual representation of a workflow for semantic embedding."""
    mod = str(meta.get("modification") or "").strip()
    tsig = meta.get("tool_signature") or {}
    used = ", ".join(f"{k}:{v}" for k, v in sorted(tsig.items()) if v > 0)
    return f"Workflow {wf_id}. Strategy: {mod}. Tools: {used}.\nCode:\n{code[:2400]}"


class FeatureExtractor:
    """Encodes queries & workflows with a frozen pretrained sentence-transformer (or hash fallback for unit tests)."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", device: str | None = None) -> None:
        self.model_name = model_name
        self.device = device
        self._encoder: Any = None
        self.embed_dim: int = 0

    def _load(self) -> None:
        if self._encoder is not None:
            return
        if self.model_name == "hash_debug":
            self._encoder = "hash_debug"
            self.embed_dim = 64
            return
        import torch
        from sentence_transformers import SentenceTransformer

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._encoder = SentenceTransformer(self.model_name, device=dev, local_files_only=True)
        except Exception:
            self._encoder = SentenceTransformer(self.model_name, device=dev)
        if hasattr(self._encoder, "get_embedding_dimension"):
            self.embed_dim = int(self._encoder.get_embedding_dimension())
        else:
            self.embed_dim = int(self._encoder.get_sentence_embedding_dimension())

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        self._load()
        if self._encoder == "hash_debug":
            arr = np.zeros((len(texts), self.embed_dim), dtype=np.float32)
            for i, t in enumerate(texts):
                for tok in re.findall(r"[a-zA-Z0-9\\]+", t.lower()):
                    arr[i, hash(tok) % self.embed_dim] += 1.0
                norm = float(np.linalg.norm(arr[i]))
                if norm > 0:
                    arr[i] /= norm
            return arr
        embs = self._encoder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(embs, dtype=np.float32)
