#!/usr/bin/env python3
"""Pre-cache high-value pretrained CV & NLP backbones into shared NVMe cache for zero-delay GPU training."""

from __future__ import annotations

import os
import time
from pathlib import Path

CACHE_ROOT = Path(os.environ.get("BTLS_CACHE_ROOT", "/tmp/mlebench_cache"))
HF_HOME = CACHE_ROOT / "hf"
TORCH_HOME = CACHE_ROOT / "torch"
HF_HOME.mkdir(parents=True, exist_ok=True)
TORCH_HOME.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_HOME)
os.environ["TORCH_HOME"] = str(TORCH_HOME)
os.environ["TIMM_CACHE_DIR"] = str(TORCH_HOME)

import timm
from transformers import AutoModel, AutoTokenizer

TIMM_MODELS = [
    "resnet34",
    "efficientnet_b0",
    "convnext_tiny.fb_in22k_ft_in1k",
    "convnext_small.fb_in22k_ft_in1k",
    "swin_small_patch4_window7_224",
]

HF_MODELS = [
    "distilbert-base-uncased",
    "roberta-base",
    "microsoft/deberta-v3-small",
    "microsoft/deberta-v3-base",
    "BAAI/bge-small-en-v1.5",
]


def main() -> int:
    print(f"Caching pretrained backbones into {CACHE_ROOT} ...", flush=True)
    for name in TIMM_MODELS:
        t0 = time.time()
        try:
            _ = timm.create_model(name, pretrained=True)
            print(f"  [timm OK] {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception as exc:
            print(f"  [timm WARN] {name}: {exc}", flush=True)

    for name in HF_MODELS:
        t0 = time.time()
        try:
            AutoTokenizer.from_pretrained(name)
            AutoModel.from_pretrained(name)
            print(f"  [hf OK]   {name} ({time.time() - t0:.1f}s)", flush=True)
        except Exception as exc:
            print(f"  [hf WARN] {name}: {exc}", flush=True)

    print("Backbone caching complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
