"""One-shot environment + data readiness probe for ML tasks on this cluster.

Reports working library versions, GPU availability, which HF models are actually
cached offline, and which Trainer/from_pretrained kwargs exist in *this*
transformers build -- the things that otherwise burn the wall clock in trial
and error.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_PKGS = ("numpy", "pandas", "sklearn", "scipy", "torch", "transformers", "datasets",
         "tokenizers", "accelerate", "lightgbm", "xgboost", "peft", "trl")

# kwargs that recently disappeared/changed in transformers 5.x
_WATCHED_TRAINER_KWARGS = ("warmup_ratio", "evaluation_strategy", "eval_strategy",
                           "per_device_train_batch_size", "fp16", "bf16",
                           "use_cpu", "report_to")


def safe_env(**extra: str) -> dict[str, str]:
    """Set offline/thread env defaults in-process; returns the values applied."""
    defaults = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_DATASETS_OFFLINE": "1",
    }
    defaults.update(extra)
    applied = {}
    for k, v in defaults.items():
        os.environ.setdefault(k, v)
        applied[k] = os.environ[k]
    return applied


def cached_hf_models(limit: int = 40) -> list[str]:
    """Repo ids of HF models available locally (usable with TRANSFORMERS_OFFLINE=1)."""
    roots = [os.environ.get("HF_HUB_CACHE"), os.environ.get("HUGGINGFACE_HUB_CACHE"),
             str(Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"),
             str(Path.home() / ".cache/huggingface/hub")]
    found: list[str] = []
    for r in roots:
        hub = Path(r) if r else None
        if not hub or not hub.is_dir():
            continue
        for d in sorted(hub.iterdir()):
            if d.name.startswith("models--"):
                repo = "/".join(d.name.split("--")[1:])
                if repo not in found:
                    found.append(repo)
    return found[:limit]


def probe(data_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    """Collect env + data facts into a JSON-serialisable dict."""
    import platform
    import sys

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "env": {k: os.environ.get(k) for k in
                ("HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "CUDA_VISIBLE_DEVICES")},
        "packages": {}, "torch": {}, "transformers_notes": {},
        "cached_hf_models": [],
    }
    for m in _PKGS:
        try:
            out["packages"][m] = getattr(__import__(m), "__version__", "?")
        except Exception:
            out["packages"][m] = None
    if out["packages"].get("torch"):
        try:
            import torch

            out["torch"] = {"cuda": torch.cuda.is_available(),
                            "devices": torch.cuda.device_count()}
        except Exception as e:  # pragma: no cover
            out["torch"] = {"error": str(e)[:120]}
    if out["packages"].get("transformers"):
        try:
            import inspect

            from transformers import TrainingArguments

            params = set(inspect.signature(TrainingArguments.__init__).parameters)
            out["transformers_notes"] = {
                "trainer_kwargs_present": {k: (k in params) for k in _WATCHED_TRAINER_KWARGS},
                "hint": "kwargs reported False are removed in this version -> "
                        "pass them to from_pretrained/model, not Trainer",
            }
        except Exception as e:
            out["transformers_notes"] = {"error": str(e)[:120]}
    out["cached_hf_models"] = cached_hf_models()
    if data_dir:
        out["data"] = check_dataset(data_dir)
    return out


def check_dataset(data_dir: str | os.PathLike) -> dict[str, Any]:
    """Metadata-only readiness check for a task `data/` dir (no big loads)."""
    from . import dataset_io as dio

    root = Path(data_dir)
    info: dict[str, Any] = {"root": str(root), "splits": {}}
    for name, meta in dio.describe(root)["splits"].items():
        info["splits"][name] = {
            "rows": meta.get("rows"),
            "mb": meta.get("mb"),
            "cols": (meta.get("cols") or [])[:20],
            "dtypes": meta.get("dtypes", {}),
            "list_cols": meta.get("list_cols", []),
        }
    if not info["splits"]:
        info["error"] = "no train/test/validation split found"
    try:
        train = dio.peek("train", root, n=200)
        test = dio.peek("test", root, n=200) if "test" in info["splits"] else None
        info["detected"] = dio.detect_columns(train, test)
    except Exception as e:  # pragma: no cover
        info["error"] = f"{type(e).__name__}: {e}"[:200]
    return info


def report(data_dir: str | os.PathLike | None = None) -> str:
    """Compact printable summary of `probe()`."""
    p = probe(data_dir)
    lines = [f"python {p['python']} | cpus={p['cpus']} | torch cuda="
             f"{p['torch'].get('cuda')} x{p['torch'].get('devices')}"]
    lines.append("packages: " + ", ".join(
        f"{k}={v}" for k, v in p["packages"].items() if v))
    lines.append(f"hf offline: {p['env'].get('HF_HUB_OFFLINE')} | cache: {p['env'].get('HF_HOME')}")
    models = p["cached_hf_models"]
    lines.append("cached HF models: " + (", ".join(models) if models else
                                        "NONE (do not call from_pretrained on a hub id)"))
    notes = p.get("transformers_notes", {})
    if "trainer_kwargs_present" in notes:
        absent = [k for k, v in notes["trainer_kwargs_present"].items() if not v]
        if absent:
            lines.append("removed Trainer kwargs here: " + ", ".join(absent))
    d = p.get("data")
    if d:
        for name, meta in d.get("splits", {}).items():
            lines.append(f"  {name}: {meta['rows']} rows | {meta.get('mb')} MB | cols={meta['cols']}")
            if meta.get("list_cols"):
                lines.append(f"    list/array cols (not text): {meta['list_cols']}")
        det = d.get("detected")
        if det:
            lines.append(f"  detected: label={det.get('label')} id={det.get('id')} "
                         f"text={det.get('text_cols')} classes={det.get('n_classes')}"
                         + (" [label is a list]" if det.get("label_is_list") else ""))
    return "\n".join(lines)


if __name__ == "__main__":  # `python -m tools.envprobe [data_dir]`
    import sys

    print(report(sys.argv[1] if len(sys.argv) > 1 else None))
