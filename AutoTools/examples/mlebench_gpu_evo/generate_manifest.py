#!/usr/bin/env python3
"""Generate the 120-task real-world GPU Curriculum + 12-task Official MLE-bench OOD JSONL suite.

Layout:
  - `curriculum.jsonl`: 120 distinct real-world GPU ML competitions (10 official MLE-bench +
    110 real Vision/Medical/NLP/Audio/Time-Series/Molecular/Tabular competitions), arranged into
    30 mixed-modality, escalating-difficulty batches (batch_size=4).
  - `ood_mlebench.jsonl`: 12 strictly held-out, untouched real Kaggle MLE-bench competitions
    covering Vision (4), NLP/LLM (4), Audio (1), Time-Series (1), and Scientific/Tabular (2),
    graded with the exact official `openai/mle-bench` grader and real Kaggle medal thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GRADER_SCRIPT = REPO_ROOT / "examples" / "mlebench_gpu_evo" / "grade_mlebench.py"

# 12 Strictly Held-Out Real Official Kaggle MLE-bench Competitions (NEVER in curriculum!)
OOD_OFFICIAL_12: list[tuple[str, str, int]] = [
    # (competition_id, modality, tier)
    ("aerial-cactus-identification", "vision", 1),
    ("plant-pathology-2020-fgvc7", "vision", 2),
    ("dog-breed-identification", "vision", 3),
    ("whale-categorization-playground", "vision", 3),
    ("spooky-author-identification", "nlp", 1),
    ("jigsaw-toxic-comment-classification-challenge", "nlp", 2),
    ("tweet-sentiment-extraction", "nlp", 3),
    ("lmsys-chatbot-arena", "nlp", 3),
    ("mlsp-2013-birds", "audio", 2),
    ("ventilator-pressure-prediction", "timeseries", 3),
    ("nomad2018-predict-transparent-conductors", "tabular", 2),
    ("tabular-playground-series-may-2022", "tabular", 2),
]

# 10 Official Kaggle MLE-bench Competitions inside the Curriculum (interleaved across Tiers 1-3)
CURR_OFFICIAL_10: list[tuple[str, str, int]] = [
    ("spaceship-titanic", "tabular", 1),
    ("detecting-insults-in-social-commentary", "nlp", 1),
    ("random-acts-of-pizza", "nlp", 2),
    ("leaf-classification", "vision", 2),
    ("the-icml-2013-whale-challenge-right-whale-redux", "audio", 2),
    ("tabular-playground-series-dec-2021", "tabular", 2),
    ("text-normalization-challenge-english-language", "nlp", 3),
    ("text-normalization-challenge-russian-language", "nlp", 3),
    ("dogs-vs-cats-redux-kernels-edition", "vision", 3),
    ("new-york-city-taxi-fare-prediction", "tabular", 3),
]


def _make_prompt(
    *,
    task_id: str,
    title: str,
    modality: str,
    metric_hint: str,
    time_budget_min: int,
    python_exe: str,
    is_official: bool,
) -> str:
    extra = (
        "This is a real Kaggle MLE-bench competition; aim to beat the Kaggle leaderboard median and push for Bronze/Silver/Gold medal quality."
        if is_official
        else "This is a real-world competitive ML task; aim for strong out-of-fold validation and calibrated test predictions."
    )
    return f"""Solve the competitive machine learning task `{task_id}` ({title}).
{extra}

Workspace layout:
- `./data/`: read-only dataset directory containing `description.md`, training/test files, and `sample_submission.csv`. Always read `./data/description.md` and inspect `./data/sample_submission.csv` first!
- `./submission/submission.csv`: save your final validated submission CSV here (must match `sample_submission.csv` row count, IDs, column names, and contain zero NaN/Inf values).
- `./pipeline.py`: save your reproducible end-to-end training & inference script.

Compute & Environment:
- Python: `{python_exe}` (also first on `PATH` as `python3`/`python`) with PyTorch CUDA, `torchvision`, `torchaudio`, `timm`, `transformers`, `accelerate`, `lightgbm`, `xgboost`, `catboost`, `scikit-learn`, `scipy`, `pandas`, `albumentations`, `opencv-python`, `librosa`, `soundfile`, `rdkit`.
- GPU: You have an NVIDIA A100-80GB GPU assigned via `$CUDA_VISIBLE_DEVICES`. Use mixed precision (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`) for fast deep learning training, and respect shared VRAM cleanly (stay under ~34 GB VRAM if another worker shares the GPU; call `torch.cuda.empty_cache()` between folds).
- Pre-cached pretrained backbones in `$HF_HOME` / `$TORCH_HOME` (instant load, zero download delay): `timm` (`resnet34`, `efficientnet_b0`, `convnext_tiny.fb_in22k_ft_in1k`, `convnext_small.fb_in22k_ft_in1k`, `swin_small_patch4_window7_224`), `transformers` (`distilbert-base-uncased`, `roberta-base`, `microsoft/deberta-v3-small`, `microsoft/deberta-v3-base`, `BAAI/bge-small-en-v1.5`).
- Wall-clock budget: **{time_budget_min} minutes** (`$BTLS_DEADLINE` gives exact Unix cutoff). Build proper leakage-free CV, produce a valid baseline submission early, then iterate/ensemble with remaining time!
- Modality: `{modality}` | Evaluation metric hint: `{metric_hint}` (verify exact details in `./data/description.md`).
"""


def _official_task_record(
    *,
    cid: str,
    modality: str,
    tier: int,
    official_root: Path,
    mlebench_repo: Path,
    python_exe: str,
    time_budget_min: int,
) -> dict[str, Any]:
    pub_dir = (official_root / cid / "prepared" / "public").resolve()
    if not pub_dir.is_dir():
        raise FileNotFoundError(f"Missing official MLE-bench public dir: {pub_dir}")

    # Read metric name from official mlebench competition config.yaml
    cfg_yaml = mlebench_repo / "mlebench" / "competitions" / cid / "config.yaml"
    metric_hint = "official_mlebench"
    if cfg_yaml.is_file():
        for line in cfg_yaml.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("name:") and metric_hint == "official_mlebench":
                # grader.name appears after grader:
                pass
        txt = cfg_yaml.read_text(encoding="utf-8", errors="replace")
        if "grader:" in txt:
            after = txt.split("grader:", 1)[1]
            for line in after.splitlines():
                if line.strip().startswith("name:"):
                    metric_hint = line.split(":", 1)[1].strip().strip("\"'")
                    break

    setup_cmd = f"ln -sfn {shlex.quote(str(pub_dir))} {{ws_q}}/data && mkdir -p {{ws_q}}/submission"
    verify_cmd = (
        f"{shlex.quote(python_exe)} {shlex.quote(str(GRADER_SCRIPT))} "
        f"--mode official --competition-id {shlex.quote(cid)} "
        f"--data-dir {shlex.quote(str(official_root))} "
        f"--mlebench-repo {shlex.quote(str(mlebench_repo))} "
        f"--ws {{ws_q}}"
    )
    prompt = _make_prompt(
        task_id=cid,
        title=f"MLE-bench Kaggle Competition: {cid}",
        modality=modality,
        metric_hint=metric_hint,
        time_budget_min=time_budget_min,
        python_exe=python_exe,
        is_official=True,
    )
    return {
        "task_id": cid,
        "family": modality,
        "tier": tier,
        "prompt": prompt,
        "setup_cmd": setup_cmd,
        "verify_cmd": verify_cmd,
        "metadata": {
            "source": "official_mlebench",
            "competition_id": cid,
            "modality": modality,
            "metric": metric_hint,
        },
    }


def _open_task_record(
    *,
    spec: dict[str, Any],
    open_root: Path,
    python_exe: str,
    time_budget_min: int,
) -> dict[str, Any]:
    tid = spec["task_id"]
    tdir = (open_root / tid).resolve()
    pub_dir = tdir / "public"
    labels_p = tdir / "private" / "labels.csv"
    spec_p = tdir / "spec.json"
    if not pub_dir.is_dir() or not labels_p.is_file():
        raise FileNotFoundError(f"Missing prepared open task: {tdir}")

    modality = str(spec["modality"])
    # Normalize modality group for balanced batch interleaving
    mod_group = "vision" if modality.startswith("vision") else modality
    setup_cmd = f"ln -sfn {shlex.quote(str(pub_dir))} {{ws_q}}/data && mkdir -p {{ws_q}}/submission"
    verify_cmd = (
        f"{shlex.quote(python_exe)} {shlex.quote(str(GRADER_SCRIPT))} "
        f"--mode open --spec-json {shlex.quote(str(spec_p))} "
        f"--labels {shlex.quote(str(labels_p))} "
        f"--ws {{ws_q}}"
    )
    prompt = _make_prompt(
        task_id=tid,
        title=f"{spec['source']} ({modality})",
        modality=mod_group,
        metric_hint=str(spec["metric"]),
        time_budget_min=time_budget_min,
        python_exe=python_exe,
        is_official=False,
    )
    return {
        "task_id": tid,
        "family": mod_group,
        "tier": int(spec.get("tier") or 2),
        "prompt": prompt,
        "setup_cmd": setup_cmd,
        "verify_cmd": verify_cmd,
        "metadata": {
            "source": spec["source"],
            "modality": modality,
            "metric": spec["metric"],
            "n_train": spec["n_train"],
            "n_test": spec["n_test"],
        },
    }


def interleave_escalating_batches(tasks: list[dict[str, Any]], batch_size: int = 4) -> list[dict[str, Any]]:
    """Order curriculum tasks so difficulty escalates Tier 1 -> 2 -> 3 while EVERY batch mixes modalities."""
    # Group by (tier, family), round-robin across families within each tier
    ordered: list[dict[str, Any]] = []
    for tier in (1, 2, 3):
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in tasks:
            if int(t["tier"]) == tier:
                by_fam[t["family"]].append(t)
        # Put official MLE-bench tasks spread evenly rather than clumped
        for fam in by_fam:
            by_fam[fam].sort(key=lambda x: (0 if x["metadata"]["source"] == "official_mlebench" else 1, x["task_id"]))
        fam_order = sorted(by_fam.keys(), key=lambda f: -len(by_fam[f]))
        while any(by_fam[f] for f in fam_order):
            for f in fam_order:
                if by_fam[f]:
                    ordered.append(by_fam[f].pop(0))
    # Any tasks outside tiers 1..3
    seen = {t["task_id"] for t in ordered}
    for t in tasks:
        if t["task_id"] not in seen:
            ordered.append(t)
    return ordered


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-dir", default="/tmp/mlebench_data")
    ap.add_argument("--open-dir", default="/tmp/mlebench_open_data")
    ap.add_argument("--mlebench-repo", default="/tmp/openai_mlebench")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "output" / "mlebench_gpu_evo"))
    ap.add_argument("--python", default=str(REPO_ROOT / ".venv-mle" / "bin" / "python"))
    ap.add_argument("--curr-time-min", type=int, default=6)
    ap.add_argument("--ood-time-min", type=int, default=8)
    args = ap.parse_args()

    official_root = Path(args.official_dir).resolve()
    open_root = Path(args.open_dir).resolve()
    mlebench_repo = Path(args.mlebench_repo).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = os.path.abspath(args.python)

    # 1. Strictly held-out 12 Official MLE-bench OOD Competitions
    ood_tasks: list[dict[str, Any]] = []
    for cid, mod, tier in OOD_OFFICIAL_12:
        ood_tasks.append(
            _official_task_record(
                cid=cid,
                modality=mod,
                tier=tier,
                official_root=official_root,
                mlebench_repo=mlebench_repo,
                python_exe=py_exe,
                time_budget_min=args.ood_time_min,
            )
        )

    # 2. Curriculum = 10 Official MLE-bench + all prepared Open Real Multi-Modal competitions
    curr_raw: list[dict[str, Any]] = []
    for cid, mod, tier in CURR_OFFICIAL_10:
        if (official_root / cid / "prepared" / "public").is_dir():
            curr_raw.append(
                _official_task_record(
                    cid=cid,
                    modality=mod,
                    tier=tier,
                    official_root=official_root,
                    mlebench_repo=mlebench_repo,
                    python_exe=py_exe,
                    time_budget_min=args.curr_time_min,
                )
            )

    open_man = json.loads((open_root / "open_pool_manifest.json").read_text(encoding="utf-8"))
    for sp in open_man["specs"]:
        curr_raw.append(
            _open_task_record(
                spec=sp,
                open_root=open_root,
                python_exe=py_exe,
                time_budget_min=args.curr_time_min,
            )
        )

    curr_ordered = interleave_escalating_batches(curr_raw, batch_size=4)

    # Ensure zero overlap between curriculum and OOD
    ood_ids = {t["task_id"] for t in ood_tasks}
    curr_ids = {t["task_id"] for t in curr_ordered}
    assert not (ood_ids & curr_ids), f"Data leak overlap: {ood_ids & curr_ids}"

    curr_path = out_dir / "curriculum.jsonl"
    ood_path = out_dir / "ood_mlebench.jsonl"
    with open(curr_path, "w", encoding="utf-8") as fh:
        for idx, t in enumerate(curr_ordered, 1):
            # Prefix task_id cleanly for clear batch tracking while keeping competition name readable
            rec = dict(t)
            rec["task_id"] = f"c{idx:03d}_{t['task_id']}"
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(ood_path, "w", encoding="utf-8") as fh:
        for idx, t in enumerate(ood_tasks, 1):
            rec = dict(t)
            rec["task_id"] = f"ood{idx:02d}_{t['task_id']}"
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Summary stats
    fam_counts: dict[str, int] = defaultdict(int)
    tier_counts: dict[int, int] = defaultdict(int)
    for t in curr_ordered:
        fam_counts[t["family"]] += 1
        tier_counts[t["tier"]] += 1

    summary = {
        "curriculum_count": len(curr_ordered),
        "ood_official_mlebench_count": len(ood_tasks),
        "curriculum_by_modality": dict(sorted(fam_counts.items())),
        "curriculum_by_tier": dict(sorted(tier_counts.items())),
        "ood_competitions": [t["task_id"] for t in ood_tasks],
        "curriculum_jsonl": str(curr_path),
        "ood_jsonl": str(ood_path),
    }
    (out_dir / "suite_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
