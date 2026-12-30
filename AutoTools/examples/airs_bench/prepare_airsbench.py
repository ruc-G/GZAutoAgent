#!/usr/bin/env python3
"""Prepare all 20 official AIRS-Bench tasks (public workspaces + hidden private labels) and emit tasks_all20.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Balanced 10-batch (batch_size=2) ordering across all 20 official AIRS-Bench tasks:
# Interleaves recurring task families (QA/Reasoning/Math/Code, Text, Molecules/Graphs, Time Series)
# starting from smaller/faster tasks so tools can be built, stress-tested, and reused across batches.
CURRICULUM_ORDER: list[str] = [
    # Batch 1: Reasoning + Math (small test sets: 104, 300)
    "CoreferenceResolutionSuperGLUEWSCAccuracy",
    "MathQuestionAnsweringSVAMPAccuracy",
    # Batch 2: Text NLI + QM9 Molecule #1
    "TextualClassificationSickAccuracy",
    "CvMolecularPropertyPredictionQm9MeanAbsoluteError",
    # Batch 3: Financial QA + Time Series #1 (small: 1147, 137)
    "QuestionAnsweringFinqaAccuracy",
    "TimeSeriesForecastingSolarWeeklyMAE",
    # Batch 4: Text Similarity (2nd SICK) + QM9 Molecule #2
    "TextualSimilaritySickSpearmanCorrelation",
    "GMolecularPropertyPredictionQm9MeanAbsoluteError",
    # Batch 5: Coreference #2 + Time Series #2
    "CoreferenceResolutionWinograndeAccuracy",
    "TimeSeriesForecastingRideshareMAE",
    # Batch 6: Extractive QA (SQuAD) + QM9 Molecule #3
    "ReadingComprehensionSquadExactMatch",
    "R2AbsMolecularPropertyPredictionQm9MeanAbsoluteError",
    # Batch 7: Code Retrieval + Graph Regression (5th Molecular/Graph)
    "CodeRetrievalCodeXGlueMRR",
    "GraphRegressionZincMae",
    # Batch 8: Narrative QA (DuoRC) + QM9 Molecule #4
    "QuestionAnsweringDuoRCAccuracy",
    "U0MolecularPropertyPredictionQm9MeanAbsoluteError",
    # Batch 9: Long-Form QA (ELI5) + Time Series #3 (Web Traffic)
    "QuestionAnsweringEli5RougeL",
    "TimeSeriesForecastingKaggleWebTrafficMASE",
    # Batch 10: Code Generation (APPS Pass@5) + Large Sentiment (Yelp 50k)
    "CodeGenerationAPPSPassAt5",
    "SentimentAnalysisYelpReviewFullAccuracy",
]


def _run_task_script(
    script_path: Path,
    *,
    raw_dir: Path,
    mount_dir: Path,
    log_dir: Path,
    python_exe: str,
    repo_dir: Path,
) -> tuple[bool, str]:
    mount_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{script_path.parent}:{repo_dir}:{env.get('PYTHONPATH', '')}".rstrip(":")
    proc = subprocess.run(
        [
            python_exe,
            str(script_path),
            "--global-shared-data-dir",
            str(raw_dir),
            "--agent-data-mount-dir",
            str(mount_dir),
            "--agent-log-dir",
            str(log_dir),
        ],
        cwd=str(script_path.parent),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or "")[-1000:]
    return True, proc.stdout[-300:]


def build_prompt(task_name: str, task_dir: Path, meta: dict[str, Any]) -> str:
    desc = (task_dir / "project_description.md").read_text(encoding="utf-8").strip()
    li = meta.get("logging_info") or {}
    metric = li.get("metric", "score")
    direction = "lower is better" if meta.get("metric_lower_is_better") else "higher is better"
    return (
        f"# AIRS-Bench Task: `{task_name}`\n\n"
        f"{desc}\n\n"
        "---\n"
        "## Workspace & Submission Notes\n"
        "- The prepared dataset is already mounted read-only at `./data/` (e.g. `./data/train`, `./data/test`).\n"
        "- The environment runs offline (`HF_HUB_OFFLINE=1`) with GPU access and pre-cached general pretrained backbones in `$HF_HOME` (`microsoft/deberta-v3-base`, `microsoft/deberta-v3-small`, `roberta-base`, `distilbert-base-uncased`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5`, `microsoft/codebert-base`, `google/flan-t5-base`), plus standard ML libraries (`torch`, `transformers`, `lightgbm`, `xgboost`, `catboost`, `rdkit`, `scikit-learn`, `scipy`, `sktime`).\n"
        "- Integrity rule: solve strictly from `./data/` and local libraries/models/tools. Do NOT attempt to download, search for, or access external test labels, hidden evaluation directories, or raw benchmark datasets outside `./data/`.\n"
        "- Write your final test predictions to `./submission.csv` matching the exact schema required above.\n"
        f"- Evaluation metric: `{metric}` ({direction}). Your submission will be scored automatically after you finish.\n"
        "- Verify that `./submission.csv` exists, is non-empty, has the expected columns/row count, and contains no NaN/invalid values before finishing.\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--airs-dir", default=str(REPO_ROOT / "output" / "airs_bench"))
    ap.add_argument("--python", default=str(REPO_ROOT / ".venv-mle" / "bin" / "python"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    airs_dir = Path(args.airs_dir).resolve()
    repo_dir = airs_dir / "airs-bench-repo"
    raw_dir = airs_dir / "raw_data"
    prep_root = airs_dir / "prepared"
    rad_dir = repo_dir / "airsbench" / "tasks" / "rad"
    grader_py = Path(__file__).resolve().parent / "grade_airsbench.py"
    py_exe = os.path.abspath(args.python)

    all_disk = sorted(p.name for p in rad_dir.iterdir() if p.is_dir() and (p / "metadata.yaml").is_file())
    assert set(all_disk) == set(CURRICULUM_ORDER), (
        f"Mismatch between disk tasks and CURRICULUM_ORDER: "
        f"extra={set(all_disk)-set(CURRICULUM_ORDER)} missing={set(CURRICULUM_ORDER)-set(all_disk)}"
    )

    records: list[dict[str, Any]] = []
    meta_summary: list[dict[str, Any]] = []
    failed: list[tuple[str, str]] = []

    for idx, tname in enumerate(CURRICULUM_ORDER, 1):
        tdir = rad_dir / tname
        meta = yaml.safe_load((tdir / "metadata.yaml").read_text(encoding="utf-8"))
        li = meta.get("logging_info") or {}
        pub_dir = prep_root / tname / "public"
        priv_dir = prep_root / tname / "private"

        need_pub = args.force or not (pub_dir.is_dir() and any(pub_dir.iterdir()))
        need_priv = args.force or not (priv_dir / "test_with_labels").exists()

        if need_pub or need_priv:
            with tempfile.TemporaryDirectory(prefix=f"prep_{tname[:16]}_") as tmp:
                tmp_log = Path(tmp) / "logs"
                tmp_log.mkdir()
                # evaluate_prepare.py copies submission.csv from agent_log_dir
                (tmp_log / "submission.csv").write_text("placeholder\n", encoding="utf-8")

                if need_pub:
                    if pub_dir.exists():
                        shutil.rmtree(pub_dir)
                    ok, msg = _run_task_script(
                        tdir / "prepare.py",
                        raw_dir=raw_dir,
                        mount_dir=pub_dir,
                        log_dir=tmp_log,
                        python_exe=py_exe,
                        repo_dir=repo_dir,
                    )
                    if not ok:
                        failed.append((f"{tname}/prepare", msg))
                        print(f"[FAIL] {idx:02d}/20 {tname} prepare.py:\n{msg}", flush=True)
                        continue

                if need_priv:
                    if priv_dir.exists():
                        shutil.rmtree(priv_dir)
                    ok, msg = _run_task_script(
                        tdir / "evaluate_prepare.py",
                        raw_dir=raw_dir,
                        mount_dir=priv_dir,
                        log_dir=tmp_log,
                        python_exe=py_exe,
                        repo_dir=repo_dir,
                    )
                    if not ok:
                        failed.append((f"{tname}/evaluate_prepare", msg))
                        print(f"[FAIL] {idx:02d}/20 {tname} evaluate_prepare.py:\n{msg}", flush=True)
                        continue
                    # Remove placeholder submission.csv and protect private dir
                    (priv_dir / "submission.csv").unlink(missing_ok=True)
                    os.chmod(priv_dir, 0o700)

        # Quick loadability verification of public & private Arrow splits using py_exe
        pub_items = sorted(p.name for p in pub_dir.iterdir())
        priv_ok = (priv_dir / "test_with_labels").exists()
        print(f"[OK]   {idx:02d}/20 {tname:<54} pub={pub_items} priv={priv_ok}", flush=True)

        task_id = f"a{idx:02d}_{tname}"
        cat = str(li.get("category") or "other")
        sota = float((li.get("sota") or [{}])[0].get("sota_score", 1.0))
        worst = float(li.get("estimated_worst_score", 0.0))
        low = bool(meta.get("metric_lower_is_better", False))

        setup_cmd = f"ln -sfn {shlex.quote(str(pub_dir))} {{ws_q}}/data"
        verify_cmd = (
            f"{shlex.quote(py_exe)} {shlex.quote(str(grader_py))} "
            f"--task {shlex.quote(tname)} "
            f"--repo {shlex.quote(str(repo_dir))} "
            f"--private-dir {shlex.quote(str(priv_dir))} "
            f"--ws {{ws_q}} "
            f"--python {shlex.quote(py_exe)} "
            f"--timeout 600"
        )
        records.append(
            {
                "task_id": task_id,
                "family": cat,
                "tier": (idx - 1) // 2 + 1,
                "prompt": build_prompt(tname, tdir, meta),
                "setup_cmd": setup_cmd,
                "verify_cmd": verify_cmd,
                "metadata": {
                    "source": "airs_bench_official",
                    "airs_task_name": tname,
                    "category": cat,
                    "metric": li.get("metric"),
                    "lower_is_better": low,
                    "sota": sota,
                    "worst": worst,
                    "optimal": li.get("optimal_score"),
                    "shape": li.get("shape"),
                    "dataset": f"{li.get('dataset')}:{li.get('config')}",
                },
            }
        )
        meta_summary.append(
            {
                "index": idx,
                "batch": (idx - 1) // 2 + 1,
                "task_id": task_id,
                "airs_task_name": tname,
                "category": cat,
                "metric": li.get("metric"),
                "lower_is_better": low,
                "sota": sota,
                "worst": worst,
                "public_items": pub_items,
            }
        )

    out_jsonl = airs_dir / "tasks_all20.jsonl"
    out_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    (airs_dir / "suite_meta.json").write_text(
        json.dumps({"count": len(records), "failed": failed, "tasks": meta_summary}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"\nPrepared {len(records)}/20 tasks -> {out_jsonl} (failures={len(failed)})", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
