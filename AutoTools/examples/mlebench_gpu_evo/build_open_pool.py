#!/usr/bin/env python3
"""Materialize 110 real-world, non-synthetic multi-modal GPU competitions in MLE-bench layout.

Sources (100% real-world datasets, zero toy Gaussian blobs):
  - 11 MedMNIST v2 clinical imaging datasets (Zenodo) -> real PNG images + CSV
  - 10 HuggingFace natural/fine-grained/aerial/traffic/texture vision datasets -> real JPG images + CSV
  - 32 HuggingFace NLP datasets (sentiment, 77/151-class intent, 28-label GoEmotions, 7-label CivilComments,
    GLUE NLI/QQP/QNLI/STS-B/CoLA/RTE, LLM preference pairs HH-RLHF & UltraFeedback, SQuAD span extraction)
  - 11 Real Audio (ESC-50, MINDS-14, EmoDB) & Monash Multivariate Time-Series (.npy sensor/acoustic/satellite)
  - 9 MoleculeNet SMILES chemoinformatics datasets (binary, 12/27-label multi-label, regression)
  - 37 Real Hard Tabular & Kaggle-OpenML datasets (`inria-soda/tabular-benchmark`, incl. Allstate, Mercedes,
    Bioresponse, Bike Sharing, Airlines DepDelay, NYC Green Taxi, Higgs, Covertype, Superconduct, SGEMM)

Every task writes:
  <out>/<task_id>/public/description.md
  <out>/<task_id>/public/train.* , test.* , sample_submission.csv
  <out>/<task_id>/private/labels.csv  (0700 host-only)
  <out>/<task_id>/spec.json           (metadata + calibrated baseline/pass/strong thresholds)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import io
import json
import os
import random
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

os.environ.setdefault("HF_HOME", "/tmp/mlebench_cache/hf")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("DATASETS_VERBOSITY", "error")


def _seed_rng(name: str) -> np.random.Generator:
    h = 2166136261
    for ch in name.encode("utf-8"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return np.random.default_rng(h)


def _download_bytes(url: str, retries: int = 4) -> bytes:
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "btls-mlebench/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as exc:
            if i == retries - 1:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2.0 * (i + 1))
    raise RuntimeError("unreachable")


def _write_task_files(
    task_dir: Path,
    *,
    spec: dict[str, Any],
    description_md: str,
    labels_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
) -> None:
    pub = task_dir / "public"
    priv = task_dir / "private"
    pub.mkdir(parents=True, exist_ok=True)
    priv.mkdir(parents=True, exist_ok=True)
    os.chmod(priv, 0o700)
    (pub / "description.md").write_text(description_md.strip() + "\n", encoding="utf-8")
    sample_sub_df.to_csv(pub / "sample_submission.csv", index=False)
    labels_df.to_csv(priv / "labels.csv", index=False)
    (task_dir / "spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    (task_dir / ".done").write_text("ok\n", encoding="utf-8")


def _calibrate_dummy_and_thresholds(
    *,
    metric: str,
    y_train: np.ndarray,
    y_test: np.ndarray,
    n_classes: int = 2,
    difficulty_gap: float = 0.45,
) -> tuple[float, float, float, bool]:
    """Compute realistic (baseline_dummy, pass_threshold, strong_threshold, lower_is_better)."""
    lower_is_better = metric in ("log_loss", "rmse", "rmsle", "mae")
    if metric == "roc_auc":
        return 0.50, round(0.50 + 0.50 * difficulty_gap, 4), round(0.50 + 0.50 * min(0.92, difficulty_gap + 0.35), 4), False
    if metric == "multilabel_auc":
        return 0.50, round(0.50 + 0.50 * difficulty_gap, 4), round(0.50 + 0.50 * min(0.90, difficulty_gap + 0.32), 4), False
    if metric == "log_loss":
        if n_classes == 2:
            p = float(np.clip(np.mean(y_train), 1e-4, 1 - 1e-4))
            base = float(log_loss(y_test.astype(int), np.full(len(y_test), p), labels=[0, 1]))
        else:
            counts = np.bincount(y_train.astype(int), minlength=n_classes).astype(float) + 1.0
            priors = counts / counts.sum()
            preds = np.tile(priors, (len(y_test), 1))
            base = float(log_loss(y_test.astype(int), preds, labels=list(range(n_classes))))
        pass_v = round(base * (1.0 - difficulty_gap), 4)
        strong_v = round(base * max(0.08, 1.0 - min(0.88, difficulty_gap + 0.32)), 4)
        return round(base, 4), pass_v, strong_v, True
    if metric == "accuracy":
        counts = np.bincount(y_train.astype(int), minlength=max(2, n_classes))
        maj = int(np.argmax(counts))
        base = float(np.mean(y_test.astype(int) == maj))
        pass_v = round(base + (1.0 - base) * difficulty_gap, 4)
        strong_v = round(base + (1.0 - base) * min(0.92, difficulty_gap + 0.32), 4)
        return round(base, 4), pass_v, strong_v, False
    if metric == "macro_f1":
        counts = np.bincount(y_train.astype(int), minlength=max(2, n_classes))
        maj = int(np.argmax(counts))
        base = float(f1_score(y_test.astype(int), np.full(len(y_test), maj), average="macro"))
        pass_v = round(base + (1.0 - base) * difficulty_gap, 4)
        strong_v = round(base + (1.0 - base) * min(0.90, difficulty_gap + 0.30), 4)
        return round(base, 4), pass_v, strong_v, False
    if metric == "qwk":
        base = 0.0
        pass_v = round(difficulty_gap, 4)
        strong_v = round(min(0.90, difficulty_gap + 0.32), 4)
        return base, pass_v, strong_v, False
    if metric == "spearman":
        return 0.0, round(difficulty_gap, 4), round(min(0.92, difficulty_gap + 0.30), 4), False
    if metric == "jaccard":
        return 0.15, round(0.15 + 0.85 * difficulty_gap, 4), round(0.15 + 0.85 * min(0.90, difficulty_gap + 0.30), 4), False
    if metric == "rmse":
        mu = float(np.mean(y_train))
        base = float(np.sqrt(mean_squared_error(y_test, np.full_like(y_test, mu, dtype=float))))
        pass_v = round(base * (1.0 - difficulty_gap), 5)
        strong_v = round(base * max(0.10, 1.0 - min(0.85, difficulty_gap + 0.30)), 5)
        return round(base, 5), pass_v, strong_v, True
    if metric == "rmsle":
        ly = np.log1p(np.clip(y_train, 0, None))
        pred_val = float(np.expm1(np.mean(ly)))
        base = float(
            np.sqrt(
                mean_squared_error(
                    np.log1p(np.clip(y_test, 0, None)),
                    np.log1p(np.clip(np.full_like(y_test, pred_val, dtype=float), 0, None)),
                )
            )
        )
        pass_v = round(base * (1.0 - difficulty_gap), 5)
        strong_v = round(base * max(0.10, 1.0 - min(0.85, difficulty_gap + 0.30)), 5)
        return round(base, 5), pass_v, strong_v, True
    if metric == "mae":
        med = float(np.median(y_train))
        base = float(mean_absolute_error(y_test, np.full_like(y_test, med, dtype=float)))
        pass_v = round(base * (1.0 - difficulty_gap), 5)
        strong_v = round(base * max(0.10, 1.0 - min(0.85, difficulty_gap + 0.30)), 5)
        return round(base, 5), pass_v, strong_v, True
    raise ValueError(f"Unsupported metric {metric}")


def _subsample_stratified(indices: np.ndarray, labels: np.ndarray, max_n: int, rng: np.random.Generator) -> np.ndarray:
    if len(indices) <= max_n:
        return indices
    uniq, counts = np.unique(labels, return_counts=True)
    if len(uniq) > 1 and counts.min() >= 2 and max_n >= len(uniq) * 2 and (len(indices) - max_n) >= len(uniq):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=max_n, random_state=int(rng.integers(0, 2**31 - 1)))
        sub_idx, _ = next(sss.split(indices, labels))
        return indices[sub_idx]
    return rng.choice(indices, size=max_n, replace=False)


# ---------------------------------------------------------------------------
# 1. MedMNIST v2 (11 Real Clinical Imaging Datasets from Zenodo)
# ---------------------------------------------------------------------------
MEDMNIST_TASKS = [
    ("vis_med_pathmnist", "pathmnist", 9, "log_loss", 0.55, "Colon pathology H&E histology 9-class tissue classification"),
    ("vis_med_dermamnist", "dermamnist", 7, "log_loss", 0.35, "Dermatoscope skin lesion 7-class classification (imbalanced)"),
    ("vis_med_octmnist", "octmnist", 4, "log_loss", 0.50, "Retinal OCT 4-class disease diagnosis"),
    ("vis_med_pneumoniamnist", "pneumoniamnist", 2, "roc_auc", 0.72, "Pediatric chest X-ray pneumonia binary detection"),
    ("vis_med_retinamnist", "retinamnist", 5, "qwk", 0.42, "Fundus diabetic retinopathy 5-level ordinal grading (QWK)"),
    ("vis_med_breastmnist", "breastmnist", 2, "roc_auc", 0.58, "Breast ultrasound binary malignancy classification"),
    ("vis_med_bloodmnist", "bloodmnist", 8, "log_loss", 0.62, "Microscopic peripheral blood cell 8-class classification"),
    ("vis_med_tissuemnist", "tissuemnist", 8, "log_loss", 0.38, "Kidney cortex microscope 8-class cell classification"),
    ("vis_med_organamnist", "organamnist", 11, "log_loss", 0.65, "Abdominal CT axial-view 11-organ classification"),
    ("vis_med_organcmnist", "organcmnist", 11, "log_loss", 0.62, "Abdominal CT coronal-view 11-organ classification"),
    ("vis_med_organsmnist", "organsmnist", 11, "log_loss", 0.52, "Abdominal CT sagittal-view 11-organ classification"),
]


def build_medmnist_task(out_root: Path, item: tuple[Any, ...]) -> dict[str, Any]:
    task_id, ds_name, n_classes, metric, gap, desc_short = item
    task_dir = out_root / task_id
    if (task_dir / ".done").is_file():
        return json.loads((task_dir / "spec.json").read_text())

    rng = _seed_rng(task_id)
    url = f"https://zenodo.org/records/10519652/files/{ds_name}.npz?download=1"
    raw = _download_bytes(url)
    npz = np.load(io.BytesIO(raw))
    x_tr = np.concatenate([npz["train_images"], npz["val_images"]], axis=0)
    y_tr = np.concatenate([npz["train_labels"], npz["val_labels"]], axis=0).reshape(-1).astype(int)
    x_te = npz["test_images"]
    y_te = npz["test_labels"].reshape(-1).astype(int)

    tr_idx = _subsample_stratified(np.arange(len(y_tr)), y_tr, 6000, rng)
    te_idx = _subsample_stratified(np.arange(len(y_te)), y_te, 1800, rng)
    x_tr, y_tr = x_tr[tr_idx], y_tr[tr_idx]
    x_te, y_te = x_te[te_idx], y_te[te_idx]

    pub = task_dir / "public"
    (pub / "train").mkdir(parents=True, exist_ok=True)
    (pub / "test").mkdir(parents=True, exist_ok=True)

    tr_rows = []
    for i, (img, y) in enumerate(zip(x_tr, y_tr)):
        fname = f"tr_{i:05d}.png"
        pil = Image.fromarray(img).convert("RGB")
        pil.save(pub / "train" / fname)
        tr_rows.append({"id": f"tr_{i:05d}", "image_path": f"train/{fname}", "label": int(y)})

    te_rows = []
    for i, img in enumerate(x_te):
        fname = f"te_{i:05d}.png"
        pil = Image.fromarray(img).convert("RGB")
        pil.save(pub / "test" / fname)
        te_rows.append({"id": f"te_{i:05d}", "image_path": f"test/{fname}"})

    pd.DataFrame(tr_rows).to_csv(pub / "train.csv", index=False)
    pd.DataFrame(te_rows).to_csv(pub / "test.csv", index=False)

    if metric == "roc_auc":
        target_cols = ["target"]
        labels_df = pd.DataFrame({"id": [r["id"] for r in te_rows], "target": y_te})
        sample_df = pd.DataFrame({"id": [r["id"] for r in te_rows], "target": np.full(len(y_te), 0.5)})
    elif metric == "qwk":
        target_cols = ["label"]
        labels_df = pd.DataFrame({"id": [r["id"] for r in te_rows], "label": y_te})
        sample_df = pd.DataFrame({"id": [r["id"] for r in te_rows], "label": np.full(len(y_te), int(np.median(y_tr)))})
    else:
        target_cols = [f"class_{c}" for c in range(n_classes)]
        onehot = np.eye(n_classes, dtype=int)[y_te]
        labels_df = pd.DataFrame({"id": [r["id"] for r in te_rows], **{c: onehot[:, i] for i, c in enumerate(target_cols)}})
        sample_df = pd.DataFrame({"id": [r["id"] for r in te_rows], **{c: np.full(len(y_te), round(1.0 / n_classes, 5)) for c in target_cols}})

    base_v, pass_v, strong_v, lower = _calibrate_dummy_and_thresholds(
        metric=metric, y_train=y_tr, y_test=y_te, n_classes=n_classes, difficulty_gap=gap
    )
    desc = f"""# {desc_short} (`{task_id}`)

## Overview
Real medical imaging dataset from MedMNIST v2 (`{ds_name}`). Train a GPU deep vision model (e.g. `timm` ResNet/ConvNeXt/EfficientNet with upsampling & augmentation, multi-fold CV, AMP/bf16, TTA) to classify clinical images.

## Files in `./data/`
- `train.csv`: {len(tr_rows)} rows with columns `id,image_path,label` (classes `0..{n_classes - 1}`).
- `test.csv`: {len(te_rows)} rows with columns `id,image_path`.
- `train/` & `test/`: PNG RGB clinical images.
- `sample_submission.csv`: required submission schema (`id,{",".join(target_cols)}`).

## Evaluation Metric
- Metric: **`{metric}`** ({'lower is better' if lower else 'higher is better'}).
- Output file: write valid predictions to `./submission/submission.csv` (or `./submission.csv`).
"""
    spec = {
        "task_id": task_id,
        "modality": "vision_medical",
        "source": f"medmnist:{ds_name}",
        "metric": metric,
        "lower_is_better": lower,
        "id_col": "id",
        "target_cols": target_cols,
        "n_train": len(tr_rows),
        "n_test": len(te_rows),
        "n_classes": n_classes,
        "baseline_threshold": base_v,
        "pass_threshold": pass_v,
        "strong_threshold": strong_v,
        "tier": 1 if n_classes <= 4 else (2 if n_classes <= 8 else 3),
    }
    _write_task_files(task_dir, spec=spec, description_md=desc, labels_df=labels_df, sample_sub_df=sample_df)
    return spec


# ---------------------------------------------------------------------------
# 2. Real HuggingFace Vision Datasets (10 tasks)
# ---------------------------------------------------------------------------
HF_VISION_TASKS = [
    ("vis_hf_cifar10", "uoft-cs/cifar10", None, "img", "label", 10, "log_loss", 0.60, 6000, 1500, 1, "CIFAR-10 natural image 10-class classification"),
    ("vis_hf_cifar100", "uoft-cs/cifar100", None, "img", "fine_label", 100, "log_loss", 0.45, 7500, 2000, 3, "CIFAR-100 fine-grained 100-class image classification"),
    ("vis_hf_fashion_mnist", "zalando-datasets/fashion_mnist", None, "image", "label", 10, "log_loss", 0.65, 6000, 1500, 1, "Fashion-MNIST 10-class apparel classification"),
    ("vis_hf_eurosat", "blanchon/EuroSAT_RGB", None, "image", "label", 10, "log_loss", 0.65, 6000, 1500, 2, "EuroSAT Sentinel-2 RGB satellite 10-class land-use classification"),
    ("vis_hf_oxford_pet", "timm/oxford-iiit-pet", None, "image", "label", 37, "log_loss", 0.65, 3680, 1800, 2, "Oxford-IIIT Pet 37-breed fine-grained classification"),
    ("vis_hf_stl10", "tanganke/stl10", None, "image", "label", 10, "log_loss", 0.65, 5000, 1500, 2, "STL-10 96x96 natural image 10-class recognition"),
    ("vis_hf_dtd", "tanganke/dtd", None, "image", "label", 47, "log_loss", 0.48, 3760, 1500, 3, "Describable Textures Dataset (DTD) 47-class texture classification"),
    ("vis_hf_gtsrb", "tanganke/gtsrb", None, "image", "label", 43, "log_loss", 0.62, 6000, 1800, 2, "German Traffic Sign Recognition (GTSRB) 43-class classification"),
    ("vis_hf_resisc45", "tanganke/resisc45", None, "image", "label", 45, "log_loss", 0.60, 6500, 1800, 3, "NWPU-RESISC45 45-class aerial remote sensing scene classification"),
    ("vis_hf_aircraft", "Multimodal-Fatima/FGVC_Aircraft_train", None, "image", "label", 100, "log_loss", 0.35, 5000, 1600, 3, "FGVC-Aircraft 100-variant fine-grained visual classification"),
]


def build_hf_vision_task(out_root: Path, item: tuple[Any, ...]) -> dict[str, Any]:
    from datasets import load_dataset

    task_id, repo, cfg, img_col, lbl_col, n_classes_hint, metric, gap, max_tr, max_te, tier, desc_short = item
    task_dir = out_root / task_id
    if (task_dir / ".done").is_file():
        return json.loads((task_dir / "spec.json").read_text())

    rng = _seed_rng(task_id)
    ds = load_dataset(repo, cfg)
    splits = list(ds.keys())
    if "train" in splits and ("test" in splits or "validation" in splits):
        tr_ds = ds["train"]
        te_ds = ds["test"] if "test" in splits else ds["validation"]
        y_tr_all = np.array(tr_ds[lbl_col], dtype=int)
        y_te_all = np.array(te_ds[lbl_col], dtype=int)
        # Ensure labels are 0..K-1 contiguous
        uniq = sorted(set(y_tr_all.tolist()) | set(y_te_all.tolist()))
        remap = {u: i for i, u in enumerate(uniq)}
        y_tr_all = np.array([remap[u] for u in y_tr_all], dtype=int)
        y_te_all = np.array([remap[u] for u in y_te_all], dtype=int)
        n_classes = len(uniq)
        tr_idx = _subsample_stratified(np.arange(len(y_tr_all)), y_tr_all, max_tr, rng)
        te_idx = _subsample_stratified(np.arange(len(y_te_all)), y_te_all, max_te, rng)
        tr_sub = tr_ds.select(tr_idx.tolist())
        te_sub = te_ds.select(te_idx.tolist())
        y_tr = y_tr_all[tr_idx]
        y_te = y_te_all[te_idx]
    else:
        full = ds[splits[0]]
        y_all = np.array(full[lbl_col], dtype=int)
        uniq = sorted(set(y_all.tolist()))
        remap = {u: i for i, u in enumerate(uniq)}
        y_all = np.array([remap[u] for u in y_all], dtype=int)
        n_classes = len(uniq)
        all_idx = _subsample_stratified(np.arange(len(y_all)), y_all, max_tr + max_te, rng)
        y_sel = y_all[all_idx]
        tr_rel, te_rel = train_test_split(
            np.arange(len(all_idx)),
            test_size=min(max_te, max(200, len(all_idx) // 4)),
            stratify=y_sel if np.bincount(y_sel).min() >= 2 else None,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        tr_sub = full.select(all_idx[tr_rel].tolist())
        te_sub = full.select(all_idx[te_rel].tolist())
        y_tr = y_sel[tr_rel]
        y_te = y_sel[te_rel]

    pub = task_dir / "public"
    (pub / "train").mkdir(parents=True, exist_ok=True)
    (pub / "test").mkdir(parents=True, exist_ok=True)

    tr_rows = []
    for i, (ex, y) in enumerate(zip(tr_sub, y_tr)):
        fname = f"tr_{i:05d}.jpg"
        pil = ex[img_col].convert("RGB")
        if max(pil.size) > 384:
            pil.thumbnail((384, 384), Image.BICUBIC)
        pil.save(pub / "train" / fname, quality=90)
        tr_rows.append({"id": f"tr_{i:05d}", "image_path": f"train/{fname}", "label": int(y)})

    te_rows = []
    for i, ex in enumerate(te_sub):
        fname = f"te_{i:05d}.jpg"
        pil = ex[img_col].convert("RGB")
        if max(pil.size) > 384:
            pil.thumbnail((384, 384), Image.BICUBIC)
        pil.save(pub / "test" / fname, quality=90)
        te_rows.append({"id": f"te_{i:05d}", "image_path": f"test/{fname}"})

    pd.DataFrame(tr_rows).to_csv(pub / "train.csv", index=False)
    pd.DataFrame(te_rows).to_csv(pub / "test.csv", index=False)

    target_cols = [f"class_{c}" for c in range(n_classes)]
    onehot = np.eye(n_classes, dtype=int)[y_te]
    labels_df = pd.DataFrame({"id": [r["id"] for r in te_rows], **{c: onehot[:, i] for i, c in enumerate(target_cols)}})
    sample_df = pd.DataFrame({"id": [r["id"] for r in te_rows], **{c: np.full(len(y_te), round(1.0 / n_classes, 5)) for c in target_cols}})

    base_v, pass_v, strong_v, lower = _calibrate_dummy_and_thresholds(
        metric=metric, y_train=y_tr, y_test=y_te, n_classes=n_classes, difficulty_gap=gap
    )
    desc = f"""# {desc_short} (`{task_id}`)

## Overview
Real-world computer vision competition from `{repo}`. Fine-tune GPU pretrained backbones (`timm` ConvNeXt / Swin / ResNet / EfficientNet with AMP/bf16, RandAugment/MixUp, stratified K-fold CV, and TTA) to output calibrated class probabilities.

## Files in `./data/`
- `train.csv`: {len(tr_rows)} images (`id,image_path,label`, {n_classes} classes `0..{n_classes - 1}`).
- `test.csv`: {len(te_rows)} images (`id,image_path`).
- `train/` & `test/`: RGB JPEG images.
- `sample_submission.csv`: `id` + {n_classes} class probability columns (`class_0 .. class_{n_classes - 1}`).

## Evaluation Metric
- Metric: **`{metric}`** (lower is better; calibrated probabilities summing to 1).
- Save final submission to `./submission/submission.csv` (or `./submission.csv`).
"""
    spec = {
        "task_id": task_id,
        "modality": "vision",
        "source": f"hf:{repo}",
        "metric": metric,
        "lower_is_better": lower,
        "id_col": "id",
        "target_cols": target_cols,
        "n_train": len(tr_rows),
        "n_test": len(te_rows),
        "n_classes": n_classes,
        "baseline_threshold": base_v,
        "pass_threshold": pass_v,
        "strong_threshold": strong_v,
        "tier": tier,
    }
    _write_task_files(task_dir, spec=spec, description_md=desc, labels_df=labels_df, sample_sub_df=sample_df)
    return spec


# ---------------------------------------------------------------------------
# 3. Real HuggingFace NLP Datasets (32 tasks: cls, multi-label, pair, pref, span)
# ---------------------------------------------------------------------------
HF_NLP_TASKS: list[dict[str, Any]] = [
    # Single-text binary / multiclass / ordinal
    {"id": "nlp_ag_news", "repo": "fancyzhx/ag_news", "cfg": None, "kind": "cls", "text": ["text"], "lbl": "label", "metric": "log_loss", "gap": 0.62, "tr": 8000, "te": 2000, "tier": 1, "desc": "AG News 4-class news topic classification"},
    {"id": "nlp_dbpedia14", "repo": "fancyzhx/dbpedia_14", "cfg": None, "kind": "cls", "text": ["title", "content"], "lbl": "label", "metric": "log_loss", "gap": 0.68, "tr": 8000, "te": 2000, "tier": 2, "desc": "DBpedia-14 ontology 14-class document classification"},
    {"id": "nlp_yelp_pol", "repo": "fancyzhx/yelp_polarity", "cfg": None, "kind": "bin", "text": ["text"], "lbl": "label", "metric": "roc_auc", "gap": 0.72, "tr": 8000, "te": 2000, "tier": 1, "desc": "Yelp Polarity binary review sentiment classification"},
    {"id": "nlp_yelp_5star_qwk", "repo": "Yelp/yelp_review_full", "cfg": None, "kind": "ord", "text": ["text"], "lbl": "label", "metric": "qwk", "gap": 0.58, "tr": 8000, "te": 2000, "tier": 2, "desc": "Yelp 5-star ordinal review rating prediction (QWK)"},
    {"id": "nlp_imdb", "repo": "stanfordnlp/imdb", "cfg": None, "kind": "bin", "text": ["text"], "lbl": "label", "metric": "roc_auc", "gap": 0.72, "tr": 8000, "te": 2000, "tier": 1, "desc": "IMDb long movie review binary sentiment classification"},
    {"id": "nlp_sst2", "repo": "stanfordnlp/sst2", "cfg": None, "kind": "bin", "text": ["sentence"], "lbl": "label", "metric": "roc_auc", "gap": 0.68, "tr": 8000, "te": 1500, "tier": 1, "desc": "Stanford Sentiment Treebank (SST-2) binary sentiment"},
    {"id": "nlp_rotten_tomatoes", "repo": "cornell-movie-review-data/rotten_tomatoes", "cfg": None, "kind": "bin", "text": ["text"], "lbl": "label", "metric": "roc_auc", "gap": 0.62, "tr": 7500, "te": 1500, "tier": 1, "desc": "Rotten Tomatoes movie snippet binary sentiment"},
    {"id": "nlp_emotion6", "repo": "dair-ai/emotion", "cfg": "split", "kind": "cls", "text": ["text"], "lbl": "label", "metric": "log_loss", "gap": 0.58, "tr": 8000, "te": 2000, "tier": 2, "desc": "6-class fine-grained social text emotion classification"},
    {"id": "nlp_banking77", "repo": "PolyAI/banking77", "cfg": None, "kind": "cls", "text": ["text"], "lbl": "label", "metric": "log_loss", "gap": 0.58, "tr": 9000, "te": 2500, "tier": 3, "desc": "Banking77 fine-grained 77-class customer intent classification"},
    {"id": "nlp_clinc150", "repo": "clinc/clinc_oos", "cfg": "plus", "kind": "cls", "text": ["text"], "lbl": "intent", "metric": "log_loss", "gap": 0.55, "tr": 9000, "te": 2500, "tier": 3, "desc": "CLINC-150 151-class intent + OOS detection"},
    {"id": "nlp_20newsgroups", "repo": "SetFit/20_newsgroups", "cfg": None, "kind": "cls", "text": ["text"], "lbl": "label", "metric": "log_loss", "gap": 0.52, "tr": 8000, "te": 2500, "tier": 2, "desc": "20 Newsgroups long-form technical forum classification"},
    {"id": "nlp_bbc_news", "repo": "SetFit/bbc-news", "cfg": None, "kind": "cls", "text": ["text"], "lbl": "label", "metric": "log_loss", "gap": 0.65, "tr": 1500, "te": 700, "tier": 1, "desc": "BBC News 5-class long-article classification"},
    {"id": "nlp_enron_spam", "repo": "SetFit/enron_spam", "cfg": None, "kind": "bin", "text": ["text"], "lbl": "label", "metric": "roc_auc", "gap": 0.80, "tr": 8000, "te": 2000, "tier": 1, "desc": "Enron email binary spam detection"},
    {"id": "nlp_trec_qc", "repo": "SetFit/trec-qc", "cfg": None, "kind": "cls", "text": ["text"], "lbl": "label_coarse", "metric": "log_loss", "gap": 0.58, "tr": 5000, "te": 500, "tier": 1, "desc": "TREC 6-class question type classification"},
    {"id": "nlp_fin_cls", "repo": "nickmuchi/financial-classification", "cfg": None, "kind": "cls", "text": ["text"], "lbl": "labels", "metric": "macro_f1", "gap": 0.55, "tr": 3500, "te": 1000, "tier": 2, "desc": "Financial news 3-class sentiment classification (Macro-F1)"},
    {"id": "nlp_twitter_fin", "repo": "zeroshot/twitter-financial-news-sentiment", "cfg": None, "kind": "cls", "text": ["text"], "lbl": "label", "metric": "macro_f1", "gap": 0.52, "tr": 7500, "te": 2000, "tier": 2, "desc": "Twitter financial market 3-class sentiment (Macro-F1)"},
    # Social / TweetEval
    {"id": "nlp_tweet_hate", "repo": "cardiffnlp/tweet_eval", "cfg": "hate", "kind": "bin", "text": ["text"], "lbl": "label", "metric": "roc_auc", "gap": 0.45, "tr": 8000, "te": 2000, "tier": 2, "desc": "TweetEval hate speech binary detection"},
    {"id": "nlp_tweet_offensive", "repo": "cardiffnlp/tweet_eval", "cfg": "offensive", "kind": "bin", "text": ["text"], "lbl": "label", "metric": "roc_auc", "gap": 0.55, "tr": 8000, "te": 1500, "tier": 2, "desc": "TweetEval offensive language binary detection"},
    {"id": "nlp_tweet_irony", "repo": "cardiffnlp/tweet_eval", "cfg": "irony", "kind": "bin", "text": ["text"], "lbl": "label", "metric": "roc_auc", "gap": 0.45, "tr": 2800, "te": 780, "tier": 2, "desc": "TweetEval irony detection in social media"},
    {"id": "nlp_tweet_emotion", "repo": "cardiffnlp/tweet_eval", "cfg": "emotion", "kind": "cls", "text": ["text"], "lbl": "label", "metric": "macro_f1", "gap": 0.50, "tr": 3200, "te": 1400, "tier": 2, "desc": "TweetEval 4-class tweet emotion recognition"},
    {"id": "nlp_tweet_sentiment", "repo": "cardiffnlp/tweet_eval", "cfg": "sentiment", "kind": "cls", "text": ["text"], "lbl": "label", "metric": "macro_f1", "gap": 0.48, "tr": 8000, "te": 2000, "tier": 2, "desc": "TweetEval 3-class tweet sentiment classification"},
    # Multi-label NLP (direct transfer to Jigsaw Toxic!)
    {"id": "nlp_go_emotions_ml", "repo": "google-research-datasets/go_emotions", "cfg": "simplified", "kind": "multilabel_idx", "text": ["text"], "lbl": "labels", "n_labels": 28, "metric": "multilabel_auc", "gap": 0.58, "tr": 9000, "te": 2500, "tier": 3, "desc": "GoEmotions 28-label multi-label emotion detection (mean ROC-AUC)"},
    {"id": "nlp_civil_comments_ml", "repo": "google/civil_comments", "cfg": None, "kind": "multilabel_cols", "text": ["text"], "lbl_cols": ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack", "sexual_explicit"], "metric": "multilabel_auc", "gap": 0.65, "tr": 10000, "te": 2500, "tier": 3, "desc": "Civil Comments 7-label toxicity multi-label detection (mean ROC-AUC)"},
    # Text-Pair / NLI / Semantic Similarity / Acceptability
    {"id": "nlp_glue_mnli", "repo": "nyu-mll/glue", "cfg": "mnli", "kind": "cls", "text": ["premise", "hypothesis"], "lbl": "label", "metric": "log_loss", "gap": 0.38, "tr": 8000, "te": 2000, "tier": 2, "desc": "MNLI 3-class natural language inference (premise + hypothesis pair)"},
    {"id": "nlp_glue_qqp", "repo": "nyu-mll/glue", "cfg": "qqp", "kind": "bin", "text": ["question1", "question2"], "lbl": "label", "metric": "roc_auc", "gap": 0.62, "tr": 8000, "te": 2000, "tier": 2, "desc": "Quora Question Pairs duplicate question detection"},
    {"id": "nlp_glue_qnli", "repo": "nyu-mll/glue", "cfg": "qnli", "kind": "bin", "text": ["question", "sentence"], "lbl": "label", "metric": "roc_auc", "gap": 0.62, "tr": 8000, "te": 2000, "tier": 2, "desc": "QNLI question-sentence entailment pair classification"},
    {"id": "nlp_glue_mrpc", "repo": "nyu-mll/glue", "cfg": "mrpc", "kind": "bin", "text": ["sentence1", "sentence2"], "lbl": "label", "metric": "roc_auc", "gap": 0.50, "tr": 3600, "te": 1000, "tier": 2, "desc": "MRPC paraphrase equivalence pair classification"},
    {"id": "nlp_glue_stsb", "repo": "nyu-mll/glue", "cfg": "stsb", "kind": "reg", "text": ["sentence1", "sentence2"], "lbl": "label", "metric": "spearman", "gap": 0.62, "tr": 5700, "te": 1400, "tier": 2, "desc": "STS-B continuous semantic textual similarity (Spearman)"},
    {"id": "nlp_glue_cola", "repo": "nyu-mll/glue", "cfg": "cola", "kind": "bin", "text": ["sentence"], "lbl": "label", "metric": "roc_auc", "gap": 0.45, "tr": 7500, "te": 1043, "tier": 2, "desc": "CoLA grammatical acceptability binary detection"},
    # LLM Pairwise Preference (direct transfer to LMSYS Chatbot Arena!)
    {"id": "nlp_hh_rlhf_pref", "repo": "Anthropic/hh-rlhf", "cfg": None, "kind": "pref_hh", "metric": "log_loss", "gap": 0.14, "tr": 8000, "te": 2000, "tier": 3, "desc": "Anthropic HH-RLHF LLM response A vs B human preference prediction (LogLoss)"},
    {"id": "nlp_ultrafeedback_pref", "repo": "argilla/ultrafeedback-binarized-preferences-cleaned", "cfg": None, "kind": "pref_uf", "metric": "log_loss", "gap": 0.14, "tr": 8000, "te": 2000, "tier": 3, "desc": "UltraFeedback LLM response A vs B preference modeling (LogLoss)"},
    # Span Extraction (direct transfer to Tweet Sentiment Extraction!)
    {"id": "nlp_squad_span", "repo": "rajpurkar/squad", "cfg": None, "kind": "span", "metric": "jaccard", "gap": 0.50, "tr": 8000, "te": 2000, "tier": 3, "desc": "SQuAD extractive answer span prediction (word-level Jaccard)"},
]


def _extract_msg_text(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "\n".join(f"{m.get('role', '')}: {m.get('content', '')}" for m in x if isinstance(m, dict))
    return str(x)


def build_hf_nlp_task(out_root: Path, item: dict[str, Any]) -> dict[str, Any]:
    from datasets import load_dataset

    task_id = item["id"]
    task_dir = out_root / task_id
    if (task_dir / ".done").is_file():
        return json.loads((task_dir / "spec.json").read_text())

    rng = _seed_rng(task_id)
    ds = load_dataset(item["repo"], item.get("cfg"))
    kind = item["kind"]
    metric = item["metric"]
    gap = float(item["gap"])
    max_tr, max_te = int(item["tr"]), int(item["te"])

    # Pick train and labeled eval split
    tr_split = ds["train"]
    if kind == "span":
        te_split = ds["validation"]
    elif "validation_matched" in ds:
        te_split = ds["validation_matched"]
    elif "test" in ds and (
        kind not in ("cls", "bin", "ord", "reg")
        or item.get("lbl") not in ds["test"].column_names
        or min(ds["test"][item["lbl"]][:20]) >= 0
    ):
        # Verify test split has real labels (not -1 placeholders as in GLUE test!)
        te_cand = ds["test"]
        if kind in ("cls", "bin", "ord", "reg") and item["lbl"] in te_cand.column_names:
            sample_vals = te_cand[item["lbl"]][:50]
            if any(v == -1 or v is None for v in sample_vals):
                te_split = ds["validation"]
            else:
                te_split = te_cand
        else:
            te_split = te_cand
    elif "validation" in ds:
        te_split = ds["validation"]
    else:
        te_split = None

    def _split_from_single(df_all: pd.DataFrame, strat_col: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        n_tot = min(len(df_all), max_tr + max_te)
        df_sub = df_all.sample(n=n_tot, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
        strat = None
        if strat_col and df_sub[strat_col].value_counts().min() >= 2:
            strat = df_sub[strat_col]
        te_n = min(max_te, max(200, len(df_sub) // 5))
        return train_test_split(df_sub, test_size=te_n, stratify=strat, random_state=int(rng.integers(0, 2**31 - 1)))

    pub = task_dir / "public"
    pub.mkdir(parents=True, exist_ok=True)

    if kind in ("pref_hh", "pref_uf"):
        # Build balanced pairwise A/B preference dataset matching LMSYS Chatbot Arena format
        rows_tr = []
        rows_te = []
        src_tr = tr_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(tr_split), max_tr)))
        if te_split is not None and len(te_split) >= 200:
            src_te = te_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(te_split), max_te)))
        else:
            src_all = tr_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(tr_split), max_tr + max_te)))
            src_tr = src_all.select(range(max_tr))
            src_te = src_all.select(range(max_tr, len(src_all)))

        def _make_pair(ex: dict[str, Any], flip: bool) -> tuple[str, str, str, int]:
            if kind == "pref_hh":
                ch, rj = str(ex["chosen"])[:1600], str(ex["rejected"])[:1600]
                prompt = ""
                if "\n\nAssistant:" in ch:
                    prompt = ch.rsplit("\n\nAssistant:", 1)[0][:800]
                    ch = ch.rsplit("\n\nAssistant:", 1)[1][:1200]
                    rj = rj.rsplit("\n\nAssistant:", 1)[-1][:1200]
            else:
                prompt = str(ex.get("prompt", ""))[:800]
                ch = _extract_msg_text(ex["chosen"])[:1200]
                rj = _extract_msg_text(ex["rejected"])[:1200]
            if flip:
                return prompt, rj, ch, 1  # response_b wins
            return prompt, ch, rj, 0  # response_a wins

        for i, ex in enumerate(src_tr):
            pr, ra, rb, y = _make_pair(ex, bool(rng.integers(0, 2)))
            rows_tr.append({"id": f"tr_{i:05d}", "prompt": pr, "response_a": ra, "response_b": rb, "winner_b": y})
        y_te_list = []
        for i, ex in enumerate(src_te):
            pr, ra, rb, y = _make_pair(ex, bool(rng.integers(0, 2)))
            rows_te.append({"id": f"te_{i:05d}", "prompt": pr, "response_a": ra, "response_b": rb})
            y_te_list.append(y)

        tr_df = pd.DataFrame(rows_tr)
        te_df = pd.DataFrame(rows_te)
        y_tr = tr_df["winner_b"].values.astype(int)
        y_te = np.array(y_te_list, dtype=int)
        target_cols = ["winner_a", "winner_b"]
        onehot = np.eye(2, dtype=int)[y_te]
        labels_df = pd.DataFrame({"id": te_df["id"], "winner_a": onehot[:, 0], "winner_b": onehot[:, 1]})
        sample_df = pd.DataFrame({"id": te_df["id"], "winner_a": 0.5, "winner_b": 0.5})
        n_classes = 2

    elif kind == "span":
        src_tr = tr_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(tr_split), max_tr)))
        src_te = te_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(te_split), max_te)))
        rows_tr = []
        for i, ex in enumerate(src_tr):
            ans_list = ex["answers"]["text"]
            ans_txt = str(ans_list[0]) if ans_list else ""
            rows_tr.append({"id": f"tr_{i:05d}", "question": str(ex["question"])[:400], "context": str(ex["context"])[:1600], "selected_text": ans_txt})
        rows_te, ans_te = [], []
        for i, ex in enumerate(src_te):
            ans_list = ex["answers"]["text"]
            ans_txt = str(ans_list[0]) if ans_list else ""
            rows_te.append({"id": f"te_{i:05d}", "question": str(ex["question"])[:400], "context": str(ex["context"])[:1600]})
            ans_te.append(ans_txt)
        tr_df = pd.DataFrame(rows_tr)
        te_df = pd.DataFrame(rows_te)
        target_cols = ["selected_text"]
        labels_df = pd.DataFrame({"id": te_df["id"], "selected_text": ans_te})
        sample_df = pd.DataFrame({"id": te_df["id"], "selected_text": [""] * len(te_df)})
        y_tr, y_te, n_classes = np.zeros(len(tr_df)), np.zeros(len(te_df)), 0

    elif kind == "multilabel_idx":
        n_lbl = int(item["n_labels"])
        src_tr = tr_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(tr_split), max_tr)))
        src_te = te_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(te_split), max_te)))
        target_cols = [f"label_{c}" for c in range(n_lbl)]

        def _build_ml(src: Any, prefix: str, include_y: bool) -> tuple[pd.DataFrame, np.ndarray]:
            ymat = np.zeros((len(src), n_lbl), dtype=int)
            texts = []
            for i, ex in enumerate(src):
                texts.append(str(ex[item["text"][0]])[:1500])
                for lab in ex[item["lbl"]]:
                    if 0 <= int(lab) < n_lbl:
                        ymat[i, int(lab)] = 1
            d = {"id": [f"{prefix}_{i:05d}" for i in range(len(src))], "text": texts}
            if include_y:
                for c_i, cn in enumerate(target_cols):
                    d[cn] = ymat[:, c_i]
            return pd.DataFrame(d), ymat

        tr_df, y_tr = _build_ml(src_tr, "tr", True)
        te_df, y_te = _build_ml(src_te, "te", False)
        labels_df = pd.DataFrame({"id": te_df["id"], **{cn: y_te[:, i] for i, cn in enumerate(target_cols)}})
        sample_df = pd.DataFrame({"id": te_df["id"], **{cn: 0.05 for cn in target_cols}})
        n_classes = n_lbl

    elif kind == "multilabel_cols":
        lcols = list(item["lbl_cols"])
        target_cols = lcols
        src_tr = tr_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(tr_split), max_tr)))
        src_te = te_split.shuffle(seed=int(rng.integers(0, 2**31 - 1))).select(range(min(len(te_split), max_te)))

        def _build_mlc(src: Any, prefix: str, include_y: bool) -> tuple[pd.DataFrame, np.ndarray]:
            ymat = np.zeros((len(src), len(lcols)), dtype=int)
            texts = [str(ex[item["text"][0]])[:1500] for ex in src]
            for c_i, cn in enumerate(lcols):
                ymat[:, c_i] = (np.array(src[cn], dtype=float) >= 0.5).astype(int)
            d = {"id": [f"{prefix}_{i:05d}" for i in range(len(src))], "text": texts}
            if include_y:
                for c_i, cn in enumerate(lcols):
                    d[cn] = ymat[:, c_i]
            return pd.DataFrame(d), ymat

        tr_df, y_tr = _build_mlc(src_tr, "tr", True)
        te_df, y_te = _build_mlc(src_te, "te", False)
        labels_df = pd.DataFrame({"id": te_df["id"], **{cn: y_te[:, i] for i, cn in enumerate(target_cols)}})
        sample_df = pd.DataFrame({"id": te_df["id"], **{cn: 0.05 for cn in target_cols}})
        n_classes = len(lcols)

    else:
        tcols = list(item["text"])
        lcol = item["lbl"]

        def _to_df(split_obj: Any) -> pd.DataFrame:
            d = {tc: [str(x)[:1600] for x in split_obj[tc]] for tc in tcols}
            d["label"] = list(split_obj[lcol])
            return pd.DataFrame(d)

        if te_split is not None and len(te_split) >= 200:
            tr_full = _to_df(tr_split)
            te_full = _to_df(te_split)
            tr_full = tr_full[tr_full["label"].notna()].reset_index(drop=True)
            te_full = te_full[te_full["label"].notna()].reset_index(drop=True)
            if kind != "reg":
                uniq = sorted(set(tr_full["label"].tolist()) | set(te_full["label"].tolist()))
                rm = {u: i for i, u in enumerate(uniq)}
                tr_full["label"] = tr_full["label"].map(rm).astype(int)
                te_full["label"] = te_full["label"].map(rm).astype(int)
                tr_idx = _subsample_stratified(np.arange(len(tr_full)), tr_full["label"].values, max_tr, rng)
                te_idx = _subsample_stratified(np.arange(len(te_full)), te_full["label"].values, max_te, rng)
                tr_df = tr_full.iloc[tr_idx].reset_index(drop=True)
                te_df = te_full.iloc[te_idx].reset_index(drop=True)
            else:
                tr_df = tr_full.sample(n=min(len(tr_full), max_tr), random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
                te_df = te_full.sample(n=min(len(te_full), max_te), random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
        else:
            full_df = _to_df(tr_split)
            full_df = full_df[full_df["label"].notna()].reset_index(drop=True)
            if kind != "reg":
                uniq = sorted(set(full_df["label"].tolist()))
                rm = {u: i for i, u in enumerate(uniq)}
                full_df["label"] = full_df["label"].map(rm).astype(int)
                tr_df, te_df = _split_from_single(full_df, strat_col="label")
            else:
                tr_df, te_df = _split_from_single(full_df, strat_col=None)
            tr_df = tr_df.reset_index(drop=True)
            te_df = te_df.reset_index(drop=True)

        tr_df.insert(0, "id", [f"tr_{i:05d}" for i in range(len(tr_df))])
        te_df.insert(0, "id", [f"te_{i:05d}" for i in range(len(te_df))])
        y_tr = tr_df["label"].values
        y_te = te_df["label"].values
        te_df = te_df.drop(columns=["label"])

        if kind == "bin":
            n_classes = 2
            target_cols = ["target"]
            labels_df = pd.DataFrame({"id": te_df["id"], "target": y_te.astype(int)})
            sample_df = pd.DataFrame({"id": te_df["id"], "target": 0.5})
        elif kind == "reg":
            n_classes = 0
            target_cols = ["target"]
            labels_df = pd.DataFrame({"id": te_df["id"], "target": y_te.astype(float)})
            sample_df = pd.DataFrame({"id": te_df["id"], "target": float(np.mean(y_tr))})
        elif kind == "ord":
            n_classes = int(max(y_tr.max(), y_te.max()) + 1)
            target_cols = ["label"]
            labels_df = pd.DataFrame({"id": te_df["id"], "label": y_te.astype(int)})
            sample_df = pd.DataFrame({"id": te_df["id"], "label": int(np.median(y_tr))})
        else:
            n_classes = int(max(y_tr.max(), y_te.max()) + 1)
            target_cols = [f"class_{c}" for c in range(n_classes)]
            onehot = np.eye(n_classes, dtype=int)[y_te.astype(int)]
            labels_df = pd.DataFrame({"id": te_df["id"], **{c: onehot[:, i] for i, c in enumerate(target_cols)}})
            sample_df = pd.DataFrame({"id": te_df["id"], **{c: round(1.0 / n_classes, 5) for c in target_cols}})

    tr_df.to_csv(pub / "train.csv", index=False)
    te_df.to_csv(pub / "test.csv", index=False)

    base_v, pass_v, strong_v, lower = _calibrate_dummy_and_thresholds(
        metric=metric, y_train=np.asarray(y_tr), y_test=np.asarray(y_te), n_classes=max(2, n_classes), difficulty_gap=gap
    )
    desc = f"""# {item['desc']} (`{task_id}`)

## Overview
Real-world NLP competition from `{item['repo']}`. Leverage GPU pretrained Transformers (`microsoft/deberta-v3-small`, `microsoft/deberta-v3-base`, `roberta-base`, `distilbert-base-uncased` cached locally in `$HF_HOME`) and/or strong TF-IDF + SVD + GBDT ensembles with proper CV & calibration.

## Files in `./data/`
- `train.csv`: {len(tr_df)} rows, columns: `{list(tr_df.columns)[:12]}`.
- `test.csv`: {len(te_df)} rows, columns: `{list(te_df.columns)[:12]}`.
- `sample_submission.csv`: required submission columns (`id`, plus {len(target_cols)} target column(s): `{target_cols[:6]}`).

## Evaluation Metric
- Metric: **`{metric}`** ({'lower is better' if lower else 'higher is better'}).
- Save predictions to `./submission/submission.csv` (or `./submission.csv`).
"""
    spec = {
        "task_id": task_id,
        "modality": "nlp",
        "source": f"hf:{item['repo']}",
        "metric": metric,
        "lower_is_better": lower,
        "id_col": "id",
        "target_cols": target_cols,
        "n_train": len(tr_df),
        "n_test": len(te_df),
        "n_classes": n_classes,
        "baseline_threshold": base_v,
        "pass_threshold": pass_v,
        "strong_threshold": strong_v,
        "tier": int(item["tier"]),
    }
    _write_task_files(task_dir, spec=spec, description_md=desc, labels_df=labels_df, sample_sub_df=sample_df)
    return spec


# ---------------------------------------------------------------------------
# 4. Real Audio (3 HF WAV) & Monash Multivariate Time-Series (8 .npy) = 11 tasks
# ---------------------------------------------------------------------------
HF_AUDIO_TASKS = [
    ("aud_esc50", "ashraq/esc50", None, "audio", "target", 50, "log_loss", 0.45, 1600, 400, 3, "ESC-50 50-class environmental sound classification"),
    ("aud_minds14", "PolyAI/minds14", "en-US", "audio", "intent_class", 14, "log_loss", 0.35, 450, 113, 2, "MINDS-14 spoken banking 14-class intent audio classification"),
    ("aud_emodb", "renumics/emodb", None, "audio", "emotion", 7, "log_loss", 0.40, 420, 115, 2, "Berlin EmoDB 7-class speech emotion recognition"),
]


def build_hf_audio_task(out_root: Path, item: tuple[Any, ...]) -> dict[str, Any]:
    import librosa
    import soundfile as sf
    from datasets import Audio, load_dataset

    task_id, repo, cfg, aud_col, lbl_col, _, metric, gap, max_tr, max_te, tier, desc_short = item
    task_dir = out_root / task_id
    if (task_dir / ".done").is_file():
        return json.loads((task_dir / "spec.json").read_text())

    rng = _seed_rng(task_id)
    ds = load_dataset(repo, cfg)
    full = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
    full = full.cast_column(aud_col, Audio(decode=False))

    raw_lbls = full[lbl_col]
    uniq = sorted(set(raw_lbls))
    rm = {u: i for i, u in enumerate(uniq)}
    y_all = np.array([rm[u] for u in raw_lbls], dtype=int)
    n_classes = len(uniq)
    te_n = min(max_te, max(n_classes, len(y_all) // 5))
    can_strat = (np.bincount(y_all).min() >= 2) and (te_n >= n_classes) and ((len(y_all) - te_n) >= n_classes)
    tr_idx, te_idx = train_test_split(
        np.arange(len(y_all)),
        test_size=te_n,
        stratify=y_all if can_strat else None,
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    if len(tr_idx) > max_tr:
        tr_idx = _subsample_stratified(tr_idx, y_all[tr_idx], max_tr, rng)

    pub = task_dir / "public"
    (pub / "train_wav").mkdir(parents=True, exist_ok=True)
    (pub / "test_wav").mkdir(parents=True, exist_ok=True)

    def _decode_wav(aud_obj: dict[str, Any]) -> tuple[np.ndarray, int]:
        raw_b = aud_obj.get("bytes")
        if raw_b:
            try:
                arr, sr = sf.read(io.BytesIO(raw_b), dtype="float32")
            except Exception:
                arr, sr = librosa.load(io.BytesIO(raw_b), sr=16000, mono=True)
        else:
            arr, sr = librosa.load(aud_obj["path"], sr=16000, mono=True)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if sr != 16000:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            sr = 16000
        return arr, int(sr)

    tr_rows = []
    for i, idx in enumerate(tr_idx):
        ex = full[int(idx)]
        arr, sr = _decode_wav(ex[aud_col])
        fname = f"tr_{i:05d}.wav"
        sf.write(pub / "train_wav" / fname, arr, sr)
        tr_rows.append({"id": f"tr_{i:05d}", "audio_path": f"train_wav/{fname}", "sr": sr, "duration_s": round(len(arr) / max(1, sr), 3), "label": int(y_all[idx])})

    te_rows = []
    for i, idx in enumerate(te_idx):
        ex = full[int(idx)]
        arr, sr = _decode_wav(ex[aud_col])
        fname = f"te_{i:05d}.wav"
        sf.write(pub / "test_wav" / fname, arr, sr)
        te_rows.append({"id": f"te_{i:05d}", "audio_path": f"test_wav/{fname}", "sr": sr, "duration_s": round(len(arr) / max(1, sr), 3)})

    y_tr, y_te = y_all[tr_idx], y_all[te_idx]
    pd.DataFrame(tr_rows).to_csv(pub / "train.csv", index=False)
    pd.DataFrame(te_rows).to_csv(pub / "test.csv", index=False)
    target_cols = [f"class_{c}" for c in range(n_classes)]
    onehot = np.eye(n_classes, dtype=int)[y_te]
    labels_df = pd.DataFrame({"id": [r["id"] for r in te_rows], **{c: onehot[:, i] for i, c in enumerate(target_cols)}})
    sample_df = pd.DataFrame({"id": [r["id"] for r in te_rows], **{c: round(1.0 / n_classes, 5) for c in target_cols}})

    base_v, pass_v, strong_v, lower = _calibrate_dummy_and_thresholds(
        metric=metric, y_train=y_tr, y_test=y_te, n_classes=n_classes, difficulty_gap=gap
    )
    desc = f"""# {desc_short} (`{task_id}`)

## Overview
Real audio classification competition from `{repo}`. Extract log-mel spectrograms (`librosa` / `torchaudio`) and train GPU 2D-CNN (`timm` ResNet/ConvNeXt/EfficientNet) or 1D-CNN models with SpecAugment, MixUp, and K-fold CV.

## Files in `./data/`
- `train.csv`: {len(tr_rows)} 16kHz WAV clips (`id,audio_path,sr,duration_s,label`, {n_classes} classes).
- `test.csv`: {len(te_rows)} 16kHz WAV clips (`id,audio_path,sr,duration_s`).
- `train_wav/` & `test_wav/`: real PCM WAV audio files.
- `sample_submission.csv`: `id` + {n_classes} calibrated class probabilities.

## Evaluation Metric
- Metric: **`{metric}`** (lower is better).
- Save submission to `./submission/submission.csv` (or `./submission.csv`).
"""
    spec = {
        "task_id": task_id,
        "modality": "audio",
        "source": f"hf:{repo}",
        "metric": metric,
        "lower_is_better": lower,
        "id_col": "id",
        "target_cols": target_cols,
        "n_train": len(tr_rows),
        "n_test": len(te_rows),
        "n_classes": n_classes,
        "baseline_threshold": base_v,
        "pass_threshold": pass_v,
        "strong_threshold": strong_v,
        "tier": tier,
    }
    _write_task_files(task_dir, spec=spec, description_md=desc, labels_df=labels_df, sample_sub_df=sample_df)
    return spec


MONASH_TS_TASKS = [
    ("ts_uci_har", "monster-monash/UCIActivity", "UCIActivity_X.npy", "UCIActivity_y.npy", "log_loss", 0.65, 6000, 1800, 1, "UCI Human Activity Recognition 9-channel IMU time-series"),
    ("ts_wisdm", "monster-monash/WISDM", "WISDM_X.npy", "WISDM_y.npy", "log_loss", 0.55, 7000, 2000, 2, "WISDM 18-class wearable accelerometer activity time-series"),
    ("ts_ford_challenge", "monster-monash/FordChallenge", "FordChallenge_X.npy", "FordChallenge_y.npy", "roc_auc", 0.50, 8000, 2000, 2, "Ford Stay-Alert driver sensor multivariate time-series"),
    ("ts_usc_activity", "monster-monash/USCActivity", "USCActivity_X.npy", "USCActivity_y.npy", "log_loss", 0.55, 8000, 2000, 2, "USC-HAD 12-class 6-channel motion sensor time-series"),
    ("ts_pedestrian", "monster-monash/Pedestrian", "Pedestrian_X.npy", "Pedestrian_y.npy", "log_loss", 0.50, 8000, 2000, 3, "Melbourne Pedestrian 82-location hourly traffic time-series"),
    ("ts_insect_sound", "monster-monash/InsectSound", "InsectSound_X.npy", "InsectSound_y.npy", "log_loss", 0.58, 8000, 2000, 3, "InsectSound 10-species wingbeat acoustic waveform time-series"),
    ("ts_tiselac", "monster-monash/Tiselac", "Tiselac_X.npy", "Tiselac_y.npy", "log_loss", 0.60, 8000, 2000, 2, "TiSeLaC 9-class multispectral satellite land-cover time-series"),
    ("ts_ucr_ford_reg", "monster-monash/UCIActivity", "UCIActivity_X.npy", "UCIActivity_y.npy", "mae", 0.40, 6000, 1800, 2, "IMU future-window energy/magnitude sequential regression (MAE)"),
]


def build_monash_ts_task(out_root: Path, item: tuple[Any, ...]) -> dict[str, Any]:
    task_id, repo, x_fn, y_fn, metric, gap, max_tr, max_te, tier, desc_short = item
    task_dir = out_root / task_id
    if (task_dir / ".done").is_file():
        return json.loads((task_dir / "spec.json").read_text())

    rng = _seed_rng(task_id)
    base_url = f"https://huggingface.co/datasets/{repo}/resolve/main"
    cache_dir = Path("/tmp/mlebench_cache/monash")
    cache_dir.mkdir(parents=True, exist_ok=True)
    x_cache = cache_dir / x_fn
    y_cache = cache_dir / y_fn
    if not x_cache.is_file():
        x_cache.write_bytes(_download_bytes(f"{base_url}/{x_fn}"))
    if not y_cache.is_file():
        y_cache.write_bytes(_download_bytes(f"{base_url}/{y_fn}"))

    X = np.load(x_cache, mmap_mode="r")
    y_raw = np.load(y_cache)
    if X.ndim == 2:
        X = X[:, None, :]  # (N, 1, T)

    if metric == "mae":
        # Create a real sequence forecasting/regression target from the real IMU trajectory tail!
        # Predict mean L2 acceleration energy of the final 25% of the window given the first 75%.
        t_cut = max(8, int(X.shape[2] * 0.75))
        n_sel = min(len(X), max_tr + max_te)
        idx_all = rng.choice(len(X), size=n_sel, replace=False)
        X_full = np.asarray(X[idx_all], dtype=np.float32)
        X_in = X_full[:, :, :t_cut]
        y_reg = np.sqrt(np.mean(X_full[:, :, t_cut:] ** 2, axis=(1, 2))).astype(np.float32)
        tr_i, te_i = train_test_split(np.arange(len(idx_all)), test_size=min(max_te, len(idx_all) // 4), random_state=int(rng.integers(0, 2**31 - 1)))
        x_tr, y_tr = X_in[tr_i], y_reg[tr_i]
        x_te, y_te = X_in[te_i], y_reg[te_i]
        n_classes = 0
    else:
        uniq = sorted(set(y_raw.reshape(-1).tolist()))
        rm = {u: i for i, u in enumerate(uniq)}
        y_all = np.array([rm[u] for u in y_raw.reshape(-1)], dtype=int)
        n_classes = len(uniq)
        sel = _subsample_stratified(np.arange(len(y_all)), y_all, max_tr + max_te, rng)
        y_sel = y_all[sel]
        tr_rel, te_rel = train_test_split(
            np.arange(len(sel)),
            test_size=min(max_te, max(300, len(sel) // 4)),
            stratify=y_sel if np.bincount(y_sel).min() >= 2 else None,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        x_tr = np.asarray(X[sel[tr_rel]], dtype=np.float32)
        y_tr = y_sel[tr_rel]
        x_te = np.asarray(X[sel[te_rel]], dtype=np.float32)
        y_te = y_sel[te_rel]

    pub = task_dir / "public"
    pub.mkdir(parents=True, exist_ok=True)
    tr_ids = np.array([f"tr_{i:05d}" for i in range(len(x_tr))])
    te_ids = np.array([f"te_{i:05d}" for i in range(len(x_te))])
    np.savez_compressed(pub / "train.npz", x=x_tr, y=y_tr, id=tr_ids)
    np.savez_compressed(pub / "test.npz", x=x_te, id=te_ids)

    if metric == "mae":
        target_cols = ["target"]
        labels_df = pd.DataFrame({"id": te_ids, "target": y_te})
        sample_df = pd.DataFrame({"id": te_ids, "target": float(np.median(y_tr))})
    elif metric == "roc_auc":
        target_cols = ["target"]
        labels_df = pd.DataFrame({"id": te_ids, "target": y_te.astype(int)})
        sample_df = pd.DataFrame({"id": te_ids, "target": 0.5})
    else:
        target_cols = [f"class_{c}" for c in range(n_classes)]
        onehot = np.eye(n_classes, dtype=int)[y_te.astype(int)]
        labels_df = pd.DataFrame({"id": te_ids, **{c: onehot[:, i] for i, c in enumerate(target_cols)}})
        sample_df = pd.DataFrame({"id": te_ids, **{c: round(1.0 / n_classes, 5) for c in target_cols}})

    base_v, pass_v, strong_v, lower = _calibrate_dummy_and_thresholds(
        metric=metric, y_train=y_tr, y_test=y_te, n_classes=max(2, n_classes), difficulty_gap=gap
    )
    desc = f"""# {desc_short} (`{task_id}`)

## Overview
Real multivariate time-series competition from `{repo}`. Train GPU 1D-CNN / ResNet1D / BiLSTM / Transformer sequence models (optionally blended with spectral FFT + statistical GBDT features) using K-fold CV.

## Files in `./data/`
- `train.npz`: arrays `x` shape `{tuple(x_tr.shape)}` (float32 `(N, C, T)`), `y` shape `{tuple(y_tr.shape)}`, `id`.
- `test.npz`: arrays `x` shape `{tuple(x_te.shape)}` (float32 `(N, C, T)`), `id`.
- `sample_submission.csv`: `id` + {len(target_cols)} target column(s) (`{target_cols[:6]}`).

## Evaluation Metric
- Metric: **`{metric}`** ({'lower is better' if lower else 'higher is better'}).
- Save predictions to `./submission/submission.csv` (or `./submission.csv`).
"""
    spec = {
        "task_id": task_id,
        "modality": "timeseries",
        "source": f"hf:{repo}",
        "metric": metric,
        "lower_is_better": lower,
        "id_col": "id",
        "target_cols": target_cols,
        "n_train": len(x_tr),
        "n_test": len(x_te),
        "n_classes": n_classes,
        "baseline_threshold": base_v,
        "pass_threshold": pass_v,
        "strong_threshold": strong_v,
        "tier": tier,
    }
    _write_task_files(task_dir, spec=spec, description_md=desc, labels_df=labels_df, sample_sub_df=sample_df)
    return spec


# ---------------------------------------------------------------------------
# 5. MoleculeNet SMILES Chemoinformatics (9 real tasks from S3)
# ---------------------------------------------------------------------------
MOLECULENET_TASKS = [
    ("mol_bbbp", "BBBP.csv", "smiles", ["p_np"], "roc_auc", 0.65, 2, "MoleculeNet BBBP blood-brain barrier permeability (SMILES)"),
    ("mol_bace", "bace.csv", "mol", ["Class"], "roc_auc", 0.60, 2, "MoleculeNet BACE-1 inhibitor binding classification (SMILES)"),
    ("mol_clintox", "clintox.csv.gz", "smiles", ["FDA_APPROVED", "CT_TOX"], "multilabel_auc", 0.55, 2, "MoleculeNet ClinTox 2-label FDA/toxicity prediction (SMILES)"),
    ("mol_hiv", "HIV.csv", "smiles", ["HIV_active"], "roc_auc", 0.45, 3, "MoleculeNet HIV imbalanced antiviral screening (SMILES)"),
    ("mol_tox21", "tox21.csv.gz", "smiles", ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase", "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma", "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"], "multilabel_auc", 0.52, 3, "MoleculeNet Tox21 12-assay multi-label toxicity with missing labels (SMILES)"),
    ("mol_sider", "sider.csv.gz", "smiles", None, "multilabel_auc", 0.22, 3, "MoleculeNet SIDER 27-organ drug side-effect multi-label (SMILES)"),
    ("mol_esol", "delaney-processed.csv", "smiles", ["measured log solubility in mols per litre"], "rmse", 0.52, 2, "MoleculeNet ESOL aqueous solubility regression (SMILES)"),
    ("mol_lipophilicity", "Lipophilicity.csv", "smiles", ["exp"], "rmse", 0.35, 2, "MoleculeNet Lipophilicity octanol/water logD regression (SMILES)"),
    ("mol_freesolv", "SAMPL.csv", "smiles", ["expt"], "rmse", 0.55, 2, "MoleculeNet FreeSolv hydration free energy regression (SMILES)"),
]


def build_moleculenet_task(out_root: Path, item: tuple[Any, ...]) -> dict[str, Any]:
    task_id, fname, smiles_col, target_cols, metric, gap, tier, desc_short = item
    task_dir = out_root / task_id
    if (task_dir / ".done").is_file():
        return json.loads((task_dir / "spec.json").read_text())

    rng = _seed_rng(task_id)
    url = f"https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/{fname}"
    raw = _download_bytes(url)
    if fname.endswith(".gz"):
        raw = gzip.decompress(raw)
    df = pd.read_csv(io.BytesIO(raw))
    df = df[df[smiles_col].notna()].reset_index(drop=True)

    if target_cols is None:
        # SIDER: all columns except smiles
        target_cols = [c for c in df.columns if c != smiles_col]
    # Clean target col names to safe identifiers
    clean_cols = [f"t_{i}" if len(c) > 24 or " " in c else c for i, c in enumerate(target_cols)]
    col_map = dict(zip(target_cols, clean_cols))
    work = pd.DataFrame({"smiles": df[smiles_col].astype(str)})
    for orig, cln in col_map.items():
        work[cln] = pd.to_numeric(df[orig], errors="coerce")

    if len(clean_cols) == 1:
        work = work[work[clean_cols[0]].notna()].reset_index(drop=True)
    if len(work) > 12000:
        if metric == "roc_auc":
            idx = _subsample_stratified(np.arange(len(work)), work[clean_cols[0]].astype(int).values, 12000, rng)
            work = work.iloc[idx].reset_index(drop=True)
        else:
            work = work.sample(n=12000, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)

    strat = work[clean_cols[0]].astype(int) if (metric == "roc_auc" and work[clean_cols[0]].value_counts().min() >= 2) else None
    tr_df, te_df = train_test_split(work, test_size=0.2, stratify=strat, random_state=int(rng.integers(0, 2**31 - 1)))
    tr_df = tr_df.reset_index(drop=True)
    te_df = te_df.reset_index(drop=True)
    tr_df.insert(0, "id", [f"tr_{i:05d}" for i in range(len(tr_df))])
    te_df.insert(0, "id", [f"te_{i:05d}" for i in range(len(te_df))])

    pub = task_dir / "public"
    pub.mkdir(parents=True, exist_ok=True)
    tr_df.to_csv(pub / "train.csv", index=False)
    te_df[["id", "smiles"]].to_csv(pub / "test.csv", index=False)

    labels_df = te_df[["id", *clean_cols]].copy()
    if metric == "rmse":
        y_tr = tr_df[clean_cols[0]].values.astype(float)
        y_te = te_df[clean_cols[0]].values.astype(float)
        sample_df = pd.DataFrame({"id": te_df["id"], clean_cols[0]: float(np.mean(y_tr))})
    else:
        y_tr = np.zeros(len(tr_df))
        y_te = np.zeros(len(te_df))
        sample_df = pd.DataFrame({"id": te_df["id"], **{c: 0.1 for c in clean_cols}})

    base_v, pass_v, strong_v, lower = _calibrate_dummy_and_thresholds(
        metric=metric, y_train=y_tr, y_test=y_te, n_classes=2, difficulty_gap=gap
    )
    desc = f"""# {desc_short} (`{task_id}`)

## Overview
Real molecular property prediction competition from MoleculeNet (`{fname}`). `rdkit` is installed in the Python environment! Combine Morgan fingerprints / RDKit physicochemical descriptors / SMILES character/BPE n-grams / GPU neural networks (PyTorch MLP/1D-CNN/Transformer) + GBDT ensembles with K-fold CV. Note: multi-label datasets (e.g. Tox21) may contain NaN assay labels in `train.csv` — mask NaNs during loss computation!

## Files in `./data/`
- `train.csv`: {len(tr_df)} molecules (`id,smiles` + {len(clean_cols)} target col(s): `{clean_cols[:6]}`).
- `test.csv`: {len(te_df)} molecules (`id,smiles`).
- `sample_submission.csv`: `id` + `{clean_cols[:6]}`.

## Evaluation Metric
- Metric: **`{metric}`** ({'lower is better' if lower else 'higher is better'}).
- Save predictions to `./submission/submission.csv` (or `./submission.csv`).
"""
    spec = {
        "task_id": task_id,
        "modality": "molecular",
        "source": f"moleculenet:{fname}",
        "metric": metric,
        "lower_is_better": lower,
        "id_col": "id",
        "target_cols": clean_cols,
        "n_train": len(tr_df),
        "n_test": len(te_df),
        "n_classes": 2 if metric != "rmse" else 0,
        "baseline_threshold": base_v,
        "pass_threshold": pass_v,
        "strong_threshold": strong_v,
        "tier": tier,
    }
    _write_task_files(task_dir, spec=spec, description_md=desc, labels_df=labels_df, sample_sub_df=sample_df)
    return spec


# ---------------------------------------------------------------------------
# 6. Real Hard Tabular Competitions (37 from inria-soda/tabular-benchmark)
# ---------------------------------------------------------------------------
HF_TABULAR_TASKS = [
    # 18 Classification (binary ROC-AUC / multiclass)
    ("tab_electricity", "clf_cat_electricity", "roc_auc", 0.72, 1, "NSW Electricity market temporal price movement classification"),
    ("tab_covertype", "clf_cat_covertype", "roc_auc", 0.75, 2, "Forest Covertype cartographic classification"),
    ("tab_higgs", "clf_num_Higgs", "roc_auc", 0.52, 2, "CERN Higgs Boson particle physics kinematic classification"),
    ("tab_miniboone", "clf_num_MiniBooNE", "roc_auc", 0.85, 2, "Fermilab MiniBooNE neutrino identification"),
    ("tab_jannis", "clf_num_jannis", "roc_auc", 0.62, 2, "Jannis high-dimensional numeric classification"),
    ("tab_credit", "clf_num_credit", "roc_auc", 0.58, 1, "Consumer credit default risk classification"),
    ("tab_bank_mkt", "clf_num_bank-marketing", "roc_auc", 0.68, 1, "Portuguese bank term-deposit marketing classification"),
    ("tab_magic_tel", "clf_num_MagicTelescope", "roc_auc", 0.75, 1, "MAGIC Gamma Telescope high-energy signal classification"),
    ("tab_pol", "clf_num_pol", "roc_auc", 0.90, 2, "Pol telecommunications high-interaction binary classification"),
    ("tab_eye_move", "clf_cat_eye_movements", "roc_auc", 0.42, 2, "Eye-tracking reading relevance classification"),
    ("tab_albert", "clf_cat_albert", "roc_auc", 0.44, 3, "Albert 78-feature mixed categorical AutoML classification"),
    ("tab_road_safety", "clf_cat_road-safety", "roc_auc", 0.62, 2, "UK Road Safety mixed categorical accident classification"),
    ("tab_compas", "clf_cat_compas-two-years", "roc_auc", 0.42, 2, "COMPAS recidivism risk tabular classification"),
    ("tab_cc_default", "clf_cat_default-of-credit-card-clients", "roc_auc", 0.50, 1, "Taiwan credit card default payment prediction"),
    ("tab_bioresponse", "clf_num_Bioresponse", "roc_auc", 0.62, 3, "Kaggle Bioresponse 419-descriptor molecular activity classification"),
    ("tab_diabetes130", "clf_num_Diabetes130US", "roc_auc", 0.36, 2, "US 130-Hospital Diabetes readmission risk prediction"),
    ("tab_heloc", "clf_num_heloc", "roc_auc", 0.52, 2, "FICO HELOC home equity credit risk classification"),
    ("tab_house16h_clf", "clf_num_house_16H", "roc_auc", 0.78, 1, "US Census House-16H median price tier classification"),
    # 19 Regression (RMSE / RMSLE / MAE)
    ("tab_reg_allstate", "reg_cat_Allstate_Claims_Severity", "mae", 0.30, 3, "Kaggle Allstate Insurance Claims Severity heavy-tailed regression (MAE)"),
    ("tab_reg_mercedes", "reg_cat_Mercedes_Benz_Greener_Manufacturing", "rmse", 0.38, 3, "Kaggle Mercedes-Benz Greener Manufacturing 359-feature test-bench time (RMSE)"),
    ("tab_reg_airlines", "reg_cat_Airlines_DepDelay_1M", "rmse", 0.16, 3, "US Airlines 1M Departure Delay mixed-categorical regression (RMSE)"),
    ("tab_reg_bikeshare", "reg_cat_Bike_Sharing_Demand", "rmsle", 0.55, 2, "Kaggle Bike Sharing Demand hourly count regression (RMSLE)"),
    ("tab_reg_brazil_house", "reg_cat_Brazilian_houses", "rmsle", 0.68, 2, "Brazilian Real Estate Rental Price regression (RMSLE)"),
    ("tab_reg_sgemm_gpu", "reg_cat_SGEMM_GPU_kernel_performance", "rmsle", 0.72, 2, "SGEMM GPU Kernel execution time nonlinear regression (RMSLE)"),
    ("tab_reg_abalone", "reg_cat_abalone", "rmse", 0.28, 1, "Abalone biological age physical measurement regression (RMSE)"),
    ("tab_reg_zurich", "reg_cat_delays_zurich_transport", "mae", 0.22, 3, "Zurich public transport delay spatiotemporal regression (MAE)"),
    ("tab_reg_diamonds", "reg_cat_diamonds", "rmsle", 0.80, 1, "Diamonds carat/cut/clarity price regression (RMSLE)"),
    ("tab_reg_house_sales", "reg_cat_house_sales", "rmsle", 0.65, 2, "King County House Sales geospatial regression (RMSLE)"),
    ("tab_reg_med_charges", "reg_cat_medical_charges", "rmsle", 0.55, 2, "US Inpatient Medical Charges hospital regression (RMSLE)"),
    ("tab_reg_nyc_green", "reg_cat_nyc-taxi-green-dec-2016", "mae", 0.45, 2, "NYC Green Taxi trip tip/fare tabular regression (MAE)"),
    ("tab_reg_ukair", "reg_cat_particulate-matter-ukair-2017", "rmse", 0.40, 2, "UK Air Quality PM10 environmental sensor regression (RMSE)"),
    ("tab_reg_seattlecrime", "reg_cat_seattlecrime6", "rmse", 0.22, 2, "Seattle Crime spatiotemporal count regression (RMSE)"),
    ("tab_reg_ailerons", "reg_num_Ailerons", "rmse", 0.55, 1, "F-16 Aircraft Ailerons flight control regression (RMSE)"),
    ("tab_reg_miami", "reg_num_MiamiHousing2016", "rmsle", 0.65, 2, "Miami 2016 Real Estate geospatial regression (RMSLE)"),
    ("tab_reg_cpu_act", "reg_num_cpu_act", "rmse", 0.78, 1, "UNIX Server CPU activity system telemetry regression (RMSE)"),
    ("tab_reg_elevators", "reg_num_elevators", "rmse", 0.58, 1, "F-16 Aircraft Elevators aerodynamic regression (RMSE)"),
    ("tab_reg_superconduct", "reg_num_superconduct", "rmse", 0.65, 3, "Superconductor critical temperature 81-feature physics regression (RMSE)"),
]


def build_hf_tabular_task(out_root: Path, item: tuple[Any, ...]) -> dict[str, Any]:
    from datasets import load_dataset

    task_id, cfg, metric, gap, tier, desc_short = item
    task_dir = out_root / task_id
    if (task_dir / ".done").is_file():
        return json.loads((task_dir / "spec.json").read_text())

    rng = _seed_rng(task_id)
    ds = load_dataset("inria-soda/tabular-benchmark", cfg, split="train")
    df = ds.to_pandas()
    # Target is the last column in inria-soda/tabular-benchmark
    target_col = df.columns[-1]
    feat_cols = list(df.columns[:-1])

    max_rows = 20000
    if len(df) > max_rows:
        if metric == "roc_auc":
            y_tmp = pd.factorize(df[target_col])[0]
            idx = _subsample_stratified(np.arange(len(df)), y_tmp, max_rows, rng)
            df = df.iloc[idx].reset_index(drop=True)
        else:
            df = df.sample(n=max_rows, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)

    if metric == "roc_auc":
        vals = sorted(df[target_col].dropna().unique().tolist())
        # Map to 0/1 cleanly
        pos = vals[-1]
        df[target_col] = (df[target_col] == pos).astype(int)
        strat = df[target_col] if df[target_col].value_counts().min() >= 2 else None
    else:
        df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
        df = df[df[target_col].notna()].reset_index(drop=True)
        if metric == "rmsle":
            # Ensure non-negative scale for RMSLE
            mn = float(df[target_col].min())
            if mn < 0:
                df[target_col] = df[target_col] - mn
        strat = None

    tr_df, te_df = train_test_split(df, test_size=0.2, stratify=strat, random_state=int(rng.integers(0, 2**31 - 1)))
    tr_df = tr_df.reset_index(drop=True)
    te_df = te_df.reset_index(drop=True)
    tr_df.insert(0, "id", [f"tr_{i:05d}" for i in range(len(tr_df))])
    te_df.insert(0, "id", [f"te_{i:05d}" for i in range(len(te_df))])

    y_tr = tr_df[target_col].values
    y_te = te_df[target_col].values

    pub = task_dir / "public"
    pub.mkdir(parents=True, exist_ok=True)
    tr_df.to_csv(pub / "train.csv", index=False)
    te_df[["id", *feat_cols]].to_csv(pub / "test.csv", index=False)

    labels_df = pd.DataFrame({"id": te_df["id"], "target": y_te})
    default_pred = 0.5 if metric == "roc_auc" else float(np.median(y_tr))
    sample_df = pd.DataFrame({"id": te_df["id"], "target": default_pred})

    base_v, pass_v, strong_v, lower = _calibrate_dummy_and_thresholds(
        metric=metric, y_train=y_tr, y_test=y_te, n_classes=2, difficulty_gap=gap
    )
    desc = f"""# {desc_short} (`{task_id}`)

## Overview
Real-world tabular competition from `inria-soda/tabular-benchmark` (`{cfg}`). Build strong K-fold CV pipelines combining feature engineering, GPU/CPU GBDTs (LightGBM, XGBoost, CatBoost), and PyTorch tabular neural nets (MLP/ResNet) with out-of-fold blending.

## Files in `./data/`
- `train.csv`: {len(tr_df)} rows × {len(feat_cols)} features + target column `{target_col}`.
- `test.csv`: {len(te_df)} rows × {len(feat_cols)} features (with `id`).
- `sample_submission.csv`: columns `id,target`.

## Evaluation Metric
- Metric: **`{metric}`** ({'lower is better' if lower else 'higher is better'}).
- Save predictions to `./submission/submission.csv` (or `./submission.csv`).
"""
    spec = {
        "task_id": task_id,
        "modality": "tabular",
        "source": f"hf:inria-soda/tabular-benchmark:{cfg}",
        "metric": metric,
        "lower_is_better": lower,
        "id_col": "id",
        "target_cols": ["target"],
        "n_train": len(tr_df),
        "n_test": len(te_df),
        "n_classes": 2 if metric == "roc_auc" else 0,
        "baseline_threshold": base_v,
        "pass_threshold": pass_v,
        "strong_threshold": strong_v,
        "tier": tier,
    }
    _write_task_files(task_dir, spec=spec, description_md=desc, labels_df=labels_df, sample_sub_df=sample_df)
    return spec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mlebench_open_data")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, Any, Any]] = []
    for it in MEDMNIST_TASKS:
        jobs.append((it[0], build_medmnist_task, it))
    for it in HF_VISION_TASKS:
        jobs.append((it[0], build_hf_vision_task, it))
    for it in HF_NLP_TASKS:
        jobs.append((it["id"], build_hf_nlp_task, it))
    for it in HF_AUDIO_TASKS:
        jobs.append((it[0], build_hf_audio_task, it))
    for it in MONASH_TS_TASKS:
        jobs.append((it[0], build_monash_ts_task, it))
    for it in MOLECULENET_TASKS:
        jobs.append((it[0], build_moleculenet_task, it))
    for it in HF_TABULAR_TASKS:
        jobs.append((it[0], build_hf_tabular_task, it))

    print(f"Materializing {len(jobs)} real-world multi-modal GPU competitions into {out_root} (workers={args.workers})...", flush=True)
    t0 = time.time()
    specs: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []

    def _run_one(j: tuple[str, Any, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
        tid, fn, arg = j
        try:
            sp = fn(out_root, arg)
            return tid, sp, None
        except Exception as exc:
            return tid, None, f"{type(exc).__name__}: {exc}"

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            tid, sp, err = fut.result()
            if sp is not None:
                specs.append(sp)
                print(
                    f"  [{done:3d}/{len(jobs)}] [OK] {tid:<26} mod={sp['modality']:<14} "
                    f"metric={sp['metric']:<14} n={sp['n_train']}/{sp['n_test']} pass={sp['pass_threshold']}",
                    flush=True,
                )
            else:
                failures.append((tid, err or "unknown"))
                print(f"  [{done:3d}/{len(jobs)}] [FAIL] {tid:<26} {err}", flush=True)

    specs.sort(key=lambda s: s["task_id"])
    manifest = {
        "total_ok": len(specs),
        "total_failed": len(failures),
        "failures": failures,
        "specs": specs,
    }
    (out_root / "open_pool_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nFinished in {time.time() - t0:.1f}s: {len(specs)} OK, {len(failures)} failed.", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
