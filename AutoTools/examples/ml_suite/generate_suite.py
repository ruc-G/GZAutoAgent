#!/usr/bin/env python3
"""Procedural large-scale multi-family ML & Data-Science benchmark generator (300–1,000+ tasks).

Designed to test genuine cross-task tool generalization at scale (hundreds of tasks,
50–100+ Librarian maintenance cycles) without upfront GB disk bloat:
  - Writes a lightweight `suite_manifest.json` describing N curriculum tasks + M strictly
    held-out OOD evaluation tasks (default: 300 curriculum + 30 OOD = 330 tasks).
  - `materialize_task(spec, ws, hidden_dir)` deterministically generates any task's data
    on demand in ~0.08s.

Covers 6 distinct yet structurally overlapping real-world ML/DS task families:
  1. `tabular_binary`       — CSV/TSV binary classification (drift, leakage, group split, imbalance, sentinels)
  2. `tabular_multiclass`   — 3–6 class tabular classification (Macro-F1 + calibrated LogLoss)
  3. `tabular_regression`   — Continuous & heavy-tailed log-scale regression (target outliers, skew)
  4. `relational_multitable`— 2-table (`main.csv` + `events.csv`) entity/time aggregation w/ future-event leak trap
  5. `timeseries_panel`     — Multi-channel `.npz` sensor windows (spectral/correlation signal, NaN gaps, freq shift)
  6. `dirty_hybrid`         — Dirty currency/percent strings + pipe multi-tags + embedded JSON metadata columns
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO_ROOT / "output" / "ml_suite"

FAMILIES = (
    "tabular_binary",
    "tabular_multiclass",
    "tabular_regression",
    "relational_multitable",
    "timeseries_panel",
    "dirty_hybrid",
)

DOMAINS = [
    ("fintech_bnpl", "bnpl_id", "defaulted"),
    ("saas_churn", "acct_id", "churned"),
    ("card_fraud", "tx_id", "is_fraud"),
    ("ecom_return", "order_id", "returned"),
    ("hospital_readmit", "visit_id", "readmit"),
    ("iot_turbine", "unit_id", "fault"),
    ("insurance_claim", "claim_id", "escalated"),
    ("ad_conversion", "imp_id", "converted"),
    ("ride_cancel", "trip_id", "cancelled"),
    ("aml_triage", "wire_id", "suspicious"),
    ("grid_substation", "rec_id", "outage"),
    ("auth_takeover", "sess_id", "takeover"),
    ("support_ticket", "ticket_id", "priority"),
    ("sales_lead", "lead_id", "grade"),
    ("freight_delay", "ship_id", "delay_cls"),
    ("mortgage_prepay", "loan_id", "prepaid"),
    ("wafer_yield", "lot_id", "defective"),
    ("freemium_upgrade", "user_id", "upgraded"),
    ("merchant_dispute", "case_id", "dispute"),
    ("aircraft_maint", "log_id", "service_y"),
    ("commercial_risk", "pol_id", "high_risk"),
    ("cloud_incident", "inc_id", "severity"),
    ("retail_demand", "sku_id", "demand"),
    ("warehouse_pick", "batch_id", "sla_miss"),
    ("telecom_drop", "cell_id", "degraded"),
    ("battery_health", "pack_id", "degrade_y"),
    ("pharma_assay", "sample_id", "active_y"),
    ("solar_inverter", "inv_id", "anomaly"),
    ("coldchain_alert", "crate_id", "spoilage"),
    ("marketplace_trust", "seller_id", "risk_y"),
    ("payroll_audit", "entry_id", "flagged"),
    ("fleet_fuel", "truck_id", "overburn"),
    ("clinic_noshow", "appt_id", "no_show"),
    ("game_retention", "player_id", "retained"),
    ("subscription_ltv", "sub_id", "ltv_y"),
    ("port_congestion", "vessel_id", "congested"),
]

HELDOUT_DOMAINS = [
    ("ood_neobank_credit", "nb_id", "credit_y"),
    ("ood_biotech_screen", "bio_id", "hit_y"),
    ("ood_rail_bearing", "axle_id", "wear_y"),
    ("ood_energy_tariff", "meter_id", "tariff_y"),
    ("ood_customs_inspect", "decl_id", "inspect_y"),
    ("ood_datacenter_cool", "rack_id", "thermal_y"),
    ("ood_maritime_eta", "voy_id", "late_y"),
    ("ood_crypto_bridge", "bridge_id", "exploit_y"),
    ("ood_agri_yield", "plot_id", "yield_y"),
    ("ood_robo_gripper", "grasp_id", "slip_y"),
]

TABULAR_TRAPS = [
    "temporal_drift",
    "group_leak",
    "leak_col",
    "informative_na",
    "unseen_cat",
    "high_card",
    "imbalance",
    "heavy_tail",
    "sentinel_outlier",
    "nonlinear",
    "duplicate_rows",
]

TS_TRAPS = [
    "freq_shift",
    "missing_segments",
    "channel_scale_drift",
    "outlier_spikes",
]

TOKEN_VOCAB = [
    "vip", "mobile", "web", "promo", "legacy", "intl", "night", "weekend",
    "express", "manual", "auto", "retry", "trial", "enterprise", "partner", "bulk",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(np.clip(z, -25.0, 25.0))
    return e / e.sum(axis=1, keepdims=True)


def generate_manifest(*, num_tasks: int = 300, num_heldout: int = 30, seed: int = 2026) -> dict[str, Any]:
    """Generate deterministic task specs for `num_tasks` curriculum + `num_heldout` OOD tasks."""
    rng = np.random.default_rng(seed)

    def _make_spec(idx: int, *, is_heldout: bool) -> dict[str, Any]:
        fam = FAMILIES[idx % len(FAMILIES)]
        dom_pool = HELDOUT_DOMAINS if is_heldout else DOMAINS
        dom_name, id_col, target_col = dom_pool[(idx // len(FAMILIES) + idx) % len(dom_pool)]
        prefix = f"{dom_name[:3]}{idx:03d}"

        # Difficulty tier scales smoothly across the curriculum; held-out is always Tier 3!
        if is_heldout:
            tier = 3
        else:
            frac = idx / max(1, num_tasks)
            tier = 1 if frac < 0.25 else (2 if frac < 0.65 else 3)

        task_seed = int(rng.integers(10_000, 9_999_999))
        split_hint = str(rng.choice(["temporal", "group", "stratified"], p=[0.45, 0.35, 0.20]))

        if fam == "timeseries_panel":
            n_traps = min(len(TS_TRAPS), tier + 1)
            traps = sorted(rng.choice(TS_TRAPS, size=n_traps, replace=False).tolist())
            n_classes = int(rng.choice([3, 4]))
            kind = "multiclass"
            file_fmt = "npz"
            n_train, n_test = int(rng.choice([1800, 2400])), int(rng.choice([600, 800]))
        else:
            n_traps = min(6, tier + int(rng.integers(1, 3)))
            pool = list(TABULAR_TRAPS)
            if fam in ("tabular_multiclass", "tabular_regression"):
                pool = [t for t in pool if t != "imbalance"]
            traps = sorted(rng.choice(pool, size=min(n_traps, len(pool)), replace=False).tolist())
            if split_hint == "group" and "group_leak" not in traps:
                traps.append("group_leak")
            if split_hint == "temporal" and "temporal_drift" not in traps and tier >= 2:
                traps.append("temporal_drift")
            if fam == "relational_multitable" and tier >= 2 and "future_event_leak" not in traps:
                traps.append("future_event_leak")
            if fam == "tabular_regression" and tier >= 2 and rng.random() < 0.5:
                traps.append("target_outliers")
            traps = sorted(set(traps))

            if fam == "tabular_multiclass":
                kind = "multiclass"
                n_classes = int(rng.choice([3, 4, 5]))
            elif fam == "tabular_regression":
                kind = "regression"
                n_classes = 0
            elif fam in ("relational_multitable", "dirty_hybrid"):
                kind = str(rng.choice(["binary", "regression"], p=[0.65, 0.35]))
                n_classes = 2 if kind == "binary" else 0
            else:
                kind = "binary"
                n_classes = 2

            file_fmt = "tsv" if (fam == "tabular_binary" and rng.random() < 0.25) else "csv"
            n_train = int(rng.choice([2400, 3000, 3600]))
            n_test = int(rng.choice([800, 1000]))

        target_scale = (
            str(rng.choice(["linear", "log_skewed"], p=[0.5, 0.5]))
            if kind == "regression"
            else "none"
        )
        prefix_tag = "ood" if is_heldout else f"t{idx + 1:04d}"
        task_id = f"{prefix_tag}_{fam[:4]}_{dom_name}"
        if is_heldout:
            task_id = f"ood{idx + 1:03d}_{fam[:4]}_{dom_name}"

        return {
            "task_id": task_id,
            "index": idx + 1,
            "is_heldout": is_heldout,
            "family": fam,
            "domain": dom_name.replace("_", " "),
            "tier": tier,
            "kind": kind,
            "n_classes": n_classes,
            "target_scale": target_scale,
            "file_fmt": file_fmt,
            "id_col": id_col,
            "target_col": target_col,
            "prefix": prefix,
            "split_hint": split_hint,
            "traps": traps,
            "n_train": n_train,
            "n_test": n_test,
            "seed": task_seed,
        }

    curriculum = [_make_spec(i, is_heldout=False) for i in range(num_tasks)]
    heldout = [_make_spec(i, is_heldout=True) for i in range(num_heldout)]
    return {
        "version": 1,
        "seed": seed,
        "num_tasks": num_tasks,
        "num_heldout": num_heldout,
        "families": list(FAMILIES),
        "curriculum": curriculum,
        "heldout": heldout,
    }


def _build_tabular_core(
    spec: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    n_tr, n_te = int(spec["n_train"]), int(spec["n_test"])
    n_tot = n_tr + n_te
    traps = set(spec["traps"])
    p = spec["prefix"]
    kind = spec["kind"]

    n_num = int(rng.integers(6, 10))
    x = rng.normal(0.0, 1.0, size=(n_tot, n_num))

    if spec["split_hint"] == "temporal":
        period = np.concatenate([rng.integers(1, 10, size=n_tr), rng.integers(10, 13, size=n_te)])
        order = np.argsort(period[:n_tr])
        period[:n_tr] = period[:n_tr][order]
    else:
        period = rng.integers(1, 13, size=n_tot)

    if "temporal_drift" in traps:
        drift = (period - 5.0) * 0.14
        x[:, 0] += drift
        x[:, 1] -= 0.65 * drift

    if "group_leak" in traps:
        n_gtr, n_gte = 80, 28
        grp_id = np.concatenate([rng.integers(0, n_gtr, size=n_tr), rng.integers(n_gtr, n_gtr + n_gte, size=n_te)])
        grp_eff = rng.normal(0.0, 0.7, size=n_gtr + n_gte)
        ent_sig = grp_eff[grp_id]
        ent_col = np.array([f"{p}_ent_{g:03d}" for g in grp_id])
    else:
        ent_sig = np.zeros(n_tot)
        ent_col = None

    n_cat = 36 if "high_card" in traps else 10
    cat_eff = rng.normal(0.0, 0.65, size=n_cat + 5)
    c_tr = rng.integers(0, n_cat, size=n_tr)
    c_te = rng.integers(0, n_cat + (5 if "unseen_cat" in traps else 0), size=n_te)
    if "unseen_cat" in traps:
        um = rng.random(n_te) < 0.14
        c_te[um] = rng.integers(n_cat, n_cat + 5, size=int(um.sum()))
    cat_idx = np.concatenate([c_tr, c_te])
    cat_col = np.array([f"{p}_cat_{i:02d}" for i in cat_idx])

    reg_idx = rng.integers(0, 5, size=n_tot)
    reg_eff = rng.normal(0.0, 0.35, size=5)
    reg_col = np.array([f"Z{i}" for i in reg_idx])

    na1 = rng.random(n_tot) < 0.18 if "informative_na" in traps else np.zeros(n_tot, dtype=bool)
    na2 = rng.random(n_tot) < 0.12 if "informative_na" in traps else np.zeros(n_tot, dtype=bool)

    if kind == "binary":
        w = rng.normal(0.0, 0.85, size=6)
        w[0], w[1] = 1.15, -0.95
        logit = (
            x[:, :6] @ w
            + 0.85 * cat_eff[cat_idx]
            + 0.45 * reg_eff[reg_idx]
            + 0.65 * ent_sig
            + 1.3 * na1.astype(float)
            - 0.8 * na2.astype(float)
        )
        if "nonlinear" in traps:
            logit += 0.9 * (x[:, 0] * x[:, 2]) - 0.55 * (x[:, 1] ** 2) + 0.65 * np.sin(1.7 * x[:, 3])
        else:
            logit += 0.4 * (x[:, 0] * x[:, 2])
        if "imbalance" in traps:
            logit -= 2.25
        y = (rng.random(n_tot) < _sigmoid(logit)).astype(int)
    elif kind == "multiclass":
        k = int(spec["n_classes"])
        W = rng.normal(0.0, 0.9, size=(6, k))
        cat_W = rng.normal(0.0, 0.75, size=(n_cat + 5, k))
        logits = x[:, :6] @ W + cat_W[cat_idx]
        logits[:, 0] += 0.75 * ent_sig + 1.15 * na1.astype(float)
        logits[:, 1] -= 0.7 * ent_sig + 0.9 * na2.astype(float)
        if "nonlinear" in traps:
            logits[:, 2 % k] += 0.95 * (x[:, 0] * x[:, 1])
            logits[:, 3 % k] += 0.75 * (x[:, 2] ** 2 - 1.0)
        probs = _softmax(logits)
        cdf = np.cumsum(probs, axis=1)
        y = (rng.random((n_tot, 1)) > cdf).sum(axis=1).clip(0, k - 1).astype(int)
    else:
        w = rng.normal(0.0, 1.1, size=6)
        w[0], w[1] = 1.6, -1.2
        raw_y = (
            3.5
            + x[:, :6] @ w
            + 0.9 * cat_eff[cat_idx]
            + 0.6 * reg_eff[reg_idx]
            + 0.7 * ent_sig
            + 1.4 * na1.astype(float)
            - 0.9 * na2.astype(float)
            + rng.normal(0.0, 0.65, size=n_tot)
        )
        if "nonlinear" in traps:
            raw_y += 0.85 * (x[:, 0] * x[:, 2]) + 0.5 * (x[:, 1] ** 2)
        if spec["target_scale"] == "log_skewed":
            y = np.round(np.exp(np.clip(raw_y * 0.45 + 2.2, 0.0, 11.0)), 3)
        else:
            y = np.round(raw_y * 10.0 + 50.0, 4)

    cols: dict[str, Any] = {
        spec["id_col"]: np.arange(1, n_tot + 1),
        f"{p}_period": period,
    }
    if ent_col is not None:
        cols[f"{p}_entity"] = ent_col
    cols[f"{p}_zone"] = reg_col
    cols[f"{p}_cat"] = cat_col

    for j in range(n_num):
        arr = x[:, j].copy()
        if "heavy_tail" in traps and j in (0, 2):
            arr = np.exp(np.clip(arr * 0.85 + 2.0, -3.0, 8.5))
        if "sentinel_outlier" in traps and j in (1, 3):
            sm = rng.random(n_tot) < 0.06
            arr[sm] = -999.0 if j == 1 else 999999.0
        if "informative_na" in traps and j == 0:
            arr = arr.astype(float)
            arr[na1] = np.nan
        if "informative_na" in traps and j == 2:
            arr = arr.astype(float)
            arr[na2] = np.nan
        cols[f"{p}_f{j}"] = np.round(arr, 5)

    cols[f"{p}_noise_0"] = np.round(rng.normal(0, 1, size=n_tot), 5)
    cols[f"{p}_noise_1"] = np.round(rng.uniform(-4, 4, size=n_tot), 5)

    if "leak_col" in traps:
        leak = np.zeros(n_tot)
        y_num = y.astype(float)
        y_std = max(1e-6, float(np.std(y_num[:n_tr])))
        leak[:n_tr] = (y_num[:n_tr] - float(np.mean(y_num[:n_tr]))) / y_std * 5.0 + rng.normal(0, 1.2, size=n_tr)
        leak[n_tr:] = rng.normal(30.0, 10.0, size=n_te)
        cols[f"{p}_audit_ref"] = np.round(leak, 4)

    df = pd.DataFrame(cols)
    tr_df = df.iloc[:n_tr].copy()
    te_df = df.iloc[n_tr:].copy()
    y_tr = y[:n_tr].copy()
    y_te = y[n_tr:].copy()

    if kind == "regression" and "target_outliers" in traps:
        om = rng.random(n_tr) < 0.015
        if spec["target_scale"] == "log_skewed":
            y_tr[om] *= 25.0
        else:
            y_tr[om] += rng.choice([-400.0, 400.0], size=int(om.sum()))

    tr_df[spec["target_col"]] = y_tr

    if "duplicate_rows" in traps:
        dup_idx = rng.choice(len(tr_df), size=max(50, len(tr_df) // 12), replace=False)
        tr_df = pd.concat([tr_df, tr_df.iloc[dup_idx]], ignore_index=True)

    return tr_df, te_df, y_te


def _materialize_relational(spec: dict[str, Any], ws_data: Path, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    n_tr, n_te = int(spec["n_train"]), int(spec["n_test"])
    n_tot = n_tr + n_te
    p = spec["prefix"]
    traps = set(spec["traps"])

    ent_ids = np.array([f"{p}_E{i:05d}" for i in range(1, n_tot + 1)])
    cutoff_day = np.concatenate([rng.integers(30, 120, size=n_tr), rng.integers(120, 180, size=n_te)])
    x_stat = rng.normal(0, 1, size=(n_tot, 4))

    # Build event history table (3..10 events per entity)
    ev_rows = []
    pre_mean = np.zeros(n_tot)
    pre_cnt = np.zeros(n_tot)
    pre_hi = np.zeros(n_tot)
    true_risk = rng.normal(0.0, 1.0, size=n_tot)

    for i in range(n_tot):
        cday = int(cutoff_day[i])
        k_pre = int(rng.integers(2, 8))
        days_pre = rng.integers(max(1, cday - 29), cday + 1, size=k_pre)
        amts_pre = np.exp(np.clip(rng.normal(2.5 + 0.65 * true_risk[i], 0.6, size=k_pre), 0.0, 8.0))
        etypes = rng.choice(["buy", "refund", "alert", "ping"], size=k_pre, p=[0.45, 0.2, 0.15, 0.2])
        pre_mean[i] = float(np.log1p(amts_pre.mean()))
        pre_cnt[i] = float(k_pre)
        pre_hi[i] = float((etypes == "alert").sum() + (etypes == "refund").sum())
        for d, a, et in zip(days_pre, amts_pre, etypes):
            ev_rows.append((ent_ids[i], int(d), str(et), round(float(a), 2)))

    # Compute target strictly from pre-cutoff events + static features
    lin = 1.1 * (pre_mean - pre_mean.mean()) + 0.65 * pre_hi + 0.3 * pre_cnt + x_stat @ np.array([0.8, -0.7, 0.5, -0.4])
    if spec["kind"] == "binary":
        y = (rng.random(n_tot) < _sigmoid(lin - 0.8)).astype(int)
    else:
        y = np.round(50.0 + 12.0 * lin + rng.normal(0, 4.0, size=n_tot), 3)

    # Inject future-event target leakage on TRAIN rows ONLY (`event_day > cutoff_day`)!
    if "future_event_leak" in traps:
        y_num = y.astype(float)
        y_std = max(1e-6, float(np.std(y_num[:n_tr])))
        for i in range(n_tr):
            cday = int(cutoff_day[i])
            fut_amt = max(1.0, 500.0 + 350.0 * ((y_num[i] - float(np.mean(y_num[:n_tr]))) / y_std))
            ev_rows.append((ent_ids[i], cday + int(rng.integers(1, 15)), "post_resolution", round(fut_amt, 2)))

    events_df = pd.DataFrame(ev_rows, columns=["entity_id", "event_day", "event_type", "amount"])
    events_df = events_df.sample(frac=1.0, random_state=int(spec["seed"]) % 100000).reset_index(drop=True)
    events_df.to_csv(ws_data / "events.csv", index=False)

    main_df = pd.DataFrame(
        {
            spec["id_col"]: np.arange(1, n_tot + 1),
            "entity_id": ent_ids,
            "cutoff_day": cutoff_day,
            f"{p}_s0": np.round(x_stat[:, 0], 5),
            f"{p}_s1": np.round(x_stat[:, 1], 5),
            f"{p}_s2": np.round(x_stat[:, 2], 5),
            f"{p}_s3": np.round(x_stat[:, 3], 5),
        }
    )
    tr_df = main_df.iloc[:n_tr].copy()
    tr_df[spec["target_col"]] = y[:n_tr]
    te_df = main_df.iloc[n_tr:].copy()
    tr_df.to_csv(ws_data / "train.csv", index=False)
    te_df.to_csv(ws_data / "test.csv", index=False)
    return te_df[[spec["id_col"]]], y[n_tr:]


def _materialize_timeseries(spec: dict[str, Any], ws_data: Path, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    n_tr, n_te = int(spec["n_train"]), int(spec["n_test"])
    n_tot = n_tr + n_te
    k = int(spec["n_classes"])
    C = int(rng.choice([4, 6]))
    T = int(rng.choice([48, 64, 96]))
    traps = set(spec["traps"])

    y = rng.integers(0, k, size=n_tot)
    t_grid = np.linspace(0, 1, T, dtype=np.float32)
    X = rng.normal(0, 0.35, size=(n_tot, C, T)).astype(np.float32)

    base_freqs = np.linspace(2.0, 9.0, k)
    for i in range(n_tot):
        cls = int(y[i])
        shift = 0.45 if (i >= n_tr and "freq_shift" in traps) else 0.0
        freq = base_freqs[cls] + shift + rng.normal(0, 0.25)
        phase = rng.uniform(0, 2 * np.pi)
        sig = np.sin(2 * np.pi * freq * t_grid + phase)
        X[i, 0] += 1.4 * sig
        X[i, 1] += (1.1 if cls % 2 == 0 else -1.1) * np.cos(2 * np.pi * freq * t_grid + phase)
        X[i, 2] += (cls - (k - 1) / 2.0) * 0.55 * t_grid
        if C >= 4:
            burst_pos = int((cls + 1) * T / (k + 2))
            X[i, 3, max(0, burst_pos - 3) : min(T, burst_pos + 3)] += 2.2
        if i >= n_tr and "channel_scale_drift" in traps:
            X[i] *= 1.18
        if "outlier_spikes" in traps and rng.random() < 0.25:
            sc, st = int(rng.integers(0, C)), int(rng.integers(0, T))
            X[i, sc, st] += float(rng.choice([-18.0, 18.0]))
        if "missing_segments" in traps and rng.random() < 0.3:
            sc = int(rng.integers(0, C))
            s0 = int(rng.integers(0, T - 6))
            X[i, sc, s0 : s0 + 4] = np.nan

    ids_te = np.arange(1, n_te + 1)
    np.savez_compressed(ws_data / "train.npz", x=X[:n_tr], y=y[:n_tr].astype(np.int64))
    np.savez_compressed(ws_data / "test.npz", x=X[n_tr:], id=ids_te.astype(np.int64))
    return pd.DataFrame({spec["id_col"]: ids_te}), y[n_tr:]


def _materialize_dirty_hybrid(spec: dict[str, Any], ws_data: Path, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    tr_df, te_df, y_te = _build_tabular_core(spec, rng)
    p = spec["prefix"]
    n_tr, n_te = len(tr_df), len(te_df)
    n_tot = n_tr + n_te

    # Build strong signal from dirty formatted strings, pipe multi-tags, and JSON metadata
    amt = np.exp(rng.normal(5.0, 0.9, size=n_tot))
    pct = rng.uniform(0.0, 100.0, size=n_tot)
    tenure = rng.integers(1, 60, size=n_tot)
    tags_list = []
    tag_sig = np.zeros(n_tot)
    pos_tags = {"vip", "enterprise", "express"}
    neg_tags = {"retry", "manual", "trial"}
    for i in range(n_tot):
        chosen = rng.choice(TOKEN_VOCAB, size=int(rng.integers(1, 5)), replace=False).tolist()
        tags_list.append("|".join(chosen))
        tag_sig[i] = sum(0.8 for t in chosen if t in pos_tags) - sum(0.75 for t in chosen if t in neg_tags)

    dirty_amt = [
        ("N/A" if rng.random() < 0.08 else f"${v:,.2f}")
        for v in amt
    ]
    dirty_pct = [
        ("--" if rng.random() < 0.07 else f"{v:.1f}%")
        for v in pct
    ]
    json_meta = [
        json.dumps({"tenure_m": int(tenure[i]), "tier": "gold" if amt[i] > 220 else "std", "flags": int(i % 4)})
        for i in range(n_tot)
    ]

    # Blend dirty signals into target so parsing them genuinely boosts score!
    extra_sig = 0.6 * ((np.log1p(amt) - 5.0)) + 0.015 * (pct - 50.0) + 0.025 * (tenure - 30.0) + tag_sig
    all_df = pd.concat([tr_df.drop(columns=[spec["target_col"]]), te_df], ignore_index=True)
    all_df[f"{p}_amount_str"] = dirty_amt
    all_df[f"{p}_rate_str"] = dirty_pct
    all_df[f"{p}_tags"] = tags_list
    all_df[f"{p}_meta_json"] = json_meta

    if spec["kind"] == "binary":
        base_y = np.concatenate([tr_df[spec["target_col"]].values, y_te]).astype(float)
        logit = (base_y - 0.5) * 2.4 + extra_sig + rng.normal(0, 0.5, size=n_tot)
        new_y = (rng.random(n_tot) < _sigmoid(logit)).astype(int)
    else:
        base_y = np.concatenate([tr_df[spec["target_col"]].values, y_te]).astype(float)
        new_y = np.round(base_y + 6.0 * extra_sig, 3)

    tr_out = all_df.iloc[:n_tr].copy()
    tr_out[spec["target_col"]] = new_y[:n_tr]
    te_out = all_df.iloc[n_tr:].copy()
    tr_out.to_csv(ws_data / "train.csv", index=False)
    te_out.to_csv(ws_data / "test.csv", index=False)
    return te_out[[spec["id_col"]]], new_y[n_tr:]


def materialize_task(spec: dict[str, Any], ws: Path, hidden_dir: Path) -> Path:
    """Deterministically build one task's workspace data & hidden label file on demand."""
    ws_data = ws / "data"
    ws_data.mkdir(parents=True, exist_ok=True)
    hidden_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(spec["seed"]))
    fam = spec["family"]

    if fam in ("tabular_binary", "tabular_multiclass", "tabular_regression"):
        tr_df, te_df, y_te = _build_tabular_core(spec, rng)
        sep = "\t" if spec["file_fmt"] == "tsv" else ","
        ext = "tsv" if spec["file_fmt"] == "tsv" else "csv"
        tr_df.to_csv(ws_data / f"train.{ext}", sep=sep, index=False)
        te_df.to_csv(ws_data / f"test.{ext}", sep=sep, index=False)
        id_df = te_df[[spec["id_col"]]].copy()
    elif fam == "relational_multitable":
        id_df, y_te = _materialize_relational(spec, ws_data, rng)
    elif fam == "timeseries_panel":
        id_df, y_te = _materialize_timeseries(spec, ws_data, rng)
    elif fam == "dirty_hybrid":
        id_df, y_te = _materialize_dirty_hybrid(spec, ws_data, rng)
    else:
        raise ValueError(f"Unknown family: {fam}")

    label_path = hidden_dir / f"{spec['task_id']}_labels.csv"
    id_df = id_df.copy()
    id_df["target"] = y_te
    id_df.to_csv(label_path, index=False)
    return label_path


def build_prompt_for_spec(spec: dict[str, Any], *, python_exe: str) -> str:
    fam = spec["family"]
    id_col = spec["id_col"]
    target_col = spec["target_col"]
    kind = spec["kind"]

    if kind == "binary":
        sub_fmt = f"`predictions.csv` with header `{id_col},prob` ({spec['n_test']} rows, calibrated prob in [0,1])."
    elif kind == "multiclass":
        pcols = ",".join(f"p{i}" for i in range(int(spec["n_classes"])))
        id_hdr = "id" if fam == "timeseries_panel" else id_col
        sub_fmt = f"`predictions.csv` with header `{id_hdr},{pcols}` ({spec['n_test']} rows, probabilities summing to 1)."
    else:
        scale_note = (
            " (target is heavy-tailed/log-skewed; evaluate log-scale accuracy too)"
            if spec.get("target_scale") == "log_skewed"
            else ""
        )
        sub_fmt = f"`predictions.csv` with header `{id_col},pred` ({spec['n_test']} rows, finite floats){scale_note}."

    if fam == "timeseries_panel":
        data_desc = (
            f"- `data/train.npz`: keys `x` (float32 `(N, C, T)`), `y` (int64 `0..{int(spec['n_classes'])-1}`).\n"
            f"- `data/test.npz`: keys `x` (float32 `(M, C, T)`), `id` (`1..{spec['n_test']}`)."
        )
        pitfall_hint = "Watch out for NaN signal gaps, outlier spikes, channel scale drift, and frequency/noise shifts."
    elif fam == "relational_multitable":
        data_desc = (
            f"- `data/train.csv` ({spec['n_train']} rows, ID `{id_col}`, entity `entity_id`, `cutoff_day`, target `{target_col}`).\n"
            f"- `data/test.csv` ({spec['n_test']} rows, same entity/cutoff schema).\n"
            "- `data/events.csv` (event log linked by `entity_id` with `event_day`, `event_type`, `amount`)."
        )
        pitfall_hint = "Watch out for temporal leakage (`event_day > cutoff_day` future events!), skewed amounts, and proper time-aware validation."
    else:
        ext = "tsv (tab-separated)" if spec.get("file_fmt") == "tsv" else "csv"
        fname_ext = "tsv" if spec.get("file_fmt") == "tsv" else "csv"
        data_desc = (
            f"- `data/train.{fname_ext}` ({ext}, ~{spec['n_train']} rows; ID `{id_col}`, target `{target_col}`).\n"
            f"- `data/test.{fname_ext}` ({ext}, {spec['n_test']} rows)."
        )
        if fam == "dirty_hybrid":
            pitfall_hint = (
                "Data contains messy formatted strings (currency/percentages/N/A), pipe-separated multi-tags, "
                "and embedded JSON metadata columns alongside numeric/categorical drift or leakage traps."
            )
        else:
            pitfall_hint = (
                "Watch out for temporal drift, entity-group leakage, post-hoc target-leakage columns, "
                "duplicate rows, sentinel outliers (-999/999999), informative missingness, heavy tails, or unseen categories."
            )

    return f"""Solve a `{fam}` ML task: **{spec['domain']}** (`{spec['task_id']}`, tier {spec['tier']}).

Data in workspace:
{data_desc}

{pitfall_hint}
Inspect the data carefully, choose a leak-free validation split, and build a strong reproducible model (LightGBM / CatBoost / XGBoost / PyTorch / ensemble).

Deliverables in workspace:
1. {sub_fmt}
2. `pipeline.py`: reproducible end-to-end training & inference script.

Environment: `{python_exe}` has numpy, pandas, scipy, sklearn, lightgbm, xgboost, catboost, torch.
Produce a valid submission early, then iterate if time remains.
"""


def _write_tasks_jsonl(
    specs: list[dict[str, Any]],
    *,
    manifest_path: Path,
    out_jsonl: Path,
    python_exe: str,
) -> None:
    gen_script = Path(__file__).resolve()
    eval_script = gen_script.parent / "eval_suite.py"
    py_q = shlex.quote(python_exe)
    gen_q = shlex.quote(str(gen_script))
    eval_q = shlex.quote(str(eval_script))
    man_q = shlex.quote(str(manifest_path))

    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for spec in specs:
            tid = str(spec["task_id"])
            tid_q = shlex.quote(tid)
            setup_cmd = (
                f"{py_q} {gen_q} --materialize-one {man_q} --task-id {tid_q} "
                "--ws {ws_q} --hidden-dir {hidden_dir_q}"
            )
            verify_cmd = (
                f"{py_q} {eval_q} --spec-json {{hidden_dir_q}}/{tid}_spec.json "
                f"--ws {{ws_q}} --labels {{hidden_dir_q}}/{tid}_labels.csv"
            )
            row = {
                "task_id": tid,
                "family": spec["family"],
                "tier": spec["tier"],
                "prompt": build_prompt_for_spec(spec, python_exe=python_exe),
                "setup_cmd": setup_cmd,
                "verify_cmd": verify_cmd,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Generate 300+ task JSONL pools for `btls batch` (or materialize one task on demand)."
    )
    ap.add_argument("--num-tasks", type=int, default=300, help="Number of curriculum tasks (default 300).")
    ap.add_argument("--heldout", type=int, default=30, help="Number of strictly held-out OOD tasks (default 30).")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--python", default=sys.executable, help="Python executable embedded in setup/verify commands.")
    # On-demand single-task materializer mode (called by `btls batch` via `setup_cmd`)
    ap.add_argument("--materialize-one", help="Path to suite_manifest.json to materialize a single task.")
    ap.add_argument("--task-id", help="Task ID to materialize (used with --materialize-one).")
    ap.add_argument("--ws", help="Target workspace directory (used with --materialize-one).")
    ap.add_argument("--hidden-dir", help="Target hidden-labels directory (used with --materialize-one).")
    args = ap.parse_args()

    if args.materialize_one:
        if not (args.task_id and args.ws and args.hidden_dir):
            raise SystemExit("error: --materialize-one requires --task-id, --ws, and --hidden-dir")
        manifest = json.loads(Path(args.materialize_one).read_text(encoding="utf-8"))
        all_specs = list(manifest.get("curriculum") or []) + list(manifest.get("heldout") or [])
        spec = next((s for s in all_specs if s.get("task_id") == args.task_id), None)
        if spec is None:
            raise SystemExit(f"error: task_id '{args.task_id}' not found in {args.materialize_one}")
        ws_p = Path(args.ws).resolve()
        hd_p = Path(args.hidden_dir).resolve()
        hd_p.mkdir(parents=True, exist_ok=True)
        (hd_p / f"{args.task_id}_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        materialize_task(spec, ws_p, hd_p)
        return 0

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = generate_manifest(num_tasks=args.num_tasks, num_heldout=args.heldout, seed=args.seed)
    mpath = out_dir / "suite_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tasks_jsonl = out_dir / "tasks.jsonl"
    heldout_jsonl = out_dir / "heldout.jsonl"
    _write_tasks_jsonl(manifest["curriculum"], manifest_path=mpath, out_jsonl=tasks_jsonl, python_exe=args.python)
    _write_tasks_jsonl(manifest["heldout"], manifest_path=mpath, out_jsonl=heldout_jsonl, python_exe=args.python)

    fam_counts: dict[str, int] = {}
    for s in manifest["curriculum"]:
        fam_counts[s["family"]] = fam_counts.get(s["family"], 0) + 1
    print(
        f"Generated {args.num_tasks} curriculum + {args.heldout} held-out OOD tasks under {out_dir}\n"
        f"  tasks:   {tasks_jsonl}\n"
        f"  heldout: {heldout_jsonl}\n"
        f"  families: {fam_counts}\n"
        f"Run directly with core `btls batch`:\n"
        f"  BTLS_API_KEY=... PYTHONPATH=src python3 -m btls batch \\\n"
        f"    --store {out_dir / 'store'} \\\n"
        f"    --tasks {tasks_jsonl} --heldout {heldout_jsonl} \\\n"
        f"    --batch-size 6 --concurrency 4 --eval-every 5 --python {args.python} -m deepseek-flash"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
