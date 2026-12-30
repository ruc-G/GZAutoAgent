"""CuraFlow & O2Flow Phase 1.5 Pareto-Routability CuraFlow.

Supports two modes:
  1. `mode="coverage"` (Phase 1 FlowBank baseline):
       Maximizes pure Oracle accuracy coverage Cov(Omega) with correlation + cost tiebreaking,
       picking k* = min { k : Cov(Omega_k) >= tau * Cov(Omega_raw) }.
  2. `mode="pareto"` (Phase 1.5 O2Flow Innovation — Pareto-Aware & Routability-Aware Curation):
       - Primary objective: Multi-lambda Pareto Hypervolume J_Pareto(Omega):
           mean_{lam in Lambda} mean_q max_{w in Omega} (S[q, w] - lam * C_norm[q, w])
         Automatically retains BOTH high-accuracy specialists (lam=0) AND ultra-fast cheap
         workflows (lam=0.5, 1.0, 2.0) rather than discarding cheap fast-path flows!
       - Routability tiebreaker / refinement: evaluates fast 5-fold closed-form Ridge OOF routed
         Pareto utility using frozen query embeddings on the top candidate subsets, favoring
         portfolios whose members are genuinely separable by the online lightweight router.
       - Selects minimum k* satisfying BOTH Cov >= tau * Cov_raw AND J_Pareto >= tau_pareto * J_raw.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from o2flow.bank import ExperienceBank


@dataclass
class CuraFlowConfig:
    mode: str = "coverage"  # "coverage" (Phase 1) | "pareto" (Phase 1.5)
    tau: float = 0.96
    tau_pareto: float = 0.975
    min_k: int = 2
    max_k: int = 8
    fixed_k: int | None = None
    exact_comb_limit: int = 60000
    coverage_eps: float = 1e-6
    pareto_lambdas: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0, 2.0)
    routability_weight: float = 0.20
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    seed: int = 42


def _mean_pairwise_corr(S: np.ndarray, indices: tuple[int, ...]) -> float:
    if len(indices) <= 1:
        return 0.0
    sub = S[:, list(indices)]
    k = sub.shape[1]
    corrs: list[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            a, b = sub[:, i], sub[:, j]
            sa, sb = float(np.std(a)), float(np.std(b))
            if sa < 1e-12 or sb < 1e-12:
                corrs.append(1.0 if np.allclose(a, b) else 0.0)
            else:
                corrs.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(corrs)) if corrs else 0.0


def _compute_pareto_scores_for_combs(
    U_stack: np.ndarray,  # (L, N, M)
    all_combs: list[tuple[int, ...]],
) -> np.ndarray:
    """Vectorized multi-lambda Pareto utility J_Pareto(Omega) for a list of k-combinations."""
    n_c = len(all_combs)
    out = np.empty(n_c, dtype=np.float64)
    chunk = 2048
    for start in range(0, n_c, chunk):
        batch = all_combs[start : start + chunk]
        idx = np.array(batch, dtype=np.int64)  # (B, k)
        # U_stack[:, :, idx] -> (L, N, B, k) -> max over k -> mean over L, N
        vals = U_stack[:, :, idx].max(axis=3).mean(axis=(0, 1))
        out[start : start + len(batch)] = vals
    return out


def _fast_oof_routability(
    X_emb: np.ndarray,  # (N, D)
    S: np.ndarray,      # (N, M)
    C_norm: np.ndarray, # (N, M)
    indices: tuple[int, ...],
    lambdas: tuple[float, ...],
    n_folds: int = 5,
    ridge_alpha: float = 5.0,
    seed: int = 42,
) -> float:
    """Fast closed-form 5-fold Ridge OOF routed Pareto utility (~3 ms per subset)."""
    n_q = X_emb.shape[0]
    k = len(indices)
    if k <= 1:
        j = indices[0]
        return float(np.mean([(S[:, j] - lam * C_norm[:, j]).mean() for lam in lambdas]))

    sub_S = S[:, list(indices)]
    sub_C = C_norm[:, list(indices)]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_q)
    folds = np.array_split(perm, min(n_folds, n_q))

    # Predict S and C_norm out-of-fold using dual-form kernel Ridge (N x N matrix, ultra-fast!)
    pred_S = np.zeros_like(sub_S)
    pred_C = np.zeros_like(sub_C)
    K_full = X_emb @ X_emb.T  # (N, N)
    for fi in range(len(folds)):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(len(folds)) if j != fi])
        K_tr = K_full[np.ix_(tr, tr)] + ridge_alpha * np.eye(len(tr))
        K_va = K_full[np.ix_(va, tr)]
        # Solve dual weights once for both S and C targets simultaneously
        Y_tr = np.concatenate([sub_S[tr], sub_C[tr]], axis=1)  # (N_tr, 2k)
        alpha_w = np.linalg.solve(K_tr, Y_tr)
        Y_va = K_va @ alpha_w
        pred_S[va] = Y_va[:, :k]
        pred_C[va] = np.clip(Y_va[:, k:], 0.0, 5.0)

    routed_vals: list[float] = []
    for lam in lambdas:
        choice = np.argmax(pred_S - lam * pred_C, axis=1)
        u_true = sub_S[np.arange(n_q), choice] - lam * sub_C[np.arange(n_q), choice]
        routed_vals.append(float(u_true.mean()))
    return float(np.mean(routed_vals))


def _best_subset_coverage(
    S: np.ndarray,
    avg_costs: np.ndarray,
    k: int,
    exact_comb_limit: int,
    coverage_eps: float,
) -> tuple[tuple[int, ...], float, float, float]:
    n_q, n_w = S.shape
    k = min(k, n_w)
    if math.comb(n_w, k) <= exact_comb_limit:
        all_combs = list(itertools.combinations(range(n_w), k))
        cov_values = np.empty(len(all_combs), dtype=np.float64)
        for start in range(0, len(all_combs), 4096):
            batch = all_combs[start : start + 4096]
            idx_arr = np.array(batch, dtype=np.int64)
            cov_values[start : start + len(batch)] = S[:, idx_arr].max(axis=2).mean(axis=0)
        max_cov = float(cov_values.max())
        top_positions = np.nonzero(cov_values >= (max_cov - coverage_eps))[0]
        best_comb, best_cov, best_key = all_combs[int(top_positions[0])], -1.0, (1e9, 1e9)
        for pos in top_positions:
            comb = all_combs[int(pos)]
            cov = float(cov_values[int(pos)])
            key = (_mean_pairwise_corr(S, comb), float(avg_costs[list(comb)].mean()))
            if cov > best_cov + coverage_eps or (abs(cov - best_cov) <= coverage_eps and key < best_key):
                best_comb, best_cov, best_key = comb, cov, key
        return best_comb, best_cov, best_key[0], best_key[1]

    # Greedy fallback
    chosen: list[int] = []
    cur_best = np.zeros(n_q, dtype=np.float64)
    for _ in range(k):
        best_j, best_gain, best_tie = -1, -1.0, (1e9, 1e9)
        for j in range(n_w):
            if j in chosen:
                continue
            new_cov = float(np.maximum(cur_best, S[:, j]).mean())
            gain = new_cov - float(cur_best.mean())
            cand = tuple(chosen + [j])
            tie = (_mean_pairwise_corr(S, cand), float(avg_costs[list(cand)].mean()))
            if gain > best_gain + coverage_eps or (abs(gain - best_gain) <= coverage_eps and tie < best_tie):
                best_j, best_gain, best_tie = j, gain, tie
        chosen.append(best_j)
        cur_best = np.maximum(cur_best, S[:, best_j])
    comb = tuple(sorted(chosen))
    return comb, float(cur_best.mean()), _mean_pairwise_corr(S, comb), float(avg_costs[list(comb)].mean())


def _best_subset_pareto(
    S: np.ndarray,
    C_norm: np.ndarray,
    avg_costs: np.ndarray,
    k: int,
    cfg: CuraFlowConfig,
    X_emb: np.ndarray | None,
) -> tuple[tuple[int, ...], float, float, float, float, float]:
    """Return (best_comb, oracle_cov, pareto_au, oof_routability, mean_corr, mean_cost)."""
    n_q, n_w = S.shape
    k = min(k, n_w)
    U_stack = np.stack([S - lam * C_norm for lam in cfg.pareto_lambdas], axis=0)  # (L, N, M)

    if math.comb(n_w, k) <= cfg.exact_comb_limit:
        all_combs = list(itertools.combinations(range(n_w), k))
        pareto_vals = _compute_pareto_scores_for_combs(U_stack, all_combs)
        # Keep top 40 Pareto subsets for fast OOF routability + correlation refinement
        top_n = min(40, len(all_combs))
        top_idx = np.argpartition(-pareto_vals, top_n - 1)[:top_n]
        cand_combs = [all_combs[int(i)] for i in top_idx]
        cand_pvals = [float(pareto_vals[int(i)]) for i in top_idx]
    else:
        # Submodular greedy search maximizing multi-lambda Pareto utility
        chosen: list[int] = []
        cur_U = np.full((len(cfg.pareto_lambdas), n_q), -1e9, dtype=np.float64)
        for _ in range(k):
            best_j, best_val = -1, -1e9
            for j in range(n_w):
                if j in chosen:
                    continue
                v = float(np.maximum(cur_U, U_stack[:, :, j]).mean())
                if v > best_val:
                    best_val = v
                    best_j = j
            chosen.append(best_j)
            cur_U = np.maximum(cur_U, U_stack[:, :, best_j])
        base_comb = tuple(sorted(chosen))
        # Generate local 1-swap neighbors around greedy solution for routability refinement
        cand_set = {base_comb}
        for pos in range(k):
            for alt in range(n_w):
                if alt not in base_comb:
                    nc = tuple(sorted(list(base_comb[:pos]) + [alt] + list(base_comb[pos + 1 :])))
                    cand_set.add(nc)
        cand_combs = list(cand_set)
        cand_pvals = [float(U_stack[:, :, list(c)].max(axis=2).mean()) for c in cand_combs]

    best_tuple = None
    best_obj = -1e9
    for comb, pval in zip(cand_combs, cand_pvals):
        cov = float(S[:, list(comb)].max(axis=1).mean())
        corr = _mean_pairwise_corr(S, comb)
        mcost = float(avg_costs[list(comb)].mean())
        if X_emb is not None and cfg.routability_weight > 0:
            oof_r = _fast_oof_routability(X_emb, S, C_norm, comb, cfg.pareto_lambdas, seed=cfg.seed)
        else:
            oof_r = pval
        # Combined Pareto + Routability objective (small diversity tiebreaker on corr)
        obj = pval + cfg.routability_weight * oof_r - 0.005 * corr
        if obj > best_obj + 1e-9:
            best_obj = obj
            best_tuple = (comb, cov, pval, oof_r, corr, mcost)

    assert best_tuple is not None
    return best_tuple


def run_curaflow(
    bank: ExperienceBank,
    cfg: CuraFlowConfig,
    train_items: list[Any] | None = None,
) -> dict[str, Any]:
    """Compress the raw candidate pool in `bank` into a compact complementary portfolio."""
    score_df, cost_df = bank.pivot_matrices(split="train")
    if score_df.empty:
        raise RuntimeError("Cannot run CuraFlow: empty train eval matrix.")

    wf_ids = list(score_df.columns)
    S = score_df.to_numpy(dtype=np.float64)
    C = cost_df[wf_ids].to_numpy(dtype=np.float64)
    avg_costs = C.mean(axis=0)
    c_scale = float(max(np.percentile(C, 95), 1e-6))
    C_norm = np.clip(C / c_scale, 0.0, 5.0)

    raw_oracle = float(S.max(axis=1).mean())
    raw_pareto = float(np.mean([(S - lam * C_norm).max(axis=1).mean() for lam in cfg.pareto_lambdas]))

    # Optional query embeddings for fast OOF routability scoring in Pareto mode
    X_emb: np.ndarray | None = None
    if cfg.mode == "pareto" and cfg.routability_weight > 0 and train_items:
        from o2flow.online.features import FeatureExtractor

        item_by_id = {it.query_id: it for it in train_items}
        ordered = [item_by_id[q] for q in score_df.index if q in item_by_id]
        if len(ordered) == len(score_df.index):
            fe = FeatureExtractor(cfg.embedding_model)
            X_emb = fe.encode_texts([it.problem for it in ordered]).astype(np.float64)

    k_upper = min(cfg.max_k, len(wf_ids))
    curve: list[dict[str, Any]] = []
    for k in range(1, k_upper + 1):
        if cfg.mode == "pareto":
            comb, cov, pval, oof_r, corr, mcost = _best_subset_pareto(S, C_norm, avg_costs, k, cfg, X_emb)
            curve.append(
                {
                    "k": k,
                    "wf_ids": [wf_ids[i] for i in comb],
                    "oracle_cov": round(cov, 6),
                    "saturation_ratio": round(cov / max(raw_oracle, 1e-12), 6),
                    "pareto_au": round(pval, 6),
                    "pareto_saturation": round(pval / max(raw_pareto, 1e-12), 6),
                    "oof_routability": round(oof_r, 6),
                    "mean_pairwise_corr": round(corr, 6),
                    "mean_avg_cost_usd": round(mcost, 6),
                }
            )
        else:
            comb, cov, corr, mcost = _best_subset_coverage(S, avg_costs, k, cfg.exact_comb_limit, cfg.coverage_eps)
            pval = float(np.mean([(S[:, list(comb)] - lam * C_norm[:, list(comb)]).max(axis=1).mean() for lam in cfg.pareto_lambdas]))
            curve.append(
                {
                    "k": k,
                    "wf_ids": [wf_ids[i] for i in comb],
                    "oracle_cov": round(cov, 6),
                    "saturation_ratio": round(cov / max(raw_oracle, 1e-12), 6),
                    "pareto_au": round(pval, 6),
                    "pareto_saturation": round(pval / max(raw_pareto, 1e-12), 6),
                    "mean_pairwise_corr": round(corr, 6),
                    "mean_avg_cost_usd": round(mcost, 6),
                }
            )

    chosen_entry = curve[-1]
    if cfg.fixed_k is not None:
        idx = max(0, min(len(curve) - 1, int(cfg.fixed_k) - 1))
        chosen_entry = curve[idx]
    else:
        for entry in curve:
            if entry["k"] < cfg.min_k:
                continue
            acc_ok = entry["saturation_ratio"] >= cfg.tau
            pareto_ok = (entry["pareto_saturation"] >= cfg.tau_pareto) if cfg.mode == "pareto" else True
            if acc_ok and pareto_ok:
                chosen_entry = entry
                break

    active_ids = list(chosen_entry["wf_ids"])
    # Tiebreak best single by lowest cost when accuracy is identical
    single_scores = S.mean(axis=0)
    best_single_idx = max(range(len(wf_ids)), key=lambda j: (round(float(single_scores[j]), 6), -float(avg_costs[j])))
    best_single_wf = wf_ids[best_single_idx]

    bank.create_snapshot("pre_curaflow")

    active_set = set(active_ids)
    for wid in wf_ids:
        status = "active" if wid in active_set else "archived"
        meta = bank.load_workflow_meta(wid)
        metrics = dict(meta.get("metrics") or {})
        if wid in active_set:
            others = [w for w in active_ids if w != wid]
            other_cov = float(score_df[others].max(axis=1).mean()) if others else 0.0
            full_cov = float(score_df[active_ids].max(axis=1).mean())
            metrics["oracle_marginal_gain"] = round(full_cov - other_cov, 6)
        bank.update_workflow_meta(wid, {"status": status, "metrics": metrics})

    manifest = bank.load_manifest()
    manifest["active_workflows"] = active_ids
    manifest["best_single_workflow"] = best_single_wf
    manifest["curaflow"] = {
        "mode": cfg.mode,
        "tau": cfg.tau,
        "tau_pareto": cfg.tau_pareto,
        "raw_pool_size": len(wf_ids),
        "raw_pool_oracle_cov": round(raw_oracle, 6),
        "raw_pool_pareto_au": round(raw_pareto, 6),
        "best_single_wf": best_single_wf,
        "best_single_val_score": round(float(single_scores[best_single_idx]), 6),
        "selected_k": len(active_ids),
        "selected_workflows": active_ids,
        "selected_oracle_cov": chosen_entry["oracle_cov"],
        "selected_saturation": chosen_entry["saturation_ratio"],
        "selected_pareto_au": chosen_entry.get("pareto_au"),
        "selected_pareto_saturation": chosen_entry.get("pareto_saturation"),
        "selected_mean_corr": chosen_entry["mean_pairwise_corr"],
        "curve": curve,
    }
    bank.save_manifest(manifest)
    return manifest["curaflow"]
