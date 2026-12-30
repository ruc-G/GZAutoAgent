"""Online-O Lightweight Routers (5-Fold Dual-Tower Interaction MLP & Bipartite GNN).

Implements:
  1. Primary O2Flow Phase 1 Router: Frozen Pretrained Embedding + 5-Fold Dual-Tower Interaction MLP
     - Predicts (expected_score s_hat in [0,1], normalized_cost c_hat >= 0)
     - Joint loss: BCE(score) + beta_cost * MSE(norm_cost) + beta_rank * BPR_pairwise_ranking
     - 5-fold ensemble provides calibrated mean & std uncertainty (ready for Phase 2 SWIFT gate)
  2. FlowBank Reference Router: 5-Fold Heterogeneous Query-Workflow Bipartite GNN + MLP (pure PyTorch)
     - 2-layer normalized bipartite message passing across training Query <-> Workflow graph
     - Inductive kNN cosine projection for unseen test queries
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from o2flow.bank import ExperienceBank
from o2flow.benchmarks import MathItem
from o2flow.online.features import (
    FeatureExtractor,
    build_workflow_text,
    extract_query_scalars,
    extract_workflow_scalars,
)


@dataclass
class RouterConfig:
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    hidden_dim: int = 128
    dropout: float = 0.25
    n_folds: int = 5
    epochs: int = 160
    lr: float = 2e-3
    weight_decay: float = 1e-3
    beta_cost: float = 0.25
    beta_rank: float = 0.50
    gnn_knn: int = 12
    lambda_grid: list[float] = field(default_factory=lambda: [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0])
    seed: int = 42


class DualTowerInteractionMLP(nn.Module):
    """Lightweight Dual-Tower Interaction MLP (<1M params) for inductive query-workflow routing."""

    def __init__(self, q_dim: int, w_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.q_tower = nn.Sequential(
            nn.Linear(q_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.w_tower = nn.Sequential(
            nn.Linear(w_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),  # [score_logit, norm_cost]
        )

    def forward(self, q_feat: torch.Tensor, w_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q_feat: (N, q_dim), w_feat: (K, w_dim) -> score_logits (N, K), pred_cost (N, K)."""
        hq = self.q_tower(q_feat)  # (N, H)
        hw = self.w_tower(w_feat)  # (K, H)
        n, h = hq.shape
        k = hw.shape[0]
        hq_exp = hq.unsqueeze(1).expand(n, k, h)
        hw_exp = hw.unsqueeze(0).expand(n, k, h)
        inter = torch.cat([hq_exp, hw_exp, hq_exp * hw_exp, torch.abs(hq_exp - hw_exp)], dim=-1)
        out = self.head(inter)  # (N, K, 2)
        score_logits = out[..., 0]
        pred_cost = F.softplus(out[..., 1])
        return score_logits, pred_cost


class BipartiteGNNRouter(nn.Module):
    """Pure-PyTorch 2-layer Heterogeneous Query-Workflow Bipartite GNN + MLP decoder (FlowBank style)."""

    def __init__(self, q_dim: int, w_dim: int, hidden_dim: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.q_in = nn.Sequential(nn.Linear(q_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.w_in = nn.Sequential(nn.Linear(w_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        # Layer 1 bidirectional projections
        self.q2w_1 = nn.Linear(hidden_dim, hidden_dim)
        self.w2q_1 = nn.Linear(hidden_dim, hidden_dim)
        self.norm_w1 = nn.LayerNorm(hidden_dim)
        self.norm_q1 = nn.LayerNorm(hidden_dim)
        # Layer 2 bidirectional projections
        self.q2w_2 = nn.Linear(hidden_dim, hidden_dim)
        self.w2q_2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm_w2 = nn.LayerNorm(hidden_dim)
        self.norm_q2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def propagate_train_graph(
        self,
        q_tr: torch.Tensor,
        w_feat: torch.Tensor,
        adj_qw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run 2-layer bipartite message passing on training queries and workflows."""
        hq = self.q_in(q_tr)  # (N_tr, H)
        hw = self.w_in(w_feat)  # (K, H)

        # Normalized positive-affinity adjacency (add small epsilon for stability)
        a_pos = adj_qw.clamp(min=0.05)  # (N_tr, K)
        a_q2w = a_pos.t() / (a_pos.t().sum(dim=1, keepdim=True) + 1e-6)  # (K, N_tr)
        a_w2q = a_pos / (a_pos.sum(dim=1, keepdim=True) + 1e-6)  # (N_tr, K)

        # Layer 1
        hw1 = self.norm_w1(hw + self.drop(F.gelu(self.q2w_1(a_q2w @ hq))))
        hq1 = self.norm_q1(hq + self.drop(F.gelu(self.w2q_1(a_w2q @ hw1))))
        # Layer 2
        hw2 = self.norm_w2(hw1 + self.drop(F.gelu(self.q2w_2(a_q2w @ hq1))))
        hq2 = self.norm_q2(hq1 + self.drop(F.gelu(self.w2q_2(a_w2q @ hw2))))
        return hq2, hw2

    def decode(self, hq: torch.Tensor, hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, h = hq.shape
        k = hw.shape[0]
        hq_e = hq.unsqueeze(1).expand(n, k, h)
        hw_e = hw.unsqueeze(0).expand(n, k, h)
        inter = torch.cat([hq_e, hw_e, hq_e * hw_e, torch.abs(hq_e - hw_e)], dim=-1)
        out = self.decoder(inter)
        return out[..., 0], F.softplus(out[..., 1])

    def forward_train(
        self,
        q_tr: torch.Tensor,
        w_feat: torch.Tensor,
        adj_qw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hq, hw = self.propagate_train_graph(q_tr, w_feat, adj_qw)
        return self.decode(hq, hw)

    def forward_infer(
        self,
        q_new: torch.Tensor,
        q_new_emb: torch.Tensor,
        q_tr: torch.Tensor,
        q_tr_emb: torch.Tensor,
        w_feat: torch.Tensor,
        adj_qw: torch.Tensor,
        knn: int = 12,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inductive inference: aggregate workflow states from train graph + kNN neighbor queries."""
        hq_tr, hw_tr = self.propagate_train_graph(q_tr, w_feat, adj_qw)
        hq_self = self.q_in(q_new)  # (N_new, H)
        # Cosine similarity kNN projection onto training query embeddings
        sim = q_new_emb @ q_tr_emb.t()  # (N_new, N_tr)
        k_eff = min(knn, q_tr_emb.shape[0])
        topv, topi = torch.topk(sim, k=k_eff, dim=-1)
        weights = F.softmax(topv * 10.0, dim=-1)  # (N_new, k_eff)
        # Gather neighbor graph states & estimated neighbor workflow affinities
        neigh_hq = hq_tr[topi]  # (N_new, k_eff, H)
        hq_knn = (weights.unsqueeze(-1) * neigh_hq).sum(dim=1)  # (N_new, H)
        est_aff = (weights.unsqueeze(-1) * adj_qw[topi]).sum(dim=1).clamp(min=0.05)  # (N_new, K)
        est_aff = est_aff / (est_aff.sum(dim=1, keepdim=True) + 1e-6)
        hq_msg = self.norm_q2(hq_self + 0.5 * hq_knn + 0.5 * F.gelu(self.w2q_2(est_aff @ hw_tr)))
        return self.decode(hq_msg, hw_tr)


def _joint_loss(
    logits: torch.Tensor,
    pred_cost: torch.Tensor,
    y_score: torch.Tensor,
    y_cost_norm: torch.Tensor,
    beta_cost: float,
    beta_rank: float,
) -> torch.Tensor:
    loss_bce = F.binary_cross_entropy_with_logits(logits, y_score)
    loss_cost = F.mse_loss(pred_cost, y_cost_norm)
    # Pairwise BPR ranking loss within each query over (pos, neg) workflow pairs
    diff_y = y_score.unsqueeze(2) - y_score.unsqueeze(1)  # (N, K, K)
    pos_mask = diff_y > 0.5
    if pos_mask.any():
        diff_logit = logits.unsqueeze(2) - logits.unsqueeze(1)
        loss_rank = F.softplus(-diff_logit[pos_mask]).mean()
    else:
        loss_rank = logits.new_tensor(0.0)
    return loss_bce + beta_cost * loss_cost + beta_rank * loss_rank


def _make_folds(n: int, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, min(n_folds, n))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for f in range(len(folds)):
        val_idx = folds[f]
        tr_idx = np.concatenate([folds[j] for j in range(len(folds)) if j != f])
        splits.append((tr_idx, val_idx))
    return splits


def _evaluate_predictions(
    probs: np.ndarray,
    pred_cost_norm: np.ndarray,
    true_scores: np.ndarray,
    true_costs: np.ndarray,
    wf_ids: list[str],
    lambda_grid: list[float],
) -> dict[str, Any]:
    """Evaluate routing accuracy, cost, and selection distribution across the lambda grid."""
    n_q, n_w = true_scores.shape
    results_by_lam: list[dict[str, Any]] = []
    for lam in lambda_grid:
        util = probs - float(lam) * pred_cost_norm
        chosen = np.argmax(util, axis=1)
        acc = float(true_scores[np.arange(n_q), chosen].mean())
        avg_cost = float(true_costs[np.arange(n_q), chosen].mean())
        tot_cost = float(true_costs[np.arange(n_q), chosen].sum())
        dist = {wf_ids[j]: int((chosen == j).sum()) for j in range(n_w)}
        results_by_lam.append(
            {
                "lambda": float(lam),
                "accuracy": round(acc, 6),
                "avg_cost_usd": round(avg_cost, 6),
                "total_cost_usd": round(tot_cost, 6),
                "selection_counts": dist,
            }
        )
    best_acc_entry = max(results_by_lam, key=lambda r: (r["accuracy"], -r["avg_cost_usd"]))
    oracle_acc = float(true_scores.max(axis=1).mean())
    per_wf = {
        wf_ids[j]: {
            "accuracy": round(float(true_scores[:, j].mean()), 6),
            "avg_cost_usd": round(float(true_costs[:, j].mean()), 6),
        }
        for j in range(n_w)
    }
    return {
        "n_queries": int(n_q),
        "oracle_accuracy": round(oracle_acc, 6),
        "best_lambda_result": best_acc_entry,
        "lambda_curve": results_by_lam,
        "per_workflow": per_wf,
    }


def _train_single_mlp(
    q_tr: torch.Tensor,
    w_feat: torch.Tensor,
    s_tr: torch.Tensor,
    c_tr: torch.Tensor,
    q_val: torch.Tensor,
    s_val: torch.Tensor,
    c_val: torch.Tensor,
    cfg: RouterConfig,
    seed: int,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    model = DualTowerInteractionMLP(q_tr.shape[1], w_feat.shape[1], cfg.hidden_dim, cfg.dropout).to(q_tr.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_prob = np.zeros((q_val.shape[0], w_feat.shape[0]), dtype=np.float32)
    best_val_cost = np.zeros((q_val.shape[0], w_feat.shape[0]), dtype=np.float32)

    for _ in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        logits, pcost = model(q_tr, w_feat)
        loss = _joint_loss(logits, pcost, s_tr, c_tr, cfg.beta_cost, cfg.beta_rank)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            v_logits, v_cost = model(q_val, w_feat)
            v_loss = float(_joint_loss(v_logits, v_cost, s_val, c_val, cfg.beta_cost, cfg.beta_rank).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_prob = torch.sigmoid(v_logits).cpu().numpy()
                best_val_cost = v_cost.cpu().numpy()

    return best_state, best_val_prob, best_val_cost


def _train_single_gnn(
    q_tr: torch.Tensor,
    q_tr_emb: torch.Tensor,
    w_feat: torch.Tensor,
    s_tr: torch.Tensor,
    c_tr: torch.Tensor,
    q_val: torch.Tensor,
    q_val_emb: torch.Tensor,
    s_val: torch.Tensor,
    c_val: torch.Tensor,
    cfg: RouterConfig,
    seed: int,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    model = BipartiteGNNRouter(q_tr.shape[1], w_feat.shape[1], cfg.hidden_dim, cfg.dropout).to(q_tr.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_prob = np.zeros((q_val.shape[0], w_feat.shape[0]), dtype=np.float32)
    best_val_cost = np.zeros((q_val.shape[0], w_feat.shape[0]), dtype=np.float32)

    for _ in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        # Mask out 20% of edges randomly per epoch so GNN doesn't trivially memorize training adjacency
        drop_mask = (torch.rand_like(s_tr) > 0.2).float()
        adj_in = s_tr * drop_mask
        logits, pcost = model.forward_train(q_tr, w_feat, adj_in)
        loss = _joint_loss(logits, pcost, s_tr, c_tr, cfg.beta_cost, cfg.beta_rank)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            v_logits, v_cost = model.forward_infer(q_val, q_val_emb, q_tr, q_tr_emb, w_feat, s_tr, knn=cfg.gnn_knn)
            v_loss = float(_joint_loss(v_logits, v_cost, s_val, c_val, cfg.beta_cost, cfg.beta_rank).item())
            if v_loss < best_loss:
                best_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_prob = torch.sigmoid(v_logits).cpu().numpy()
                best_val_cost = v_cost.cpu().numpy()

    return best_state, best_val_prob, best_val_cost


def train_and_save_routers(
    bank: ExperienceBank,
    train_items: list[MathItem],
    cfg: RouterConfig,
) -> dict[str, Any]:
    """Train 5-Fold Dual-Tower MLP and 5-Fold Bipartite GNN on D_train and save checkpoints."""
    t0 = time.monotonic()
    manifest = bank.load_manifest()
    active_wfs: list[str] = list(manifest.get("active_workflows") or [])
    if not active_wfs:
        raise RuntimeError("No active workflows in manifest. Run CuraFlow first.")

    score_df, cost_df = bank.pivot_matrices(split="train", wf_ids=active_wfs)
    item_by_id = {it.query_id: it for it in train_items}
    qids = [qid for qid in score_df.index if qid in item_by_id]
    ordered_items = [item_by_id[qid] for qid in qids]

    S_np = score_df.loc[qids, active_wfs].to_numpy(dtype=np.float32)
    C_np = cost_df.loc[qids, active_wfs].to_numpy(dtype=np.float32)
    cost_scale = float(max(np.percentile(C_np, 95), 1e-6))
    C_norm_np = np.clip(C_np / cost_scale, 0.0, 5.0).astype(np.float32)

    extractor = FeatureExtractor(cfg.embedding_model)
    q_embs = extractor.encode_texts([it.problem for it in ordered_items])
    q_scalars = np.stack([extract_query_scalars(it.problem) for it in ordered_items], axis=0)
    q_feats_np = np.concatenate([q_embs, q_scalars], axis=1).astype(np.float32)

    wf_texts: list[str] = []
    wf_scalars_list: list[np.ndarray] = []
    for wid in active_wfs:
        meta = bank.load_workflow_meta(wid)
        code = bank.load_workflow_code(wid)
        wf_texts.append(build_workflow_text(wid, code, meta))
        wf_scalars_list.append(extract_workflow_scalars(meta))
    w_embs = extractor.encode_texts(wf_texts)
    w_scalars = np.stack(wf_scalars_list, axis=0)
    w_feats_np = np.concatenate([w_embs, w_scalars], axis=1).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_all = torch.tensor(q_feats_np, device=device)
    q_emb_all = torch.tensor(q_embs, device=device)
    w_all = torch.tensor(w_feats_np, device=device)
    s_all = torch.tensor(S_np, device=device)
    c_all = torch.tensor(C_norm_np, device=device)

    folds = _make_folds(len(qids), cfg.n_folds, cfg.seed)
    mlp_states: list[dict[str, torch.Tensor]] = []
    gnn_states: list[dict[str, torch.Tensor]] = []
    oof_mlp_prob = np.zeros_like(S_np)
    oof_mlp_cost = np.zeros_like(C_norm_np)
    oof_gnn_prob = np.zeros_like(S_np)
    oof_gnn_cost = np.zeros_like(C_norm_np)

    for fi, (tr_idx, val_idx) in enumerate(folds):
        tr_t = torch.tensor(tr_idx, dtype=torch.long, device=device)
        va_t = torch.tensor(val_idx, dtype=torch.long, device=device)

        st_m, vp_m, vc_m = _train_single_mlp(
            q_all[tr_t], w_all, s_all[tr_t], c_all[tr_t],
            q_all[va_t], s_all[va_t], c_all[va_t],
            cfg, seed=cfg.seed + fi * 17,
        )
        mlp_states.append(st_m)
        oof_mlp_prob[val_idx] = vp_m
        oof_mlp_cost[val_idx] = vc_m

        st_g, vp_g, vc_g = _train_single_gnn(
            q_all[tr_t], q_emb_all[tr_t], w_all, s_all[tr_t], c_all[tr_t],
            q_all[va_t], q_emb_all[va_t], s_all[va_t], c_all[va_t],
            cfg, seed=cfg.seed + 100 + fi * 17,
        )
        gnn_states.append(st_g)
        oof_gnn_prob[val_idx] = vp_g
        oof_gnn_cost[val_idx] = vc_g

    oof_mlp_eval = _evaluate_predictions(oof_mlp_prob, oof_mlp_cost, S_np, C_np, active_wfs, cfg.lambda_grid)
    oof_gnn_eval = _evaluate_predictions(oof_gnn_prob, oof_gnn_cost, S_np, C_np, active_wfs, cfg.lambda_grid)

    ckpt = {
        "embedding_model": cfg.embedding_model,
        "active_workflows": active_wfs,
        "q_dim": int(q_feats_np.shape[1]),
        "w_dim": int(w_feats_np.shape[1]),
        "hidden_dim": cfg.hidden_dim,
        "dropout": cfg.dropout,
        "gnn_knn": cfg.gnn_knn,
        "cost_scale": cost_scale,
        "w_feats": w_feats_np,
        "train_q_feats": q_feats_np,
        "train_q_embs": q_embs,
        "train_scores": S_np,
        "mlp_states": mlp_states,
        "gnn_states": gnn_states,
    }
    ckpt_path = bank.router_dir / "router_ckpt.pt"
    torch.save(ckpt, ckpt_path)

    calibration = {
        "train_time_s": round(time.monotonic() - t0, 3),
        "embedding_model": cfg.embedding_model,
        "active_workflows": active_wfs,
        "cost_scale_usd": round(cost_scale, 6),
        "oof_dual_tower_mlp": oof_mlp_eval,
        "oof_bipartite_gnn": oof_gnn_eval,
    }
    (bank.router_dir / "calibration.json").write_text(
        json.dumps(calibration, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest["router"] = {
        "ckpt_path": str(ckpt_path),
        "embedding_model": cfg.embedding_model,
        "oof_mlp_best_acc": oof_mlp_eval["best_lambda_result"]["accuracy"],
        "oof_gnn_best_acc": oof_gnn_eval["best_lambda_result"]["accuracy"],
        "oof_oracle_acc": oof_mlp_eval["oracle_accuracy"],
    }
    bank.save_manifest(manifest)
    return calibration


def evaluate_router_on_split(
    bank: ExperienceBank,
    items: list[MathItem],
    *,
    split: str = "test",
    lambda_grid: list[float] | None = None,
) -> dict[str, Any]:
    """Run trained 5-fold Dual-Tower MLP and Bipartite GNN routers on `split` and report full comparison."""
    ckpt_path = bank.router_dir / "router_ckpt.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    active_wfs: list[str] = list(ckpt["active_workflows"])
    lam_grid = lambda_grid or [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]

    score_df, cost_df = bank.pivot_matrices(split=split, wf_ids=active_wfs)
    item_by_id = {it.query_id: it for it in items}
    qids = [qid for qid in score_df.index if qid in item_by_id]
    ordered_items = [item_by_id[qid] for qid in qids]

    S_np = score_df.loc[qids, active_wfs].to_numpy(dtype=np.float32)
    C_np = cost_df.loc[qids, active_wfs].to_numpy(dtype=np.float32)

    t0 = time.monotonic()
    extractor = FeatureExtractor(ckpt["embedding_model"])
    q_embs = extractor.encode_texts([it.problem for it in ordered_items])
    q_scalars = np.stack([extract_query_scalars(it.problem) for it in ordered_items], axis=0)
    q_feats_np = np.concatenate([q_embs, q_scalars], axis=1).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_t = torch.tensor(q_feats_np, device=device)
    q_emb_t = torch.tensor(q_embs, device=device)
    w_t = torch.tensor(ckpt["w_feats"], device=device)
    tr_q_t = torch.tensor(ckpt["train_q_feats"], device=device)
    tr_q_emb_t = torch.tensor(ckpt["train_q_embs"], device=device)
    tr_s_t = torch.tensor(ckpt["train_scores"], device=device)

    # 5-fold ensemble Dual-Tower MLP inference
    t_mlp = time.monotonic()
    mlp_probs_folds = []
    mlp_costs_folds = []
    for st in ckpt["mlp_states"]:
        m = DualTowerInteractionMLP(ckpt["q_dim"], ckpt["w_dim"], ckpt["hidden_dim"], ckpt["dropout"]).to(device)
        m.load_state_dict(st)
        m.eval()
        with torch.no_grad():
            lg, pc = m(q_t, w_t)
            mlp_probs_folds.append(torch.sigmoid(lg).cpu().numpy())
            mlp_costs_folds.append(pc.cpu().numpy())
    mlp_prob_mean = np.mean(mlp_probs_folds, axis=0)
    mlp_prob_std = np.std(mlp_probs_folds, axis=0)
    mlp_cost_mean = np.mean(mlp_costs_folds, axis=0)
    mlp_ms_per_q = round((time.monotonic() - t_mlp) * 1000.0 / max(1, len(qids)), 3)

    # 5-fold ensemble Bipartite GNN inference
    t_gnn = time.monotonic()
    gnn_probs_folds = []
    gnn_costs_folds = []
    for st in ckpt["gnn_states"]:
        g = BipartiteGNNRouter(ckpt["q_dim"], ckpt["w_dim"], ckpt["hidden_dim"], ckpt["dropout"]).to(device)
        g.load_state_dict(st)
        g.eval()
        with torch.no_grad():
            lg, pc = g.forward_infer(q_t, q_emb_t, tr_q_t, tr_q_emb_t, w_t, tr_s_t, knn=ckpt["gnn_knn"])
            gnn_probs_folds.append(torch.sigmoid(lg).cpu().numpy())
            gnn_costs_folds.append(pc.cpu().numpy())
    gnn_prob_mean = np.mean(gnn_probs_folds, axis=0)
    gnn_cost_mean = np.mean(gnn_costs_folds, axis=0)
    gnn_ms_per_q = round((time.monotonic() - t_gnn) * 1000.0 / max(1, len(qids)), 3)

    embed_ms_per_q = round((t_mlp - t0) * 1000.0 / max(1, len(qids)), 3)

    mlp_res = _evaluate_predictions(mlp_prob_mean, mlp_cost_mean, S_np, C_np, active_wfs, lam_grid)
    gnn_res = _evaluate_predictions(gnn_prob_mean, gnn_cost_mean, S_np, C_np, active_wfs, lam_grid)

    # Also compute baseline comparisons (seed wf_000, best_single, random portfolio)
    full_score_df, full_cost_df = bank.pivot_matrices(split=split)
    baselines: dict[str, Any] = {}
    manifest = bank.load_manifest()
    for label, wid in [
        ("seed_direct_io", "wf_000"),
        ("aflow_best_single", str(manifest.get("best_single_workflow") or "")),
    ]:
        if wid and wid in full_score_df.columns:
            valid_q = [q for q in qids if q in full_score_df.index]
            baselines[label] = {
                "wf_id": wid,
                "accuracy": round(float(full_score_df.loc[valid_q, wid].mean()), 6),
                "avg_cost_usd": round(float(full_cost_df.loc[valid_q, wid].mean()), 6),
                "total_cost_usd": round(float(full_cost_df.loc[valid_q, wid].sum()), 6),
            }
    baselines["random_portfolio"] = {
        "accuracy": round(float(S_np.mean()), 6),
        "avg_cost_usd": round(float(C_np.mean()), 6),
        "total_cost_usd": round(float(C_np.mean(axis=1).sum()), 6),
    }

    # Per-category breakdown for MLP (lambda=0), GNN (lambda=0), Best Single, Seed, Oracle
    cats = [it.category for it in ordered_items]
    uniq_cats = sorted(set(cats))
    mlp_choice_0 = np.argmax(mlp_prob_mean, axis=1)
    gnn_choice_0 = np.argmax(gnn_prob_mean, axis=1)
    by_category: dict[str, Any] = {}
    for cat in uniq_cats:
        mask = np.array([c == cat for c in cats])
        idx_c = np.nonzero(mask)[0]
        entry: dict[str, Any] = {
            "count": int(len(idx_c)),
            "dual_tower_mlp_acc": round(float(S_np[idx_c, mlp_choice_0[idx_c]].mean()), 4),
            "bipartite_gnn_acc": round(float(S_np[idx_c, gnn_choice_0[idx_c]].mean()), 4),
            "portfolio_oracle_acc": round(float(S_np[idx_c].max(axis=1).mean()), 4),
        }
        best_wid = str(manifest.get("best_single_workflow") or "")
        if best_wid in full_score_df.columns:
            cat_qids = [qids[i] for i in idx_c]
            entry["aflow_best_single_acc"] = round(float(full_score_df.loc[cat_qids, best_wid].mean()), 4)
        if "wf_000" in full_score_df.columns:
            cat_qids = [qids[i] for i in idx_c]
            entry["seed_direct_acc"] = round(float(full_score_df.loc[cat_qids, "wf_000"].mean()), 4)
        by_category[cat] = entry

    # Uncertainty diagnostics (for Phase 2 SWIFT Adapt Path planning)
    top1_prob = mlp_prob_mean.max(axis=1)
    top1_idx = np.argmax(mlp_prob_mean, axis=1)
    top1_std = mlp_prob_std[np.arange(len(qids)), top1_idx]
    low_conf_mask = top1_prob < 0.55
    uncertainty_diag = {
        "low_conf_ratio_lt_0_55": round(float(low_conf_mask.mean()), 4),
        "low_conf_acc": round(float(S_np[low_conf_mask, top1_idx[low_conf_mask]].mean()), 4) if low_conf_mask.any() else 0.0,
        "high_conf_acc": round(float(S_np[~low_conf_mask, top1_idx[~low_conf_mask]].mean()), 4) if (~low_conf_mask).any() else 0.0,
        "mean_ensemble_std": round(float(top1_std.mean()), 4),
        "oracle_unsolved_ratio": round(float((S_np.max(axis=1) < 0.5).mean()), 4),
    }

    report = {
        "split": split,
        "n_queries": len(qids),
        "active_workflows": active_wfs,
        "latency_ms_per_query": {
            "embedding_ms": embed_ms_per_q,
            "dual_tower_mlp_ms": mlp_ms_per_q,
            "bipartite_gnn_ms": gnn_ms_per_q,
        },
        "baselines": baselines,
        "dual_tower_mlp": mlp_res,
        "bipartite_gnn": gnn_res,
        "by_category": by_category,
        "uncertainty_diagnostics": uncertainty_diag,
    }
    out_file = bank.router_dir / f"eval_{split}_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
