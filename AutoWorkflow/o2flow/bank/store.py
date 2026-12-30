"""Experience Bank persistent storage, eval matrix management, and version snapshots."""
from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


class ExperienceBank:
    """Structured per-benchmark Experience Bank following the O2Flow architecture spec."""

    def __init__(self, root_dir: str | Path, benchmark: str) -> None:
        self.benchmark = benchmark
        self.root = Path(root_dir).expanduser().resolve() / benchmark
        self.workflows_dir = self.root / "workflows"
        self.trajectories_dir = self.root / "trajectories"
        self.router_dir = self.root / "router"
        self.snapshots_dir = self.root / "snapshots"
        self.manifest_path = self.root / "bank_manifest.json"
        self.eval_parquet_path = self.root / "eval_matrix.parquet"
        self.eval_csv_path = self.root / "eval_matrix.csv"
        self.tree_log_path = self.trajectories_dir / "tree_experience.jsonl"

        for d in (self.workflows_dir, self.trajectories_dir, self.router_dir, self.snapshots_dir):
            d.mkdir(parents=True, exist_ok=True)

        if not self.manifest_path.is_file():
            self.save_manifest(
                {
                    "benchmark": benchmark,
                    "version": 1,
                    "created_at": self._now_iso(),
                    "updated_at": self._now_iso(),
                    "active_workflows": [],
                    "all_workflows": [],
                    "best_single_workflow": None,
                    "curaflow": {},
                    "router": {},
                }
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def load_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def save_manifest(self, data: dict[str, Any]) -> None:
        data["updated_at"] = self._now_iso()
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def create_snapshot(self, label: str = "") -> Path:
        manifest = self.load_manifest()
        ver = int(manifest.get("version", 1))
        tag = f"v{ver}_{int(time.time())}" + (f"_{label}" if label else "")
        snap_dir = self.snapshots_dir / tag
        snap_dir.mkdir(parents=True, exist_ok=True)
        for p in (self.manifest_path, self.eval_parquet_path, self.router_dir / "router_ckpt.pt"):
            if p.is_file():
                shutil.copy2(p, snap_dir / p.name)
        manifest["version"] = ver + 1
        self.save_manifest(manifest)
        return snap_dir

    def wf_dir(self, wf_id: str) -> Path:
        return self.workflows_dir / wf_id

    def save_workflow(self, wf_id: str, code: str, meta: dict[str, Any]) -> Path:
        d = self.wf_dir(wf_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "workflow.py").write_text(code, encoding="utf-8")
        meta = dict(meta)
        meta.setdefault("wf_id", wf_id)
        meta.setdefault("created_at", self._now_iso())
        (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        manifest = self.load_manifest()
        if wf_id not in manifest["all_workflows"]:
            manifest["all_workflows"].append(wf_id)
        self.save_manifest(manifest)
        return d

    def load_workflow_code(self, wf_id: str) -> str:
        return (self.wf_dir(wf_id) / "workflow.py").read_text(encoding="utf-8")

    def load_workflow_meta(self, wf_id: str) -> dict[str, Any]:
        return json.loads((self.wf_dir(wf_id) / "meta.json").read_text(encoding="utf-8"))

    def update_workflow_meta(self, wf_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        meta = self.load_workflow_meta(wf_id)
        meta.update(updates)
        (self.wf_dir(wf_id) / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta

    def list_workflows(self, status: str | None = None) -> list[dict[str, Any]]:
        metas: list[dict[str, Any]] = []
        if not self.workflows_dir.is_dir():
            return metas
        for d in sorted(self.workflows_dir.iterdir()):
            mp = d / "meta.json"
            if d.is_dir() and mp.is_file():
                m = json.loads(mp.read_text(encoding="utf-8"))
                if status is None or m.get("status") == status:
                    metas.append(m)
        return metas

    def known_code_hashes(self) -> set[str]:
        return {str(m.get("code_hash") or "") for m in self.list_workflows() if m.get("code_hash")}

    def append_tree_experience(self, record: dict[str, Any]) -> None:
        rec = dict(record)
        rec.setdefault("ts", self._now_iso())
        with self.tree_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def load_tree_experience(self) -> list[dict[str, Any]]:
        if not self.tree_log_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        with self.tree_log_path.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rows.append(json.loads(ln))
        return rows

    def load_eval_matrix(self) -> pd.DataFrame:
        if self.eval_parquet_path.is_file():
            return pd.read_parquet(self.eval_parquet_path)
        if self.eval_csv_path.is_file():
            return pd.read_csv(self.eval_csv_path)
        return pd.DataFrame(
            columns=[
                "query_id",
                "wf_id",
                "split",
                "score",
                "cost_usd",
                "latency_s",
                "tool_calls",
                "pred_answer",
                "gold_answer",
                "status",
                "error",
            ]
        )

    def append_eval_rows(self, rows: list[dict[str, Any]]) -> pd.DataFrame:
        if not rows:
            return self.load_eval_matrix()
        df_new = pd.DataFrame(rows)
        df_old = self.load_eval_matrix()
        if df_old.empty:
            df = df_new
        else:
            df = pd.concat([df_old, df_new], ignore_index=True)
            df = df.drop_duplicates(subset=["query_id", "wf_id", "split"], keep="last").reset_index(drop=True)
        tmp_pq = self.eval_parquet_path.with_suffix(".tmp.parquet")
        df.to_parquet(tmp_pq, index=False)
        tmp_pq.replace(self.eval_parquet_path)
        df.to_csv(self.eval_csv_path, index=False)
        return df

    def pivot_matrices(self, split: str = "train", wf_ids: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (score_df, cost_df) indexed by query_id with columns = wf_ids."""
        df = self.load_eval_matrix()
        df = df[df["split"] == split]
        if wf_ids is not None:
            df = df[df["wf_id"].isin(wf_ids)]
        score_df = df.pivot_table(index="query_id", columns="wf_id", values="score", aggfunc="last").fillna(0.0)
        cost_df = df.pivot_table(index="query_id", columns="wf_id", values="cost_usd", aggfunc="last").fillna(0.0)
        if wf_ids is not None:
            cols = [w for w in wf_ids if w in score_df.columns]
            score_df = score_df[cols]
            cost_df = cost_df[cols]
        return score_df, cost_df
